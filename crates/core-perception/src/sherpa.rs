use crate::segment_speech_energy_vad;
use anyhow::{Context, Result, bail};
use core_types::{RawSubtitleCue, SpeechMode};
use hound::WavReader;
use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig, OfflineSenseVoiceModelConfig};
use std::path::{Path, PathBuf};

/// Run SenseVoice on a denoised 16 kHz mono vocal track.
/// One output span is kept per VAD segment; it is evidence only and is not merged into subtitles.
pub fn transcribe_wav_with_sherpa(
    wav_path: &Path,
    model_dir: &Path,
    language: Option<&str>,
) -> Result<Vec<RawSubtitleCue>> {
    let mut reader = WavReader::open(wav_path)
        .with_context(|| format!("Không mở được vocal WAV: {}", wav_path.display()))?;
    let spec = reader.spec();
    if spec.sample_rate != 16_000 || spec.channels != 1 {
        bail!(
            "Sherpa yêu cầu WAV mono 16 kHz; nhận {} Hz / {} kênh",
            spec.sample_rate,
            spec.channels
        );
    }
    let samples = match spec.sample_format {
        hound::SampleFormat::Int => reader
            .samples::<i16>()
            .map(|sample| sample.map(|value| value as f32 / 32768.0))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()?,
    };
    let segments = segment_speech_energy_vad(&samples, spec.sample_rate);
    if segments.is_empty() {
        return Ok(Vec::new());
    }

    let (model_path, tokens_path) = ensure_sense_voice_model(model_dir)?;
    let mut config = OfflineRecognizerConfig::default();
    config.model_config.sense_voice = OfflineSenseVoiceModelConfig {
        model: Some(model_path.to_string_lossy().into_owned()),
        language: language
            .map(str::trim)
            .filter(|value| !value.is_empty() && !value.eq_ignore_ascii_case("auto"))
            .map(str::to_string),
        use_itn: true,
    };
    config.model_config.tokens = Some(tokens_path.to_string_lossy().into_owned());
    config.model_config.provider = Some("cpu".to_string());
    config.model_config.num_threads = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .clamp(1, 8) as i32;
    let recognizer =
        OfflineRecognizer::create(&config).context("Không khởi tạo được Sherpa-ONNX SenseVoice")?;

    let mut cues = Vec::new();
    for segment in segments {
        let stream = recognizer.create_stream();
        stream.accept_waveform(spec.sample_rate as i32, &segment.samples);
        recognizer.decode(&stream);
        let Some(result) = stream.get_result() else {
            continue;
        };
        let text = clean_sensevoice_tags(&result.text);
        if text.is_empty() {
            continue;
        }
        cues.push(RawSubtitleCue {
            id: cues.len() + 1,
            start_ms: segment.start_ms,
            end_ms: segment.end_ms,
            raw_text: text,
            asr_evidence: None,
            vtt_settings: Some("line:90%".to_string()),
            active_face_id: None,
            is_monologue: false,
            is_crowd_chorus: false,
            speech_mode: SpeechMode::DirectDialogue,
            reverb_score: 0.0,
        });
    }
    Ok(cues)
}

fn clean_sensevoice_tags(text: &str) -> String {
    let mut cleaned = String::with_capacity(text.len());
    let mut remaining = text;
    while let Some(start) = remaining.find("<|") {
        cleaned.push_str(&remaining[..start]);
        let after_tag_start = &remaining[start + 2..];
        let Some(tag_end) = after_tag_start.find("|>") else {
            cleaned.push_str(&remaining[start..]);
            return cleaned.trim().to_string();
        };
        remaining = &after_tag_start[tag_end + 2..];
    }
    cleaned.push_str(remaining);
    cleaned.trim().to_string()
}

fn ensure_sense_voice_model(model_dir: &Path) -> Result<(PathBuf, PathBuf)> {
    let target_dir = model_dir.join("sherpa-sensevoice");
    std::fs::create_dir_all(&target_dir)?;
    let repo = "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17";
    let model = target_dir.join("model.int8.onnx");
    let tokens = target_dir.join("tokens.txt");
    download_huggingface_file(repo, "model.int8.onnx", &model)?;
    download_huggingface_file(repo, "tokens.txt", &tokens)?;
    Ok((model, tokens))
}

fn download_huggingface_file(repo: &str, name: &str, target: &Path) -> Result<()> {
    if target.is_file() && target.metadata()?.len() > 0 {
        return Ok(());
    }
    let url = format!("https://huggingface.co/{repo}/resolve/main/{name}");
    tracing::info!("[Sherpa] Tải model {} vào {}", name, target.display());
    let response = reqwest::blocking::Client::builder()
        .user_agent("vision-sub-studio")
        .build()?
        .get(url)
        .send()
        .with_context(|| format!("Không tải được model Sherpa {name}"))?
        .error_for_status()
        .with_context(|| format!("Hugging Face trả lỗi khi tải model {name}"))?;
    let mut response = response;
    let mut partial = target.to_path_buf();
    partial.set_extension("download-partial");
    let mut file = std::fs::File::create(&partial)?;
    std::io::copy(&mut response, &mut file)?;
    file.sync_all()?;
    if file.metadata()?.len() == 0 {
        bail!("Model Sherpa tải về rỗng: {name}");
    }
    if target.exists() {
        std::fs::remove_file(target)?;
    }
    std::fs::rename(&partial, target)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::clean_sensevoice_tags;

    #[test]
    fn removes_sensevoice_language_and_event_tags() {
        assert_eq!(
            clean_sensevoice_tags("<|en|><|NEUTRAL|><|Speech|>hello world"),
            "hello world"
        );
    }
}
