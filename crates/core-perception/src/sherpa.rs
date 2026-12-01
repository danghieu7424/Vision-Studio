use crate::segment_speech_energy_vad;
use anyhow::{Context, Result, bail};
use core_types::{RawSubtitleCue, SpeechMode};
use hound::WavReader;
use serde::{Deserialize, Serialize};
use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig, OfflineSenseVoiceModelConfig};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SherpaAudioWindow {
    pub cue_ids: Vec<usize>,
    pub start_ms: u64,
    pub end_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SherpaWindowResult {
    pub window: SherpaAudioWindow,
    pub cues: Vec<RawSubtitleCue>,
}

/// Run SenseVoice on a denoised 16 kHz mono vocal track.
/// One output span is kept per VAD segment; it is evidence only and is not merged into subtitles.
pub fn transcribe_wav_with_sherpa(
    wav_path: &Path,
    model_dir: &Path,
    language: Option<&str>,
) -> Result<Vec<RawSubtitleCue>> {
    transcribe_wav_with_sherpa_with_progress(wav_path, model_dir, language, |_, _| {})
}

/// Run SenseVoice and report completed VAD segments against their known total.
pub fn transcribe_wav_with_sherpa_with_progress<F>(
    wav_path: &Path,
    model_dir: &Path,
    language: Option<&str>,
    mut on_progress: F,
) -> Result<Vec<RawSubtitleCue>>
where
    F: FnMut(usize, usize),
{
    let (sample_rate, samples) = read_vocal_samples(wav_path)?;
    let segments = segment_speech_energy_vad(&samples, sample_rate);
    if segments.is_empty() {
        return Ok(Vec::new());
    }

    on_progress(0, segments.len());
    let recognizer = create_sense_voice_recognizer(model_dir, language)?;
    decode_segments(&recognizer, sample_rate, segments, 0, &mut on_progress)
}

/// Build OCR-aligned windows from dialogue cues, extending and merging their audio ranges.
pub fn build_sherpa_ocr_windows(
    ocr_cues: &[RawSubtitleCue],
    duration_ms: u64,
    padding_ms: u64,
) -> Vec<SherpaAudioWindow> {
    let mut cues: Vec<&RawSubtitleCue> = ocr_cues
        .iter()
        .filter(|cue| {
            cue.vtt_settings.as_deref() == Some("line:90%")
                && cue.end_ms > cue.start_ms
                && cue.start_ms < duration_ms
        })
        .collect();
    cues.sort_by_key(|cue| (cue.start_ms, cue.end_ms, cue.id));

    let mut windows: Vec<SherpaAudioWindow> = Vec::new();
    for cue in cues {
        let start_ms = cue.start_ms.saturating_sub(padding_ms);
        let end_ms = cue.end_ms.saturating_add(padding_ms).min(duration_ms);
        if end_ms <= start_ms {
            continue;
        }

        match windows.last_mut() {
            Some(previous) if start_ms <= previous.end_ms => {
                previous.end_ms = previous.end_ms.max(end_ms);
                if !previous.cue_ids.contains(&cue.id) {
                    previous.cue_ids.push(cue.id);
                }
            }
            _ => windows.push(SherpaAudioWindow {
                cue_ids: vec![cue.id],
                start_ms,
                end_ms,
            }),
        }
    }
    windows
}

/// Run SenseVoice on OCR-aligned windows while retaining absolute vocal timestamps.
pub fn transcribe_wav_windows_with_sherpa(
    wav_path: &Path,
    model_dir: &Path,
    language: Option<&str>,
    windows: &[SherpaAudioWindow],
) -> Result<Vec<SherpaWindowResult>> {
    transcribe_wav_windows_with_sherpa_with_progress(
        wav_path,
        model_dir,
        language,
        windows,
        |_, _| {},
    )
}

/// Run SenseVoice on OCR-aligned windows and report each completed window.
pub fn transcribe_wav_windows_with_sherpa_with_progress<F>(
    wav_path: &Path,
    model_dir: &Path,
    language: Option<&str>,
    windows: &[SherpaAudioWindow],
    mut on_progress: F,
) -> Result<Vec<SherpaWindowResult>>
where
    F: FnMut(usize, usize),
{
    if windows.is_empty() {
        return Ok(Vec::new());
    }
    on_progress(0, windows.len());
    let (sample_rate, samples) = read_vocal_samples(wav_path)?;
    let recognizer = create_sense_voice_recognizer(model_dir, language)?;
    let sample_rate_u64 = u64::from(sample_rate);

    windows
        .iter()
        .enumerate()
        .map(|(index, window)| {
            if window.end_ms <= window.start_ms {
                bail!(
                    "Sherpa OCR window has invalid range {}..{} ms",
                    window.start_ms,
                    window.end_ms
                );
            }

            let start_sample = window.start_ms.saturating_mul(sample_rate_u64) / 1000;
            let end_sample = window.end_ms.saturating_mul(sample_rate_u64) / 1000;
            let sample_count = samples.len() as u64;
            if start_sample >= sample_count {
                bail!(
                    "Sherpa OCR window starts beyond vocal audio at {} ms",
                    window.start_ms
                );
            }
            if end_sample > sample_count {
                tracing::warn!(
                    "Sherpa OCR window ends at {} ms, after vocal audio; clipping to audio end",
                    window.end_ms
                );
            }
            let start_sample = start_sample as usize;
            let end_sample = end_sample.min(sample_count) as usize;
            if end_sample <= start_sample {
                bail!(
                    "Sherpa OCR window {}..{} ms contains no vocal samples",
                    window.start_ms,
                    window.end_ms
                );
            }
            let window_samples = &samples[start_sample..end_sample];
            let segments = segment_speech_energy_vad(window_samples, sample_rate);
            let cues = decode_segments(
                &recognizer,
                sample_rate,
                segments,
                window.start_ms,
                &mut |_, _| {},
            )?;
            on_progress(index + 1, windows.len());
            Ok(SherpaWindowResult {
                window: window.clone(),
                cues,
            })
        })
        .collect()
}

fn read_vocal_samples(wav_path: &Path) -> Result<(u32, Vec<f32>)> {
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
    Ok((spec.sample_rate, samples))
}

fn create_sense_voice_recognizer(
    model_dir: &Path,
    language: Option<&str>,
) -> Result<OfflineRecognizer> {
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
    OfflineRecognizer::create(&config).context("Không khởi tạo được Sherpa-ONNX SenseVoice")
}

fn decode_segments(
    recognizer: &OfflineRecognizer,
    sample_rate: u32,
    segments: Vec<crate::SpeechSegment>,
    offset_ms: u64,
    on_progress: &mut impl FnMut(usize, usize),
) -> Result<Vec<RawSubtitleCue>> {
    let mut cues = Vec::new();
    let total_segments = segments.len();
    for (index, segment) in segments.into_iter().enumerate() {
        let stream = recognizer.create_stream();
        stream.accept_waveform(sample_rate as i32, &segment.samples);
        recognizer.decode(&stream);
        if let Some(result) = stream.get_result() {
            let text = clean_sensevoice_tags(&result.text);
            if !text.is_empty() {
                cues.push(RawSubtitleCue {
                    id: cues.len() + 1,
                    start_ms: segment.start_ms.saturating_add(offset_ms),
                    end_ms: segment.end_ms.saturating_add(offset_ms),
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
        }
        on_progress(index + 1, total_segments);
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
    use super::{build_sherpa_ocr_windows, clean_sensevoice_tags};
    use core_types::{RawSubtitleCue, SpeechMode};

    fn cue(id: usize, start_ms: u64, end_ms: u64, position: &str) -> RawSubtitleCue {
        RawSubtitleCue {
            id,
            start_ms,
            end_ms,
            raw_text: "文字".to_string(),
            asr_evidence: None,
            vtt_settings: Some(position.to_string()),
            active_face_id: None,
            is_monologue: false,
            is_crowd_chorus: false,
            speech_mode: SpeechMode::DirectDialogue,
            reverb_score: 0.0,
        }
    }

    #[test]
    fn removes_sensevoice_language_and_event_tags() {
        assert_eq!(
            clean_sensevoice_tags("<|en|><|NEUTRAL|><|Speech|>hello world"),
            "hello world"
        );
    }

    #[test]
    fn builds_padded_merged_windows_only_for_dialogue_and_clips_to_duration() {
        let cues = vec![
            cue(1, 100, 500, "line:90%"),
            cue(2, 450, 700, "line:90%"),
            cue(3, 800, 900, "line:20%"),
            cue(4, 1_100, 1_200, "line:90%"),
            cue(5, 1_300, 1_300, "line:90%"),
        ];

        let windows = build_sherpa_ocr_windows(&cues, 1_250, 100);

        assert_eq!(windows.len(), 2);
        assert_eq!(windows[0].cue_ids, vec![1, 2]);
        assert_eq!((windows[0].start_ms, windows[0].end_ms), (0, 800));
        assert_eq!(windows[1].cue_ids, vec![4]);
        assert_eq!((windows[1].start_ms, windows[1].end_ms), (1_000, 1_250));
    }
}
