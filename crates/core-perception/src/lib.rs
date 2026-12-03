//! Multimodal perception: native PaddleOCR ONNX + Whisper ASR (`whisper-rs`) with energy VAD,
//! DSP reverb/monologue detection, and crowd-chorus classification.

#[cfg(feature = "asr")]
pub mod asr_ocr_diagnostics;
pub mod denoise;
pub mod ocr;
#[cfg(feature = "asr")]
pub mod sherpa;

#[cfg(feature = "asr")]
use anyhow::{Context, Result};
#[cfg(feature = "asr")]
use core_types::{RawSubtitleCue, SpeechMode};
#[cfg(feature = "asr")]
use hound::WavReader;
#[cfg(feature = "asr")]
use std::path::Path;
#[cfg(feature = "asr")]
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

/// A contiguous speech segment extracted by energy-based VAD.
#[cfg(feature = "asr")]
#[derive(Debug, Clone)]
pub struct SpeechSegment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub samples: Vec<f32>,
}

/// Segment 16kHz mono float audio into speech chunks using RMS energy VAD + 400ms hangover.
#[cfg(feature = "asr")]
pub fn segment_speech_energy_vad(samples: &[f32], sample_rate: u32) -> Vec<SpeechSegment> {
    let frame_len = (sample_rate as usize * 20) / 1000; // 20ms
    if frame_len == 0 || samples.is_empty() {
        return Vec::new();
    }

    let rms_frames: Vec<f32> = samples
        .chunks(frame_len)
        .map(|chunk| {
            let sum_sq: f32 = chunk.iter().map(|&s| s * s).sum();
            (sum_sq / chunk.len() as f32).sqrt()
        })
        .collect();

    let threshold = 0.018f32;
    let hangover_frames = 12usize; // 240ms
    let pad_frames = 4usize; // 80ms
    let mut segments = Vec::new();
    let mut in_speech = false;
    let mut seg_start_frame = 0usize;
    let mut silence_count = 0usize;

    for (idx, &rms) in rms_frames.iter().enumerate() {
        if rms >= threshold {
            if !in_speech {
                in_speech = true;
                seg_start_frame = idx.saturating_sub(pad_frames);
            }
            silence_count = 0;
        } else if in_speech {
            silence_count += 1;
            if silence_count >= hangover_frames {
                let seg_end_frame = (idx + pad_frames).min(rms_frames.len());
                let start_sample = seg_start_frame * frame_len;
                let end_sample = (seg_end_frame * frame_len).min(samples.len());
                if end_sample > start_sample {
                    segments.push(SpeechSegment {
                        start_ms: ((start_sample as u64) * 1000) / sample_rate as u64,
                        end_ms: ((end_sample as u64) * 1000) / sample_rate as u64,
                        samples: samples[start_sample..end_sample].to_vec(),
                    });
                }
                in_speech = false;
                silence_count = 0;
            }
        }
    }

    if in_speech {
        let start_sample = seg_start_frame * frame_len;
        segments.push(SpeechSegment {
            start_ms: ((start_sample as u64) * 1000) / sample_rate as u64,
            end_ms: ((samples.len() as u64) * 1000) / sample_rate as u64,
            samples: samples[start_sample..].to_vec(),
        });
    }

    segments
}

/// Run native `whisper-rs` ASR on a 16kHz mono WAV file and return index-locked `RawSubtitleCue`s.
#[cfg(feature = "asr")]
pub fn transcribe_wav_with_whisper(
    wav_path: &Path,
    model_path: &Path,
    language: &str,
) -> Result<Vec<RawSubtitleCue>> {
    transcribe_wav_with_whisper_with_progress(wav_path, model_path, language, |_, _| {})
}

/// Run Whisper and report completed VAD segments against their known total.
#[cfg(feature = "asr")]
pub fn transcribe_wav_with_whisper_with_progress<F>(
    wav_path: &Path,
    model_path: &Path,
    language: &str,
    mut on_progress: F,
) -> Result<Vec<RawSubtitleCue>>
where
    F: FnMut(usize, usize),
{
    let mut reader = WavReader::open(wav_path)
        .with_context(|| format!("Failed to open WAV file: {}", wav_path.display()))?;
    let spec = reader.spec();
    if spec.sample_rate != 16_000 {
        anyhow::bail!("Whisper requires 16000Hz WAV, got {}Hz", spec.sample_rate);
    }

    let samples: Vec<f32> = reader
        .samples::<i16>()
        .filter_map(Result::ok)
        .map(|s| s as f32 / 32768.0)
        .collect();

    let segments = segment_speech_energy_vad(&samples, spec.sample_rate);
    if segments.is_empty() {
        return Ok(Vec::new());
    }
    let total_segments = segments.len();
    on_progress(0, total_segments);

    let mut ctx_params = WhisperContextParameters::default();
    ctx_params.use_gpu(false);
    let model_str = model_path
        .to_str()
        .context("Whisper model path is not valid UTF-8")?;
    let ctx = WhisperContext::new_with_params(model_str, ctx_params)
        .with_context(|| format!("Failed to load Whisper model: {}", model_path.display()))?;
    let mut state = ctx
        .create_state()
        .context("Failed to create Whisper state")?;

    let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    params.set_language(Some(language));
    params.set_translate(false);
    params.set_print_special(false);
    params.set_print_progress(false);
    params.set_print_realtime(false);
    params.set_suppress_blank(true);
    params.set_suppress_nst(true);
    params.set_no_speech_thold(0.6);
    params.set_no_context(true);
    params.set_token_timestamps(true);
    params.set_split_on_word(true);

    let mut cues = Vec::new();
    for (segment_index, seg) in segments.into_iter().enumerate() {
        if state.full(params.clone(), &seg.samples).is_err() {
            on_progress(segment_index + 1, total_segments);
            continue;
        }
        let n = state.full_n_segments();
        for i in 0..n {
            let Some(segment) = state.get_segment(i) else {
                continue;
            };
            let Ok(raw_text) = segment.to_str() else {
                continue;
            };
            let text = raw_text.trim();
            if text.is_empty() || segment.no_speech_probability() > 0.65 {
                continue;
            }
            let mut local_start = (segment.start_timestamp().max(0) as u64) * 10;
            let mut local_end = (segment.end_timestamp().max(0) as u64) * 10;
            let n_tokens = segment.n_tokens();
            if n_tokens > 0 {
                let mut first_t0: Option<u64> = None;
                let mut last_t1: Option<u64> = None;
                for t_idx in 0..n_tokens {
                    if let Some(tok) = segment.get_token(t_idx) {
                        let td = tok.token_data();
                        if td.t0 >= 0 && td.t1 > td.t0 {
                            let t0_ms = (td.t0 as u64) * 10;
                            let t1_ms = (td.t1 as u64) * 10;
                            if first_t0.is_none() {
                                first_t0 = Some(t0_ms);
                            }
                            last_t1 = Some(t1_ms);
                        }
                    }
                }
                if let (Some(s), Some(e)) = (first_t0, last_t1)
                    && e > s
                {
                    local_start = s;
                    local_end = e;
                }
            }
            let start_ms = seg.start_ms + local_start;
            let end_ms = seg.start_ms + local_end;
            if end_ms <= start_ms {
                continue;
            }
            cues.push(RawSubtitleCue {
                id: cues.len() + 1,
                start_ms,
                end_ms,
                raw_text: text.to_string(),
                asr_evidence: None,
                vtt_settings: Some("line:90%".to_string()),
                active_face_id: None,
                is_monologue: false,
                is_crowd_chorus: false,
                speech_mode: SpeechMode::DirectDialogue,
                reverb_score: 0.0,
            });
        }
        on_progress(segment_index + 1, total_segments);
    }

    Ok(cues)
}

/// Compute an autocorrelation-based late-to-early reflection ratio (`0.0..=1.0`) on a 16kHz PCM slice.
/// Higher scores indicate artificial reverb/echo commonly used for inner monologues.
#[cfg(feature = "asr")]
pub fn compute_reverb_score(samples: &[i16], sample_rate: u32) -> f32 {
    if samples.len() < (sample_rate as usize / 10) {
        return 0.0;
    }

    let energy: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    if energy <= 1e-6 {
        return 0.0;
    }

    let min_lag = (sample_rate as usize * 25) / 1000;
    let max_lag = ((sample_rate as usize * 80) / 1000).min(samples.len() / 2);
    if min_lag >= max_lag {
        return 0.0;
    }

    let mut max_corr = 0.0f64;
    for lag in (min_lag..max_lag).step_by(4) {
        let mut cross = 0.0f64;
        for i in 0..(samples.len() - lag) {
            cross += (samples[i] as f64) * (samples[i + lag] as f64);
        }
        let norm = (cross.abs() / energy).clamp(0.0, 1.0);
        if norm > max_corr {
            max_corr = norm;
        }
    }

    max_corr as f32
}

/// Analyze a 16kHz mono WAV file and populate `reverb_score` and `speech_mode` for each cue.
#[cfg(feature = "asr")]
pub fn enrich_cues_with_audio_dsp(wav_path: &Path, cues: &mut [RawSubtitleCue]) -> Result<()> {
    let mut reader = WavReader::open(wav_path)
        .with_context(|| format!("Failed to open WAV file: {}", wav_path.display()))?;
    let spec = reader.spec();
    let samples: Vec<i16> = reader.samples::<i16>().filter_map(Result::ok).collect();

    for cue in cues.iter_mut() {
        let start_idx = ((cue.start_ms as usize) * (spec.sample_rate as usize)) / 1000;
        let end_idx =
            (((cue.end_ms as usize) * (spec.sample_rate as usize)) / 1000).min(samples.len());
        if start_idx < end_idx {
            cue.reverb_score = compute_reverb_score(&samples[start_idx..end_idx], spec.sample_rate);
        }
        cue.speech_mode = classify_speech_mode(cue, 0, 0.0);
        cue.is_monologue = cue.speech_mode == SpeechMode::InnerMonologue;
        cue.is_crowd_chorus = cue.speech_mode == SpeechMode::CrowdChorus;
    }

    Ok(())
}

/// Classify a cue's speaking mode using visual lip-sync, face count, text markers, and DSP reverb.
#[cfg(feature = "asr")]
pub fn classify_speech_mode(
    cue: &RawSubtitleCue,
    active_faces_count: usize,
    max_lip_sync_score: f32,
) -> SpeechMode {
    let text = cue.raw_text.trim();
    if text.starts_with('《') && text.ends_with('》') || text.contains("[系统]") {
        return SpeechMode::NarratorSystem;
    }

    let chorus_markers = ["参见", "恭迎", "拜见", "属下", "弟子", "我们"];
    if active_faces_count >= 3 || chorus_markers.iter().any(|m| text.contains(m)) {
        return SpeechMode::CrowdChorus;
    }

    if max_lip_sync_score < 0.15 && cue.reverb_score >= 0.45 {
        return SpeechMode::InnerMonologue;
    }

    if active_faces_count == 0 && cue.active_face_id.is_none() {
        return if cue.reverb_score < 0.15 {
            SpeechMode::NarratorSystem
        } else {
            SpeechMode::OffScreen
        };
    }

    SpeechMode::DirectDialogue
}

#[cfg(test)]
#[cfg(feature = "asr")]
mod tests {
    use super::*;

    #[test]
    fn test_reverb_score_detects_synthetic_echo() {
        let sample_rate = 16_000u32;
        let len = sample_rate as usize;
        let mut dry = vec![0i16; len];
        for (i, sample) in dry.iter_mut().enumerate().take(400) {
            *sample = ((i as f32 * 0.2).sin() * 8000.0) as i16;
        }
        let dry_score = compute_reverb_score(&dry, sample_rate);

        let mut wet = dry.clone();
        let delay = 640usize;
        for i in delay..len {
            wet[i] = wet[i].saturating_add((dry[i - delay] as f32 * 0.65) as i16);
        }
        let wet_score = compute_reverb_score(&wet, sample_rate);
        assert!(wet_score > dry_score + 0.25);
    }

    #[test]
    fn test_classify_crowd_and_monologue() {
        let mut cue = RawSubtitleCue {
            id: 1,
            start_ms: 0,
            end_ms: 2000,
            raw_text: "参见宗主".into(),
            asr_evidence: None,
            vtt_settings: None,
            active_face_id: None,
            is_monologue: false,
            is_crowd_chorus: false,
            speech_mode: SpeechMode::DirectDialogue,
            reverb_score: 0.1,
        };
        assert_eq!(classify_speech_mode(&cue, 1, 0.7), SpeechMode::CrowdChorus);

        cue.raw_text = "这到底是怎么回事".into();
        cue.reverb_score = 0.6;
        assert_eq!(
            classify_speech_mode(&cue, 1, 0.05),
            SpeechMode::InnerMonologue
        );
    }
}
