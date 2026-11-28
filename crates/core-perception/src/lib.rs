//! Multimodal perception: DSP reverb/monologue detection, crowd-chorus classification,
//! and integration with `reference/OCR/ocr-cli` for hardsub extraction.

use anyhow::{Context, Result};
use core_types::{RawSubtitleCue, SpeechMode};
use hound::WavReader;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Compute an autocorrelation-based late-to-early reflection ratio (`0.0..=1.0`) on a 16kHz PCM slice.
/// Higher scores indicate artificial reverb/echo commonly used for inner monologues.
pub fn compute_reverb_score(samples: &[i16], sample_rate: u32) -> f32 {
    if samples.len() < (sample_rate as usize / 10) {
        return 0.0;
    }

    let energy: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
    if energy <= 1e-6 {
        return 0.0;
    }

    // Check autocorrelation peaks in the 25ms..80ms echo window (400..1280 samples at 16kHz).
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

/// Extract speaker tag if present (e.g. `[陆清安]: text` or `<v 陆清安>text`).
pub fn extract_inline_speaker(raw_text: &str) -> (Option<String>, String) {
    let trimmed = raw_text.trim();
    if let Some(rest) = trimmed.strip_prefix('[')
        && let Some((speaker, body)) = rest.split_once("]:")
    {
        return (Some(speaker.trim().to_string()), body.trim().to_string());
    }
    if let Some(rest) = trimmed.strip_prefix("<v ")
        && let Some((speaker, body)) = rest.split_once('>')
    {
        return (Some(speaker.trim().to_string()), body.trim().to_string());
    }
    (None, trimmed.to_string())
}

/// Load existing VTT cues from `.merged.zh.vtt`, or fallback to `.tmp_<stem>/subtitles.zh.vtt` + `captions.zh.vtt`.
pub fn load_existing_vtt_cues(video_path: &Path, work_dir: &Path) -> Result<Vec<RawSubtitleCue>> {
    let stem = video_path
        .file_stem()
        .and_then(|s| s.to_str())
        .context("Invalid video filename")?;

    let merged_vtt = work_dir.join(format!("{}.merged.zh.vtt", stem));
    if merged_vtt.exists() {
        let content = std::fs::read_to_string(&merged_vtt)?;
        return parse_and_tag_vtt(&content);
    }

    if let Some(parent) = video_path.parent() {
        let tmp_dir = parent.join(format!(".tmp_{}", stem));
        let mut combined = Vec::new();
        for name in ["subtitles.zh.vtt", "captions.zh.vtt"] {
            let candidate = tmp_dir.join(name);
            if candidate.exists() {
                let content = std::fs::read_to_string(&candidate)?;
                combined.extend(parse_and_tag_vtt(&content)?);
            }
        }
        if !combined.is_empty() {
            combined.sort_by_key(|c| c.start_ms);
            for (idx, cue) in combined.iter_mut().enumerate() {
                cue.id = idx + 1;
            }
            return Ok(combined);
        }
    }

    Ok(Vec::new())
}

fn parse_and_tag_vtt(vtt_content: &str) -> Result<Vec<RawSubtitleCue>> {
    let mut cues = core_qa::parse_vtt_cues(vtt_content)?;
    for cue in &mut cues {
        let (speaker, cleaned) = extract_inline_speaker(&cue.raw_text);
        if speaker.is_some() {
            cue.active_face_id = speaker;
            cue.raw_text = cleaned;
        }
    }
    Ok(cues)
}

/// Invoke `reference/OCR/ocr-cli/ocr-cli.exe` on a video file and parse the merged `.vtt` cues.
pub fn run_reference_ocr_cli(
    ocr_cli_exe: &Path,
    models_dir: &Path,
    video_path: &Path,
    output_dir: &Path,
) -> Result<(PathBuf, Vec<RawSubtitleCue>)> {
    std::fs::create_dir_all(output_dir)?;
    let status = Command::new(ocr_cli_exe)
        .arg("--input")
        .arg(video_path)
        .arg("--output")
        .arg(output_dir)
        .arg("--models")
        .arg(models_dir)
        .status()
        .with_context(|| format!("Failed to spawn {}", ocr_cli_exe.display()))?;

    if !status.success() {
        anyhow::bail!("ocr-cli exited with status {}", status);
    }

    let stem = video_path
        .file_stem()
        .and_then(|s| s.to_str())
        .context("Invalid video filename")?;
    let merged_vtt = output_dir.join(format!("{}.merged.zh.vtt", stem));
    let vtt_content = std::fs::read_to_string(&merged_vtt)
        .with_context(|| format!("Missing OCR output VTT: {}", merged_vtt.display()))?;
    let cues = parse_and_tag_vtt(&vtt_content)?;

    Ok((merged_vtt, cues))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reverb_score_detects_synthetic_echo() {
        let sample_rate = 16_000u32;
        let len = sample_rate as usize; // 1 second
        let mut dry = vec![0i16; len];
        for (i, sample) in dry.iter_mut().enumerate().take(400) {
            *sample = ((i as f32 * 0.2).sin() * 8000.0) as i16;
        }
        let dry_score = compute_reverb_score(&dry, sample_rate);

        let mut wet = dry.clone();
        let delay = 640usize; // 40ms echo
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
