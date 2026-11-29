//! Video/audio ingestion, FFmpeg scene-cut detection, keyframe extraction, and scene chunking.

use anyhow::{Context, Result};
use core_types::{RawSubtitleCue, SceneChunk, SharedFrame};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

/// Probe video duration in milliseconds using `ffprobe`.
pub fn probe_duration_ms(video_path: &Path) -> Result<u64> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ])
        .arg(video_path)
        .output()
        .context("Failed to spawn ffprobe")?;

    if !output.status.success() {
        anyhow::bail!(
            "ffprobe failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let secs: f64 = String::from_utf8_lossy(&output.stdout)
        .trim()
        .parse()
        .context("Failed to parse ffprobe duration")?;
    Ok((secs * 1000.0).round() as u64)
}

/// Extract 16kHz 16-bit mono WAV audio for ASR and DSP reverb analysis.
pub fn extract_audio_16khz_mono(video_path: &Path, wav_out: &Path) -> Result<()> {
    if let Some(parent) = wav_out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let output = Command::new("ffmpeg")
        .args(["-y", "-i"])
        .arg(video_path)
        .args(["-vn", "-ac", "1", "-ar", "16000", "-sample_fmt", "s16"])
        .arg(wav_out)
        .output()
        .context("Failed to spawn ffmpeg for audio extraction")?;

    if !output.status.success() {
        anyhow::bail!(
            "ffmpeg audio extraction failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    Ok(())
}

/// Detect shot-cut timestamps (ms) using FFmpeg's `select='gt(scene,THRESHOLD)'` filter.
pub fn detect_scene_cuts(video_path: &Path, threshold: f32) -> Result<Vec<u64>> {
    let filter = format!("select='gt(scene,{:.2})',showinfo", threshold);
    let output = Command::new("ffmpeg")
        .args(["-i"])
        .arg(video_path)
        .args(["-vf", &filter, "-f", "null", "-"])
        .output()
        .context("Failed to spawn ffmpeg for scene detection")?;

    let stderr = String::from_utf8_lossy(&output.stderr);
    let mut cuts = Vec::new();
    for line in stderr.lines() {
        if let Some(pos) = line.find("pts_time:") {
            let rest = &line[pos + "pts_time:".len()..];
            if let Some(num_str) = rest.split_whitespace().next()
                && let Ok(secs) = num_str.parse::<f64>()
            {
                cuts.push((secs * 1000.0).round() as u64);
            }
        }
    }
    Ok(cuts)
}

/// Extract a single resized (`640x360`) JPEG keyframe at `timestamp_ms` into zero-copy `SharedFrame`.
pub fn extract_keyframe(video_path: &Path, timestamp_ms: u64) -> Result<SharedFrame> {
    let ts_sec = format!("{:.3}", timestamp_ms as f64 / 1000.0);
    let output = Command::new("ffmpeg")
        .args(["-ss", &ts_sec, "-i"])
        .arg(video_path)
        .args([
            "-frames:v",
            "1",
            "-vf",
            "scale=426:240:force_original_aspect_ratio=decrease",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "5",
            "pipe:1",
        ])
        .output()
        .context("Failed to spawn ffmpeg for keyframe extraction")?;

    if !output.status.success() || output.stdout.is_empty() {
        anyhow::bail!(
            "ffmpeg keyframe extraction failed at {}ms: {}",
            timestamp_ms,
            String::from_utf8_lossy(&output.stderr)
        );
    }

    Ok(SharedFrame {
        timestamp_ms,
        width: 640,
        height: 360,
        jpeg_bytes: Arc::from(output.stdout),
    })
}

/// Extract a cropped bottom-22% subtitle strip (`512px` wide JPEG) at `timestamp_ms`
/// so multimodal VLMs can read hardcoded Chinese subtitles directly without homophone errors.
pub fn extract_subtitle_strip(video_path: &Path, timestamp_ms: u64) -> Result<SharedFrame> {
    let ts_sec = format!("{:.3}", timestamp_ms as f64 / 1000.0);
    let output = Command::new("ffmpeg")
        .args(["-ss", &ts_sec, "-i"])
        .arg(video_path)
        .args([
            "-frames:v",
            "1",
            "-vf",
            "crop=iw:ih*0.22:0:ih*0.78,scale=512:-1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "6",
            "pipe:1",
        ])
        .output()
        .context("Failed to spawn ffmpeg for subtitle strip extraction")?;

    if !output.status.success() || output.stdout.is_empty() {
        anyhow::bail!(
            "ffmpeg subtitle strip extraction failed at {}ms: {}",
            timestamp_ms,
            String::from_utf8_lossy(&output.stderr)
        );
    }

    Ok(SharedFrame {
        timestamp_ms,
        width: 512,
        height: 112,
        jpeg_bytes: Arc::from(output.stdout),
    })
}

/// Group index-locked cues (`[1..N]`) into `SceneChunk`s of at most `max_chunk_ms` (e.g., 60_000 ms)
/// and at most `max_cues` cues per chunk, aligning splits to detected `scene_cuts_ms` when available.
pub fn chunk_cues_into_scenes(
    cues: &[RawSubtitleCue],
    scene_cuts_ms: &[u64],
    max_chunk_ms: u64,
) -> Vec<SceneChunk> {
    chunk_cues_into_scenes_with_limit(cues, scene_cuts_ms, max_chunk_ms, 8)
}

/// Group cues into `SceneChunk`s with explicit `max_chunk_ms` and `max_cues` limits.
pub fn chunk_cues_into_scenes_with_limit(
    cues: &[RawSubtitleCue],
    scene_cuts_ms: &[u64],
    max_chunk_ms: u64,
    max_cues: usize,
) -> Vec<SceneChunk> {
    if cues.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut current_cues = Vec::new();
    let mut chunk_start_ms = cues[0].start_ms;
    let mut cut_idx = 0usize;

    for cue in cues {
        while cut_idx < scene_cuts_ms.len() && scene_cuts_ms[cut_idx] < chunk_start_ms {
            cut_idx += 1;
        }
        let crossed_cut = cut_idx < scene_cuts_ms.len() && cue.start_ms >= scene_cuts_ms[cut_idx];
        let elapsed = cue.end_ms.saturating_sub(chunk_start_ms);

        if !current_cues.is_empty()
            && (current_cues.len() >= max_cues.max(1)
                || elapsed > max_chunk_ms
                || (crossed_cut && elapsed > 30_000))
        {
            let end_ms = current_cues
                .last()
                .map(|c: &RawSubtitleCue| c.end_ms)
                .unwrap_or(chunk_start_ms);
            chunks.push(SceneChunk {
                scene_index: chunks.len() + 1,
                start_ms: chunk_start_ms,
                end_ms,
                is_flashback: false,
                cues: std::mem::take(&mut current_cues),
                keyframes: Vec::new(),
            });
            chunk_start_ms = cue.start_ms;
        }
        current_cues.push(cue.clone());
    }

    if !current_cues.is_empty() {
        let end_ms = current_cues
            .last()
            .map(|c| c.end_ms)
            .unwrap_or(chunk_start_ms);
        chunks.push(SceneChunk {
            scene_index: chunks.len() + 1,
            start_ms: chunk_start_ms,
            end_ms,
            is_flashback: false,
            cues: current_cues,
            keyframes: Vec::new(),
        });
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_chunk_cues_respects_max_duration() {
        let cues: Vec<RawSubtitleCue> = (1..=6)
            .map(|i| RawSubtitleCue {
                id: i,
                start_ms: (i as u64 - 1) * 30_000,
                end_ms: (i as u64) * 30_000,
                raw_text: format!("Line {}", i),
                asr_evidence: None,
                vtt_settings: None,
                active_face_id: None,
                is_monologue: false,
                is_crowd_chorus: false,
                speech_mode: Default::default(),
                reverb_score: 0.0,
            })
            .collect();

        let chunks = chunk_cues_into_scenes(&cues, &[], 65_000);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].cues.len(), 2);
        assert_eq!(chunks[1].cues.len(), 2);
        assert_eq!(chunks[2].cues.len(), 2);
    }
}
