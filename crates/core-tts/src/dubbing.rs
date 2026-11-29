//! In-RAM Vietnamese TTS dubbing pipeline (`Trúc Ly` via VieNeu v3-Turbo ONNX)
//! with 1.3x max FFmpeg atempo speed-up, video-freeze stretch segments, and `.tmp_<name>/TTS/{Batch,align.aac,tts_align.log}`.

use crate::core::dsp::{f32_to_i16_pcm, trim_and_fade, vocal_clarity_filter};
use crate::core::events::EventCallback;
use crate::core::normalizer::normalize;
use crate::engine::{G2pWorker, VietNEUTurboEngine, ensure_v3turbo_models};
use anyhow::{Context, Result};
use core_types::{FinalSubtitleCue, RawSubtitleCue};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const SAMPLE_RATE: usize = 48_000;
pub const MAX_TTS_SPEED: f64 = 1.3;

/// A freeze-frame extension required when a Vietnamese TTS cue exceeds `1.3x` speed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoFreezeSegment {
    /// Timestamp in the *original* video timeline where the freeze frame is inserted.
    pub at_original_ms: u64,
    /// Duration in milliseconds to freeze/stretch the video at `at_original_ms`.
    pub freeze_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TtsCueDebugEntry {
    pub cue_id: usize,
    pub original_start_ms: u64,
    pub original_end_ms: u64,
    pub aligned_start_ms: u64,
    pub aligned_end_ms: u64,
    pub raw_tts_ms: u64,
    pub speed_applied: f64,
    pub freeze_added_ms: u64,
    pub text: String,
}

#[derive(Debug, Clone)]
pub struct DubbingOutput {
    pub align_aac_path: PathBuf,
    pub log_path: PathBuf,
    pub manifest_path: PathBuf,
    pub freeze_segments: Vec<VideoFreezeSegment>,
    pub shifted_vi_cues: Vec<FinalSubtitleCue>,
    pub shifted_zh_cues: Vec<RawSubtitleCue>,
}

/// Pure alignment planner: given `(cue_id, start_ms, end_ms, raw_tts_ms)`, computes speed (`<= 1.3x`),
/// optional `VideoFreezeSegment`, and shifted timeline bounds.
pub fn plan_cue_alignment(
    start_ms: u64,
    end_ms: u64,
    raw_tts_ms: u64,
    cumulative_freeze_ms: u64,
) -> (u64, u64, f64, u64) {
    let slot_ms = end_ms.saturating_sub(start_ms).max(200);
    let aligned_start = start_ms + cumulative_freeze_ms;
    if raw_tts_ms <= slot_ms {
        return (aligned_start, aligned_start + slot_ms, 1.0, 0);
    }
    let ratio = raw_tts_ms as f64 / slot_ms as f64;
    if ratio <= MAX_TTS_SPEED {
        (aligned_start, aligned_start + slot_ms, ratio, 0)
    } else {
        let stretched_ms = ((raw_tts_ms as f64) / MAX_TTS_SPEED).ceil() as u64;
        let freeze_ms = stretched_ms.saturating_sub(slot_ms);
        (
            aligned_start,
            aligned_start + stretched_ms,
            MAX_TTS_SPEED,
            freeze_ms,
        )
    }
}

/// Shift subtitle timestamps forward for every `VideoFreezeSegment` occurring at or before the cue's end.
pub fn shift_vi_cues(
    cues: &[FinalSubtitleCue],
    freezes: &[VideoFreezeSegment],
) -> Vec<FinalSubtitleCue> {
    cues.iter()
        .map(|c| {
            let start_shift: u64 = freezes
                .iter()
                .filter(|f| f.at_original_ms <= c.start_ms)
                .map(|f| f.freeze_ms)
                .sum();
            let end_shift: u64 = freezes
                .iter()
                .filter(|f| f.at_original_ms <= c.end_ms)
                .map(|f| f.freeze_ms)
                .sum();
            let mut shifted = c.clone();
            shifted.start_ms += start_shift;
            shifted.end_ms += end_shift;
            shifted
        })
        .collect()
}

pub fn shift_zh_cues(
    cues: &[RawSubtitleCue],
    freezes: &[VideoFreezeSegment],
) -> Vec<RawSubtitleCue> {
    cues.iter()
        .map(|c| {
            let start_shift: u64 = freezes
                .iter()
                .filter(|f| f.at_original_ms <= c.start_ms)
                .map(|f| f.freeze_ms)
                .sum();
            let end_shift: u64 = freezes
                .iter()
                .filter(|f| f.at_original_ms <= c.end_ms)
                .map(|f| f.freeze_ms)
                .sum();
            let mut shifted = c.clone();
            shifted.start_ms += start_shift;
            shifted.end_ms += end_shift;
            shifted
        })
        .collect()
}

/// Run in-RAM Vietnamese TTS dubbing for all dialogue cues (`line:90%`), writing `align.aac`,
/// `Batch/dub_manifest.json`, and `tts_align.log` into `tts_tmp_dir`.
pub fn synthesize_aligned_dub(
    vi_cues: &[FinalSubtitleCue],
    zh_cues: &[RawSubtitleCue],
    tts_model_dir: &Path,
    tts_tmp_dir: &Path,
    voice: &str,
    threads: usize,
    total_video_ms: u64,
) -> Result<DubbingOutput> {
    let batch_dir = tts_tmp_dir.join("Batch");
    std::fs::create_dir_all(&batch_dir)?;

    let _committed = ort::init().commit();

    let events: Option<EventCallback> = Some(std::sync::Arc::new(|ev| {
        if let crate::core::events::TtsEvent::Log(msg) = ev {
            tracing::debug!("[TTS] {}", msg);
        }
    }));

    let v3turbo_dir = ensure_v3turbo_models(tts_model_dir, &events)?;
    let mut g2p = G2pWorker::new(tts_model_dir, None, None, events.clone())
        .context("Failed to start G2P worker for TTS")?;
    let mut engine = VietNEUTurboEngine::new(&v3turbo_dir, threads.max(2), false, &events)
        .context("Failed to load VieNeu v3-Turbo ONNX engine")?;

    let mut timeline_pcm: Vec<i16> = Vec::new();
    let mut freeze_segments: Vec<VideoFreezeSegment> = Vec::new();
    let mut debug_entries: Vec<TtsCueDebugEntry> = Vec::new();
    let mut cumulative_freeze_ms = 0u64;
    let mut log_buf = String::new();
    let _ = writeln!(
        log_buf,
        "VisionSub Studio TTS Alignment Log | voice={} | max_speed={}x",
        voice, MAX_TTS_SPEED
    );

    let dialogue_cues: Vec<&FinalSubtitleCue> = vi_cues
        .iter()
        .filter(|c| c.vtt_settings.as_deref() != Some("line:20%"))
        .collect();
    tracing::info!(
        "[TTS] Synthesizing {} dialogue cues in RAM with voice '{}'",
        dialogue_cues.len(),
        voice
    );

    for (cue_index, cue) in dialogue_cues.iter().enumerate() {
        let clean_text = cue
            .vi_text
            .replace("<i>", "")
            .replace("</i>", "")
            .replace('\n', " ");
        let normalized = normalize(&clean_text);
        if normalized.trim().is_empty() {
            continue;
        }

        let phonemes = g2p
            .phonemize(&normalized)
            .with_context(|| format!("G2P failed for cue {}", cue.id))?;
        let raw_f32 = engine
            .synthesize(&phonemes, voice)
            .with_context(|| format!("TTS synthesis failed for cue {}", cue.id))?;
        let trimmed = trim_and_fade(&raw_f32, SAMPLE_RATE, -45.0, 0.04, 0.015);
        let clarified = vocal_clarity_filter(&trimmed, SAMPLE_RATE, 60.0, 22000.0, 1.0);
        let raw_tts_ms = ((clarified.len() as u64) * 1000) / SAMPLE_RATE as u64;

        // Match TTS1: use the natural gap before the next cue (leaving 60ms breathing room)
        // before compressing speech or asking the video timeline for a freeze.
        let next_cue_start = dialogue_cues
            .get(cue_index + 1)
            .map(|next| next.start_ms.saturating_sub(60));
        let available_end_ms = next_cue_start
            .filter(|&next_start| next_start > cue.start_ms)
            .map_or(cue.end_ms, |next_start| cue.end_ms.max(next_start));
        let (aligned_start, aligned_end, speed, freeze_ms) = plan_cue_alignment(
            cue.start_ms,
            available_end_ms,
            raw_tts_ms,
            cumulative_freeze_ms,
        );

        let final_f32 = if (speed - 1.0).abs() > 0.01 {
            let target_len = ((clarified.len() as f64) / speed).round().max(1.0) as usize;
            ffmpeg_atempo_time_stretch(&clarified, speed, target_len)?
        } else {
            clarified
        };
        let cue_i16 = f32_to_i16_pcm(&final_f32);

        if freeze_ms > 0 {
            freeze_segments.push(VideoFreezeSegment {
                at_original_ms: cue.end_ms,
                freeze_ms,
            });
            cumulative_freeze_ms += freeze_ms;
        }

        let start_sample = ((aligned_start as usize) * SAMPLE_RATE) / 1000;
        let required_len = start_sample + cue_i16.len();
        if timeline_pcm.len() < required_len {
            timeline_pcm.resize(required_len, 0);
        }
        for (i, &s) in cue_i16.iter().enumerate() {
            timeline_pcm[start_sample + i] = timeline_pcm[start_sample + i].saturating_add(s);
        }

        let _ = writeln!(
            log_buf,
            "CUE[{}] orig={}..{}ms aligned={}..{}ms raw_tts={}ms speed={:.2}x freeze=+{}ms | {}",
            cue.id,
            cue.start_ms,
            cue.end_ms,
            aligned_start,
            aligned_end,
            raw_tts_ms,
            speed,
            freeze_ms,
            clean_text
        );
        debug_entries.push(TtsCueDebugEntry {
            cue_id: cue.id,
            original_start_ms: cue.start_ms,
            original_end_ms: cue.end_ms,
            aligned_start_ms: aligned_start,
            aligned_end_ms: aligned_end,
            raw_tts_ms,
            speed_applied: speed,
            freeze_added_ms: freeze_ms,
            text: clean_text,
        });
    }

    // Pad tail to match full stretched video length
    let total_target_ms = total_video_ms + cumulative_freeze_ms;
    let total_samples = ((total_target_ms as usize) * SAMPLE_RATE) / 1000;
    if timeline_pcm.len() < total_samples {
        timeline_pcm.resize(total_samples, 0);
    }

    let align_aac_path = tts_tmp_dir.join("align.aac");
    encode_pcm_pipe_to_aac(&timeline_pcm, &align_aac_path)?;

    let manifest_path = batch_dir.join("dub_manifest.json");
    std::fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&debug_entries)?,
    )?;
    let log_path = tts_tmp_dir.join("tts_align.log");
    std::fs::write(&log_path, &log_buf)?;

    let shifted_vi_cues = shift_vi_cues(vi_cues, &freeze_segments);
    let shifted_zh_cues = shift_zh_cues(zh_cues, &freeze_segments);

    Ok(DubbingOutput {
        align_aac_path,
        log_path,
        manifest_path,
        freeze_segments,
        shifted_vi_cues,
        shifted_zh_cues,
    })
}

fn encode_pcm_pipe_to_aac(samples: &[i16], out_aac: &Path) -> Result<()> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-y", "-v", "error", "-f", "s16le", "-ar", "48000", "-ac", "1", "-i", "pipe:0", "-c:a",
            "aac", "-b:a", "192k",
        ])
        .arg(out_aac)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("Failed to spawn ffmpeg for in-RAM AAC encoding")?;

    {
        let mut stdin = child
            .stdin
            .take()
            .context("Failed to open ffmpeg stdin for PCM pipe")?;
        let mut raw_bytes = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            raw_bytes.extend_from_slice(&s.to_le_bytes());
        }
        stdin.write_all(&raw_bytes)?;
    }

    let output = child.wait_with_output()?;
    if !output.status.success() {
        anyhow::bail!(
            "ffmpeg AAC encoding failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
    Ok(())
}

fn ffmpeg_atempo_time_stretch(samples: &[f32], speed: f64, target_len: usize) -> Result<Vec<f32>> {
    let mut child = Command::new("ffmpeg")
        .args([
            "-v", "error", "-f", "f32le", "-ar", "48000", "-ac", "1", "-i", "pipe:0", "-af",
        ])
        .arg(format!("atempo={speed:.8}"))
        .args(["-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("Failed to spawn ffmpeg for TTS atempo time-stretch")?;

    let mut stdout = child
        .stdout
        .take()
        .context("Failed to capture ffmpeg atempo output")?;
    let reader = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        stdout.read_to_end(&mut bytes).map(|_| bytes)
    });
    {
        let mut stdin = child
            .stdin
            .take()
            .context("Failed to open ffmpeg atempo input")?;
        let mut bytes = Vec::with_capacity(samples.len() * 4);
        for &sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        stdin.write_all(&bytes)?;
    }
    let status = child.wait()?;
    let bytes = reader
        .join()
        .map_err(|_| anyhow::anyhow!("ffmpeg atempo output reader panicked"))??;
    if !status.success() {
        anyhow::bail!("ffmpeg atempo time-stretch failed with status {status}");
    }

    let (samples_bytes, _) = bytes.as_chunks::<4>();
    let mut output: Vec<f32> = samples_bytes
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect();
    output.resize(target_len, 0.0);
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_plan_cue_alignment_caps_speed_at_1_3x_and_freezes_video() {
        // Fits at 1.0x
        let (s, e, sp, f) = plan_cue_alignment(1000, 3000, 1800, 0);
        assert_eq!((s, e, f), (1000, 3000, 0));
        assert!((sp - 1.0).abs() < 1e-6);

        // Fits at 1.25x (<= 1.3x) -> no freeze
        let (_, _, sp2, f2) = plan_cue_alignment(1000, 3000, 2500, 0);
        assert_eq!(f2, 0);
        assert!((sp2 - 1.25).abs() < 1e-6);

        // Natural silence before the next cue can be passed as a wider slot, reducing compression.
        let (_, _, sp_gap, f_gap) = plan_cue_alignment(1000, 2940, 2500, 0);
        assert_eq!(f_gap, 0);
        assert!((sp_gap - (2500.0 / 1940.0)).abs() < 1e-6);

        // 3900ms in 2000ms slot -> capped at 1.3x (3000ms) -> 1000ms video freeze!
        let (s3, e3, sp3, f3) = plan_cue_alignment(1000, 3000, 3900, 0);
        assert_eq!((s3, e3, f3), (1000, 4000, 1000));
        assert!((sp3 - 1.3).abs() < 1e-6);
    }
}
