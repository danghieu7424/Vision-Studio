//! Video & original-audio freeze-frame stretching when Vietnamese TTS exceeds 1.3x speed.

use anyhow::{Context, Result};
use core_tts::VideoFreezeSegment;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Stretch video (and pad original audio with silence at the exact same split points)
/// for each `VideoFreezeSegment`. If `freezes` is empty, returns `video_path` untouched.
pub fn stretch_video_if_needed(
    video_path: &Path,
    freezes: &[VideoFreezeSegment],
    mux_tmp_dir: &Path,
    stem: &str,
) -> Result<PathBuf> {
    if freezes.is_empty() {
        return Ok(video_path.to_path_buf());
    }

    std::fs::create_dir_all(mux_tmp_dir)?;
    let out_mp4 = mux_tmp_dir.join(format!("{}_stretched.mp4", stem));

    // Merge freezes that occur at the exact same millisecond
    let mut sorted = freezes.to_vec();
    sorted.sort_by_key(|f| f.at_original_ms);
    let mut merged: Vec<VideoFreezeSegment> = Vec::new();
    for f in sorted {
        if let Some(last) = merged.last_mut()
            && last.at_original_ms == f.at_original_ms
        {
            last.freeze_ms += f.freeze_ms;
            continue;
        }
        merged.push(f);
    }

    let mut filter = String::new();
    let n_segs = merged.len() + 1;
    let mut prev_sec = 0.0f64;

    for (idx, seg) in merged.iter().enumerate() {
        let end_sec = (seg.at_original_ms as f64) / 1000.0;
        let freeze_sec = (seg.freeze_ms as f64) / 1000.0;
        let _ = writeln!(
            filter,
            "[0:v]trim=start={:.3}:end={:.3},setpts=PTS-STARTPTS,tpad=stop_duration={:.3}:stop_mode=clone[v{}];",
            prev_sec, end_sec, freeze_sec, idx
        );
        let _ = writeln!(
            filter,
            "[0:a]atrim=start={:.3}:end={:.3},asetpts=PTS-STARTPTS,apad=pad_dur={:.3}[a{}];",
            prev_sec, end_sec, freeze_sec, idx
        );
        prev_sec = end_sec;
    }

    // Final tail segment
    let tail_idx = merged.len();
    let _ = writeln!(
        filter,
        "[0:v]trim=start={:.3},setpts=PTS-STARTPTS[v{}];",
        prev_sec, tail_idx
    );
    let _ = writeln!(
        filter,
        "[0:a]atrim=start={:.3},asetpts=PTS-STARTPTS[a{}];",
        prev_sec, tail_idx
    );

    for idx in 0..n_segs {
        let _ = write!(filter, "[v{}][a{}]", idx, idx);
    }
    let _ = write!(filter, "concat=n={}:v=1:a=1[vout][aout]", n_segs);

    tracing::info!(
        "[MUX] Stretching video at {} freeze points -> {}",
        merged.len(),
        out_mp4.display()
    );
    let output = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(video_path)
        .args([
            "-filter_complex",
            &filter,
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
        ])
        .arg(&out_mp4)
        .output()
        .context("Failed to spawn ffmpeg for video freeze stretching")?;

    if !output.status.success() {
        anyhow::bail!(
            "ffmpeg video stretch failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    Ok(out_mp4)
}
