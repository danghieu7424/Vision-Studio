//! Pipeline step 2 (Demux): FFmpeg subprocess split of the source video into
//! `ori/audio_ori.wav` (native sample rate, PCM16), `ori/video_ori.mp4` (audio stripped,
//! `-c:v copy`) and optional `frames/frame_%06d.png`.
//!
//! Boundary: this module only shells out to FFmpeg; no AI inference happens here.

use anyhow::{Context, Result, bail};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Paths produced by [`demux_video`].
#[derive(Debug, Clone)]
pub struct DemuxOutput {
    /// `<input_dir>/.tmp_<base_name>` holding every intermediate artifact.
    pub tmp_dir: PathBuf,
    /// Original audio track decoded to PCM16 (`ori/audio_ori.wav`).
    pub audio_ori: PathBuf,
    /// Video-only stream (`ori/video_ori.mp4`).
    pub video_ori: PathBuf,
    /// Extracted frames directory (`frames/`), empty when `skip_frames` is set.
    pub frames_dir: PathBuf,
}

/// Split `input_video` into audio, muted video and (optionally) fixed-fps PNG frames.
///
/// Existing artifacts are reused so re-running the pipeline never re-encodes them.
pub fn demux_video(
    input_video: &Path,
    work_dir: &Path,
    fps: u32,
    skip_frames: bool,
) -> Result<DemuxOutput> {
    if !input_video.exists() {
        bail!("Không tìm thấy file video: {}", input_video.display());
    }

    let stem = input_video
        .file_stem()
        .and_then(|s| s.to_str())
        .context("Không đọc được tên file video")?;
    let tmp_dir = work_dir.join(format!(".tmp_{}", stem));
    let ori_dir = tmp_dir.join("ori");
    let frames_dir = tmp_dir.join("frames");
    fs::create_dir_all(&ori_dir)?;

    let audio_ori = ori_dir.join("audio_ori.wav");
    let video_ori = ori_dir.join("video_ori.mp4");

    if !audio_ori.exists() {
        tracing::info!("[Demux] Trích xuất audio → {}", audio_ori.display());
        run_ffmpeg(&[
            "-y",
            "-v",
            "error",
            "-i",
            &input_video.to_string_lossy(),
            "-vn",
            "-c:a",
            "pcm_s16le",
            &audio_ori.to_string_lossy(),
        ])
        .context("FFmpeg trích xuất audio thất bại")?;
    } else {
        tracing::info!("[Demux] Dùng lại audio: {}", audio_ori.display());
    }

    if !video_ori.exists() {
        tracing::info!("[Demux] Tách video (strip audio) → {}", video_ori.display());
        run_ffmpeg(&[
            "-y",
            "-v",
            "error",
            "-i",
            &input_video.to_string_lossy(),
            "-an",
            "-c:v",
            "copy",
            &video_ori.to_string_lossy(),
        ])
        .context("FFmpeg strip audio thất bại")?;
    } else {
        tracing::info!("[Demux] Dùng lại video mute: {}", video_ori.display());
    }

    if !skip_frames {
        fs::create_dir_all(&frames_dir)?;
        let has_frames = fs::read_dir(&frames_dir)
            .map(|mut dir| dir.next().is_some())
            .unwrap_or(false);
        if !has_frames {
            let pattern = frames_dir.join("frame_%06d.png");
            tracing::info!(
                "[Demux] Trích frames ({}fps) → {}",
                fps,
                frames_dir.display()
            );
            run_ffmpeg(&[
                "-y",
                "-v",
                "error",
                "-i",
                &input_video.to_string_lossy(),
                "-vf",
                &format!("fps={}", fps.max(1)),
                &pattern.to_string_lossy(),
            ])
            .context("FFmpeg trích frames thất bại")?;
        }
    }

    Ok(DemuxOutput {
        tmp_dir,
        audio_ori,
        video_ori,
        frames_dir,
    })
}

fn run_ffmpeg(args: &[&str]) -> Result<()> {
    let output = Command::new("ffmpeg")
        .args(args)
        .output()
        .context("Không gọi được ffmpeg (hãy kiểm tra PATH)")?;
    if !output.status.success() {
        bail!(
            "ffmpeg exit {:?}: {}",
            output.status.code(),
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(())
}
