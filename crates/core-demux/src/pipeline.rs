//! Reusable glue for pipeline callers: video → 2-stem separation (cached) → 3-stream dub mix.
//!
//! [`build_dub_mix`] reuses `<input_dir>/.tmp_<stem>/{ori,Audio}/` artifacts, so re-running the
//! pipeline only re-mixes (fast) instead of re-separating stems.

use crate::demux::demux_video;
use crate::mdx::separate_stems_with_progress;
use crate::mix::{
    MixConfig, MixStats, decode_to_stereo, encode_aac_pipe_with_progress, ensure_44k_stereo_wav,
    read_wav_stereo, render_mix_with_progress, write_wav_f32,
};
use anyhow::{Context, Result, bail};
use core_tts::VideoFreezeSegment;
use std::path::{Path, PathBuf};

const MODEL_CANDIDATES: [&str; 3] = [
    "models/Demux/Kim_Vocal_2.onnx",
    "models/Demux/UVR-MDX-NET-Voc_FT.onnx",
    "reference/models/Kim_Vocal_2.onnx",
];

/// Paths and measurements produced by [`build_dub_mix`].
#[derive(Debug, Clone)]
pub struct DubMixOutput {
    /// 44.1 kHz stereo f32 mix (`Audio/mix.wav`) for re-mixing/inspection.
    pub mix_wav: PathBuf,
    /// The same mix encoded to 48 kHz stereo AAC (`Audio/mix.aac`) for muxing.
    pub mix_aac: PathBuf,
    pub stats: MixStats,
}

/// Locate the MDX-Net vocal model: explicit path first, then the project defaults.
pub fn resolve_mdx_model(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = explicit {
        if path.exists() {
            return Ok(path.to_path_buf());
        }
        bail!("Không tìm thấy model: {}", path.display());
    }
    for candidate in MODEL_CANDIDATES {
        let path = Path::new(candidate);
        if path.exists() {
            return Ok(path.to_path_buf());
        }
    }
    bail!("Không tìm thấy model MDX-Net. Đặt Kim_Vocal_2.onnx vào models/Demux/ hoặc truyền model")
}

/// Ensure the reusable original-vocal and background stems exist for ASR and dubbing.
pub fn ensure_audio_stems(
    video: &Path,
    tmp_dir: &Path,
    model: Option<&Path>,
    threads: usize,
    force_stems: bool,
) -> Result<(PathBuf, PathBuf)> {
    ensure_audio_stems_with_progress(video, tmp_dir, model, threads, force_stems, |_, _| {})
}

/// Ensure audio stems exist and report MDX-Net chunk progress when separation is needed.
pub fn ensure_audio_stems_with_progress<F>(
    video: &Path,
    tmp_dir: &Path,
    model: Option<&Path>,
    threads: usize,
    force_stems: bool,
    mut on_progress: F,
) -> Result<(PathBuf, PathBuf)>
where
    F: FnMut(usize, usize),
{
    let audio_dir = tmp_dir.join("Audio");
    std::fs::create_dir_all(&audio_dir)?;

    let audio_ori = tmp_dir.join("ori").join("audio_ori.wav");
    if !audio_ori.exists() {
        let work_dir = tmp_dir.parent().unwrap_or_else(|| Path::new("."));
        demux_video(video, work_dir, 1, true)?;
    }

    let audio_44k = audio_dir.join("audio_44k.wav");
    if !audio_44k.exists() {
        ensure_44k_stereo_wav(&audio_ori, &audio_44k)?;
    }

    let vocals_path = audio_dir.join("vocals.wav");
    let background_path = audio_dir.join("background.wav");
    if !force_stems && vocals_path.exists() && background_path.exists() {
        tracing::info!("[Demux] Dùng lại stem đã cache: {}", audio_dir.display());
        return Ok((vocals_path, background_path));
    }

    let model_path = resolve_mdx_model(model)?;
    let source = read_wav_stereo(&audio_44k)?;
    let stems = separate_stems_with_progress(
        &source,
        &model_path,
        Default::default(),
        threads,
        &mut on_progress,
    )?;
    write_wav_f32(&vocals_path, &stems.vocals)?;
    write_wav_f32(&background_path, &stems.background)?;
    tracing::info!("[Demux] Đã lưu stem: {}", audio_dir.display());
    Ok((vocals_path, background_path))
}

/// Build the 3-stream dub mix (`dub + vocals × 0.15 + background × 1.2`, ducking + limiter).
///
/// `tmp_dir` is the `<input_dir>/.tmp_<stem>` work directory, `freezes` the explicit video
/// extensions already present in `align_aac`'s timeline. Existing demux/stem artifacts are reused unless
/// `force_stems` is set; the mix itself is always re-rendered and re-encoded.
///
/// The mix AAC is at least as long as the source video and keeps any TTS overrun rather than
/// silently trimming the end of a spoken cue.
#[allow(clippy::too_many_arguments)]
pub fn build_dub_mix(
    video: &Path,
    tmp_dir: &Path,
    align_aac: Option<&Path>,
    freezes: &[VideoFreezeSegment],
    model: Option<&Path>,
    threads: usize,
    config: &MixConfig,
    force_stems: bool,
    original_video_duration_ms: u64,
) -> Result<DubMixOutput> {
    build_dub_mix_with_progress(
        video,
        tmp_dir,
        align_aac,
        freezes,
        model,
        threads,
        config,
        force_stems,
        original_video_duration_ms,
        |_, _| {},
    )
}

/// Build the dub mix and report MDX-Net chunk progress if stem separation is required.
#[allow(clippy::too_many_arguments)]
pub fn build_dub_mix_with_progress<F>(
    video: &Path,
    tmp_dir: &Path,
    align_aac: Option<&Path>,
    freezes: &[VideoFreezeSegment],
    model: Option<&Path>,
    threads: usize,
    config: &MixConfig,
    force_stems: bool,
    original_video_duration_ms: u64,
    mut on_progress: F,
) -> Result<DubMixOutput>
where
    F: FnMut(usize, usize),
{
    build_dub_mix_with_stage_progress(
        video,
        tmp_dir,
        align_aac,
        freezes,
        model,
        threads,
        config,
        force_stems,
        original_video_duration_ms,
        |stage, current, total| {
            if stage == "MDX" {
                on_progress(current, total);
            }
        },
    )
}

/// Build the dub mix and distinguish MDX, frame-mix, and AAC-encode progress.
#[allow(clippy::too_many_arguments)]
pub fn build_dub_mix_with_stage_progress<F>(
    video: &Path,
    tmp_dir: &Path,
    align_aac: Option<&Path>,
    freezes: &[VideoFreezeSegment],
    model: Option<&Path>,
    threads: usize,
    config: &MixConfig,
    force_stems: bool,
    original_video_duration_ms: u64,
    mut on_progress: F,
) -> Result<DubMixOutput>
where
    F: FnMut(&'static str, usize, usize),
{
    let audio_dir = tmp_dir.join("Audio");
    std::fs::create_dir_all(&audio_dir)?;
    // 1-3. Split, normalize, and cache the original vocal/background stems.
    let (vocals_path, background_path) = ensure_audio_stems_with_progress(
        video,
        tmp_dir,
        model,
        threads,
        force_stems,
        |current, total| on_progress("MDX", current, total),
    )?;
    let vocals = read_wav_stereo(&vocals_path)?;
    let background = read_wav_stereo(&background_path)?;

    // 4. Decode the dub (already aligned to source timestamps by core-tts).
    let dub = match align_aac {
        Some(path) if path.exists() => {
            tracing::info!("[Mix] Giải mã thuyết minh: {}", path.display());
            Some(decode_to_stereo(path, background.sample_rate)?)
        }
        _ => {
            tracing::warn!("[Mix] Không có track thuyết minh, mix chỉ gồm giọng gốc + nhạc nền");
            None
        }
    };

    // 5. Mix 3 streams, soft-limit, then write WAV + AAC for muxing.
    let (mix, stats) = render_mix_with_progress(
        dub.as_ref(),
        &vocals,
        &background,
        freezes,
        config,
        |current, total| on_progress("Mix", current, total),
    )?;
    let mix_wav = audio_dir.join("mix.wav");
    write_wav_f32(&mix_wav, &mix)?;
    std::fs::write(
        audio_dir.join("mix_stats.json"),
        serde_json::to_string_pretty(&stats)?,
    )
    .context("Không ghi được mix_stats.json")?;

    // Keep the full mix duration so an overlong final TTS cue is not silently truncated.
    let total_freeze_ms: u64 = crate::mix::normalize_freezes(freezes)
        .iter()
        .map(|f| f.freeze_ms)
        .sum();
    let target_duration_ms = (original_video_duration_ms + total_freeze_ms).max(mix.duration_ms());
    let target_duration_sec = target_duration_ms as f64 / 1000.0;

    let mix_aac = audio_dir.join("mix.aac");
    encode_aac_pipe_with_progress(
        &mix,
        &mix_aac,
        192,
        Some(target_duration_sec),
        |current, total| on_progress("Mix AAC", current, total),
    )?;

    tracing::info!(
        "[Mix] {:.1}s | peak {:.3} → {:.3} | clip trước limiter: {} mẫu | ducking {} ({:.0}%) → {}",
        stats.duration_ms as f32 / 1000.0,
        stats.peak_before_limiter,
        stats.peak_after_limiter,
        stats.samples_over_0dbfs,
        stats.ducking,
        stats.duck_active_ratio * 100.0,
        mix_aac.display()
    );

    Ok(DubMixOutput {
        mix_wav,
        mix_aac,
        stats,
    })
}
