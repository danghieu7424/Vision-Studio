//! Modular Native PaddleOCR ONNX (`subtitles` 10fps + `captions` 5fps) + Whisper ASR merger.

pub mod caption_filter;
pub mod captions;
pub mod shared;
pub mod subtitles;

pub use shared::{NormalizedRoi, OcrRoiConfig};

use anyhow::{Context, Result};
use captions::CaptionTracker;
use core_qa::format_vtt_timestamp;
use core_types::{RawSubtitleCue, SpeechMode};
use pure_onnx_ocr::OcrEngineBuilder;
use shared::{FRAME_H, FRAME_W, contains_cjk};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use subtitles::SubtitleTracker;

/// Separate OCR outputs for `line:90%` subtitles and `line:20%` captions.
#[derive(Debug, Clone, Default)]
pub struct OcrExtractionOutput {
    pub subtitle_cues: Vec<RawSubtitleCue>,
    pub caption_cues: Vec<RawSubtitleCue>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OcrTrack {
    Subtitles,
    Captions,
}

pub struct OcrTrackRequest {
    pub video_path: PathBuf,
    pub ocr_model_dir: PathBuf,
    pub roi: NormalizedRoi,
    pub fps: u32,
    pub track: OcrTrack,
    pub source_start_ms: u64,
    pub duration_ms: u64,
}

enum SingleOcrTracker {
    Subtitles(SubtitleTracker),
    Captions(CaptionTracker),
}

impl SingleOcrTracker {
    fn process_frame(
        &mut self,
        engine: &pure_onnx_ocr::OcrEngine,
        frame: &[u8],
        timestamp_ms: u64,
    ) -> Result<()> {
        match self {
            Self::Subtitles(tracker) => tracker.process_frame(engine, frame, timestamp_ms),
            Self::Captions(tracker) => tracker.process_frame(engine, frame, timestamp_ms),
        }
    }

    fn finalize(self, duration_ms: Option<u64>) -> Vec<RawSubtitleCue> {
        match self {
            Self::Subtitles(tracker) => tracker.finalize(duration_ms),
            Self::Captions(tracker) => tracker.finalize(duration_ms),
        }
    }
}

/// The OCR models shipped with Vision Studio, overridable for packaged installs.
pub fn default_ocr_model_dir() -> PathBuf {
    std::env::var_os("DUBBING_STUDIO_OCR_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/OCR"))
}

fn ffmpeg_command() -> Command {
    let executable = if cfg!(windows) {
        "ffmpeg.exe"
    } else {
        "ffmpeg"
    };
    let mut command = Command::new("ffmpeg");
    if let Some(root) = std::env::var_os("FFMPEG_DIR") {
        let root = PathBuf::from(root);
        for path in [root.join("bin").join(executable), root.join(executable)] {
            if path.is_file() {
                command = Command::new(path);
                break;
            }
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    command
}

impl OcrExtractionOutput {
    pub fn combined_sorted(&self) -> Vec<RawSubtitleCue> {
        let mut all = self.subtitle_cues.clone();
        all.extend(self.caption_cues.clone());
        all.sort_by_key(|c| (c.start_ms, c.vtt_settings.clone()));
        for (idx, cue) in all.iter_mut().enumerate() {
            cue.id = idx + 1;
        }
        all
    }
}

/// Extract subtitle (`line:90%`) and caption (`line:20%`) cues in a single 10fps FFmpeg pass
/// with separated `SubtitleTracker` and `CaptionTracker` state machines and progress logging.
pub fn extract_ocr_separated(
    video_path: &Path,
    ocr_model_dir: &Path,
    roi_cfg: &OcrRoiConfig,
    duration_ms: Option<u64>,
) -> Result<OcrExtractionOutput> {
    extract_ocr_separated_with_progress(video_path, ocr_model_dir, roi_cfg, duration_ms, |_, _| {})
}

/// Extract OCR tracks and report processed frames against the duration-based frame estimate.
pub fn extract_ocr_separated_with_progress<F>(
    video_path: &Path,
    ocr_model_dir: &Path,
    roi_cfg: &OcrRoiConfig,
    duration_ms: Option<u64>,
    mut on_progress: F,
) -> Result<OcrExtractionOutput>
where
    F: FnMut(usize, usize),
{
    let det_path = ocr_model_dir.join("det.onnx");
    let rec_path = ocr_model_dir.join("rec.onnx");
    let keys_path = ocr_model_dir.join("keys.txt");
    if !det_path.exists() || !rec_path.exists() || !keys_path.exists() {
        anyhow::bail!(
            "Missing OCR model files (det.onnx, rec.onnx, keys.txt) in {}",
            ocr_model_dir.display()
        );
    }

    let base_fps = roi_cfg.subtitle_fps.max(1);
    let cap_stride = (base_fps / roi_cfg.caption_fps.max(1)).max(1) as u64;
    let step_ms = (1000 / base_fps) as u64;
    let vf = format!("fps={},scale=640:360:flags=bilinear", base_fps);
    let total_frames_est = duration_ms
        .and_then(|d| usize::try_from(d.saturating_mul(base_fps as u64) / 1000).ok())
        .unwrap_or(0);
    let mut next_pct_log = 25u64;
    let mut next_progress_pct = 1u64;
    let mut frame_idx = 0u64;
    if total_frames_est > 0 {
        on_progress(0, total_frames_est);
    }

    let engine = OcrEngineBuilder::new()
        .det_model_path(det_path.to_string_lossy().as_ref())
        .rec_model_path(rec_path.to_string_lossy().as_ref())
        .dictionary_path(keys_path.to_string_lossy().as_ref())
        .det_limit_side_len(640)
        .build()
        .context("Failed to initialize pure-onnx-ocr OcrEngine")?;

    let mut child = ffmpeg_command()
        .args(["-v", "error", "-i"])
        .arg(video_path)
        .args(["-vf", &vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("Failed to spawn ffmpeg for OCR frame streaming")?;

    let mut stdout = child
        .stdout
        .take()
        .context("Failed to capture ffmpeg stdout")?;
    let mut frame_buf = vec![0u8; FRAME_W * FRAME_H * 3];

    let mut sub_tracker = SubtitleTracker::new(roi_cfg.subtitle_roi, base_fps);
    let mut cap_tracker = CaptionTracker::new(roi_cfg.caption_roi, roi_cfg.caption_fps);

    while stdout.read_exact(&mut frame_buf).is_ok() {
        let ts_ms = frame_idx * step_ms;
        sub_tracker.process_frame(&engine, &frame_buf, ts_ms)?;
        if frame_idx.is_multiple_of(cap_stride) {
            cap_tracker.process_frame(&engine, &frame_buf, ts_ms)?;
        }
        if total_frames_est > 0
            && let Some(pct) = ((frame_idx + 1) * 100).checked_div(total_frames_est as u64)
        {
            if pct >= next_progress_pct {
                let current = usize::try_from(frame_idx + 1)
                    .unwrap_or(usize::MAX)
                    .min(total_frames_est);
                on_progress(current, total_frames_est);
                next_progress_pct = pct.saturating_add(1);
            }
            if pct >= next_pct_log {
                tracing::info!(
                    "[OCR] Progress: {}% ({}/{} frames)",
                    pct.min(100),
                    frame_idx + 1,
                    total_frames_est
                );
                next_pct_log += 25;
            }
        }
        frame_idx += 1;
    }

    let _ = child.wait();
    tracing::info!("[OCR] Completed {} frames at {} fps", frame_idx, base_fps);
    if frame_idx > 0 {
        let completed_frames = usize::try_from(frame_idx).unwrap_or(usize::MAX);
        on_progress(completed_frames, completed_frames);
    }

    Ok(OcrExtractionOutput {
        subtitle_cues: sub_tracker.finalize(duration_ms),
        caption_cues: cap_tracker.finalize(duration_ms),
    })
}

/// Extract one OCR lane from a selected source window and report frame progress.
pub fn extract_ocr_track_with_progress<F>(
    request: OcrTrackRequest,
    mut on_progress: F,
) -> Result<Vec<RawSubtitleCue>>
where
    F: FnMut(usize, usize),
{
    if !(1..=60).contains(&request.fps) {
        anyhow::bail!(
            "OCR frame rate must be between 1 and 60, got {}",
            request.fps
        );
    }
    if request.duration_ms == 0 {
        anyhow::bail!("OCR source window must be longer than zero");
    }

    let det_path = request.ocr_model_dir.join("det.onnx");
    let rec_path = request.ocr_model_dir.join("rec.onnx");
    let keys_path = request.ocr_model_dir.join("keys.txt");
    if !det_path.exists() || !rec_path.exists() || !keys_path.exists() {
        anyhow::bail!(
            "Missing OCR model files (det.onnx, rec.onnx, keys.txt) in {}",
            request.ocr_model_dir.display()
        );
    }

    let engine = OcrEngineBuilder::new()
        .det_model_path(det_path.to_string_lossy().as_ref())
        .rec_model_path(rec_path.to_string_lossy().as_ref())
        .dictionary_path(keys_path.to_string_lossy().as_ref())
        .det_limit_side_len(640)
        .build()
        .context("Failed to initialize pure-onnx-ocr OcrEngine")?;

    let seek = format!("{:.3}", request.source_start_ms as f64 / 1000.0);
    let duration = format!("{:.3}", request.duration_ms as f64 / 1000.0);
    let filter = format!("fps={},scale=640:360:flags=bilinear", request.fps);
    let mut child = ffmpeg_command()
        .args(["-v", "error", "-ss"])
        .arg(seek)
        .arg("-i")
        .arg(&request.video_path)
        .arg("-t")
        .arg(duration)
        .arg("-vf")
        .arg(filter)
        .args(["-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .with_context(|| {
            format!(
                "Failed to spawn ffmpeg for OCR frame streaming: {}",
                request.video_path.display()
            )
        })?;

    let mut stdout = child
        .stdout
        .take()
        .context("Failed to capture ffmpeg stdout")?;
    let mut frame_buf = vec![0u8; FRAME_W * FRAME_H * 3];
    let mut tracker = match request.track {
        OcrTrack::Subtitles => {
            SingleOcrTracker::Subtitles(SubtitleTracker::new(request.roi, request.fps))
        }
        OcrTrack::Captions => {
            SingleOcrTracker::Captions(CaptionTracker::new(request.roi, request.fps))
        }
    };
    let total_frames =
        usize::try_from(request.duration_ms.saturating_mul(request.fps as u64) / 1000)
            .unwrap_or(usize::MAX)
            .max(1);
    let step_ms = 1000 / request.fps as u64;
    let mut frame_index = 0usize;
    let mut last_percent = 0usize;
    on_progress(0, total_frames);

    loop {
        match stdout.read_exact(&mut frame_buf) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(error) => return Err(error).context("Failed while reading OCR frames from ffmpeg"),
        }
        let timestamp_ms = frame_index as u64 * step_ms;
        tracker.process_frame(&engine, &frame_buf, timestamp_ms)?;
        frame_index += 1;
        let percent = (frame_index.saturating_mul(100) / total_frames).min(100);
        if percent > last_percent {
            on_progress(frame_index.min(total_frames), total_frames);
            last_percent = percent;
        }
    }

    let status = child
        .wait()
        .context("Failed waiting for ffmpeg OCR process")?;
    if !status.success() {
        anyhow::bail!("ffmpeg failed while decoding OCR source (status {status})");
    }

    let mut cues = tracker.finalize(Some(request.duration_ms));
    for cue in &mut cues {
        cue.start_ms = cue.start_ms.saturating_add(request.source_start_ms);
        cue.end_ms = cue.end_ms.saturating_add(request.source_start_ms);
    }
    on_progress(total_frames, total_frames);
    Ok(cues)
}

/// Backward-compatible combined OCR extractor.
pub fn extract_ocr_cues_with_roi(
    video_path: &Path,
    ocr_model_dir: &Path,
    roi_cfg: &OcrRoiConfig,
) -> Result<Vec<RawSubtitleCue>> {
    Ok(extract_ocr_separated(video_path, ocr_model_dir, roi_cfg, None)?.combined_sorted())
}

/// Export raw `RawSubtitleCue`s to WebVTT (used for intermediate `.zh.vtt` inspection).
pub fn export_raw_vtt(cues: &[RawSubtitleCue]) -> String {
    export_raw_vtt_with_speakers(cues, &HashMap::new())
}

/// Export raw OCR cues with optional voice annotations from aligned translation cues.
pub fn export_raw_vtt_with_speakers(
    cues: &[RawSubtitleCue],
    speaker_names: &HashMap<usize, String>,
) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for cue in cues {
        let s = format_vtt_timestamp(cue.start_ms);
        let e = format_vtt_timestamp(cue.end_ms);
        match &cue.vtt_settings {
            Some(settings) if !settings.is_empty() => {
                let _ = writeln!(out, "{}\n{} --> {} {}", cue.id, s, e, settings);
            }
            _ => {
                let _ = writeln!(out, "{}\n{} --> {}", cue.id, s, e);
            }
        }
        let text = if cue.vtt_settings.as_deref() != Some("line:20%")
            && let Some(speaker) = speaker_names.get(&cue.id)
            && !speaker.trim().is_empty()
            && !is_unknown_speaker(speaker)
        {
            format!("<v {}>{}", speaker.trim(), cue.raw_text)
        } else {
            cue.raw_text.clone()
        };
        let _ = writeln!(out, "{}\n", text);
    }
    out
}

fn is_unknown_speaker(speaker_id: &str) -> bool {
    matches!(
        speaker_id.trim().to_ascii_lowercase().as_str(),
        "" | "unknown" | "s_unknown"
    )
}

/// Merge OCR cues (accurate timestamps + hardcoded Hanzi + `line:20%` captions)
/// with Whisper ASR cues (missing rapid speech + `reverb_score` monologue signals).
pub fn merge_ocr_and_asr_cues(
    mut ocr_cues: Vec<RawSubtitleCue>,
    asr_cues: Vec<RawSubtitleCue>,
) -> Vec<RawSubtitleCue> {
    if ocr_cues.is_empty() {
        return asr_cues;
    }

    for ocr in ocr_cues.iter_mut() {
        if ocr.vtt_settings.as_deref() == Some("line:20%") {
            continue;
        }
        let mut best_reverb = 0.0f32;
        let mut any_monologue = false;
        for asr in &asr_cues {
            if overlap_ms(ocr.start_ms, ocr.end_ms, asr.start_ms, asr.end_ms) >= 200 {
                best_reverb = best_reverb.max(asr.reverb_score);
                if asr.is_monologue {
                    any_monologue = true;
                }
            }
        }
        ocr.reverb_score = best_reverb;
        if any_monologue || best_reverb >= 0.45 {
            ocr.is_monologue = true;
            ocr.speech_mode = SpeechMode::InnerMonologue;
        }
    }

    for mut asr in asr_cues {
        let has_ocr_match = ocr_cues.iter().any(|ocr| {
            ocr.vtt_settings.as_deref() != Some("line:20%")
                && overlap_ms(ocr.start_ms, ocr.end_ms, asr.start_ms, asr.end_ms) >= 250
        });
        if !has_ocr_match && contains_cjk(&asr.raw_text) {
            asr.vtt_settings = Some("line:90%".to_string());
            ocr_cues.push(asr);
        }
    }

    ocr_cues.sort_by_key(|c| (c.start_ms, c.vtt_settings.clone()));
    for (idx, cue) in ocr_cues.iter_mut().enumerate() {
        cue.id = idx + 1;
    }
    ocr_cues
}

fn overlap_ms(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> u64 {
    a_end.min(b_end).saturating_sub(a_start.max(b_start))
}

#[cfg(test)]
mod tests {
    use super::*;
    use shared::OcrBox;

    #[test]
    fn raw_vtt_uses_aligned_voice_tags_but_not_for_captions_or_unknowns() {
        let cues = vec![
            RawSubtitleCue {
                id: 1,
                start_ms: 1000,
                end_ms: 2000,
                raw_text: "你好".into(),
                asr_evidence: None,
                vtt_settings: Some("line:90%".into()),
                active_face_id: None,
                is_monologue: false,
                is_crowd_chorus: false,
                speech_mode: SpeechMode::DirectDialogue,
                reverb_score: 0.0,
            },
            RawSubtitleCue {
                id: 2,
                start_ms: 2100,
                end_ms: 3000,
                raw_text: "〈角色名〉".into(),
                asr_evidence: None,
                vtt_settings: Some("line:20%".into()),
                active_face_id: None,
                is_monologue: false,
                is_crowd_chorus: false,
                speech_mode: SpeechMode::NarratorSystem,
                reverb_score: 0.0,
            },
            RawSubtitleCue {
                id: 3,
                start_ms: 3100,
                end_ms: 4000,
                raw_text: "不知道".into(),
                asr_evidence: None,
                vtt_settings: Some("line:90%".into()),
                active_face_id: None,
                is_monologue: false,
                is_crowd_chorus: false,
                speech_mode: SpeechMode::DirectDialogue,
                reverb_score: 0.0,
            },
        ];
        let speakers = HashMap::from([
            (1, "郑屿".to_string()),
            (2, "许安然".to_string()),
            (3, "UNKNOWN".to_string()),
        ]);

        let vtt = export_raw_vtt_with_speakers(&cues, &speakers);

        assert!(vtt.contains("<v 郑屿>你好"));
        assert!(vtt.contains("〈角色名〉"));
        assert!(!vtt.contains("<v 许安然>"));
        assert!(vtt.contains("不知道"));
        assert!(!vtt.contains("<v UNKNOWN>"));
    }

    #[test]
    fn test_merge_ocr_and_asr_preserves_captions_and_enriches_reverb() {
        let ocr = vec![
            RawSubtitleCue {
                id: 1,
                start_ms: 450,
                end_ms: 1500,
                raw_text: "来了".into(),
                asr_evidence: None,
                vtt_settings: Some("line:90%".into()),
                active_face_id: None,
                is_monologue: false,
                is_crowd_chorus: false,
                speech_mode: SpeechMode::DirectDialogue,
                reverb_score: 0.0,
            },
            RawSubtitleCue {
                id: 2,
                start_ms: 7600,
                end_ms: 8700,
                raw_text: "〈神明境强者〉".into(),
                asr_evidence: None,
                vtt_settings: Some("line:20%".into()),
                active_face_id: None,
                is_monologue: false,
                is_crowd_chorus: false,
                speech_mode: SpeechMode::NarratorSystem,
                reverb_score: 0.0,
            },
        ];
        let asr = vec![RawSubtitleCue {
            id: 1,
            start_ms: 400,
            end_ms: 1600,
            raw_text: "来了".into(),
            asr_evidence: None,
            vtt_settings: Some("line:90%".into()),
            active_face_id: None,
            is_monologue: true,
            is_crowd_chorus: false,
            speech_mode: SpeechMode::InnerMonologue,
            reverb_score: 0.62,
        }];

        let merged = merge_ocr_and_asr_cues(ocr, asr);
        assert_eq!(merged.len(), 2);
        assert!(merged[0].is_monologue);
        assert_eq!(merged[0].reverb_score, 0.62);
        assert_eq!(merged[1].vtt_settings.as_deref(), Some("line:20%"));
    }

    #[test]
    fn test_caption_clustering_left_to_right_is_top_to_bottom() {
        let boxes = vec![
            OcrBox {
                min_x: 420.0,
                max_x: 520.0,
                min_y: 40.0,
                max_y: 65.0,
                confidence: 0.99,
                text: "陆清安".into(),
            },
            OcrBox {
                min_x: 430.0,
                max_x: 540.0,
                min_y: 70.0,
                max_y: 95.0,
                confidence: 0.98,
                text: "妖魔躯状态".into(),
            },
            OcrBox {
                min_x: 90.0,
                max_x: 190.0,
                min_y: 50.0,
                max_y: 75.0,
                confidence: 0.99,
                text: "雪天妃".into(),
            },
        ];
        let clustered = captions::cluster_caption_boxes_ltr(boxes, 640.0);
        assert_eq!(clustered, "雪天妃\n陆清安 妖魔躯状态");
    }
}
