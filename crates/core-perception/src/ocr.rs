//! Native PaddleOCR ONNX (`det.onnx` + `rec.onnx` + `keys.txt`) subtitle & caption extractor,
//! plus OCR + Whisper ASR cue merger.

use anyhow::{Context, Result};
use core_types::{RawSubtitleCue, SpeechMode};
use image::{DynamicImage, RgbImage};
use pure_onnx_ocr::{OcrEngine, OcrEngineBuilder};
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};

const FRAME_W: usize = 640;
const FRAME_H: usize = 360;

/// Normalized ROI (`0.0..=1.0`) for OCR cropping.
#[derive(Debug, Clone, Copy)]
pub struct NormalizedRoi {
    pub y_min: f32,
    pub y_max: f32,
    pub x_min: f32,
    pub x_max: f32,
}

impl NormalizedRoi {
    /// Parse `y_min,y_max,x_min,x_max` (each clamped to `0.0..=1.0`).
    pub fn parse(s: &str) -> Option<Self> {
        let parts: Vec<&str> = s.split(',').map(|p| p.trim()).collect();
        if parts.len() != 4 {
            return None;
        }
        let y_min = parts[0].parse::<f32>().ok()?.clamp(0.0, 1.0);
        let y_max = parts[1].parse::<f32>().ok()?.clamp(0.0, 1.0);
        let x_min = parts[2].parse::<f32>().ok()?.clamp(0.0, 1.0);
        let x_max = parts[3].parse::<f32>().ok()?.clamp(0.0, 1.0);
        if y_max <= y_min || x_max <= x_min {
            return None;
        }
        Some(Self {
            y_min,
            y_max,
            x_min,
            x_max,
        })
    }

    fn to_pixel_bounds(self, frame_w: usize, frame_h: usize) -> (usize, usize, usize, usize) {
        let x0 = ((self.x_min * frame_w as f32).round() as usize).min(frame_w.saturating_sub(1));
        let x1 = ((self.x_max * frame_w as f32).round() as usize).clamp(x0 + 1, frame_w);
        let y0 = ((self.y_min * frame_h as f32).round() as usize).min(frame_h.saturating_sub(1));
        let y1 = ((self.y_max * frame_h as f32).round() as usize).clamp(y0 + 1, frame_h);
        (x0, y0, x1, y1)
    }
}

/// Configurable ROIs for subtitle (`line:90%`) and caption (`line:20%`) OCR extraction.
#[derive(Debug, Clone, Copy)]
pub struct OcrRoiConfig {
    pub subtitle_roi: NormalizedRoi,
    pub caption_roi: NormalizedRoi,
}

impl Default for OcrRoiConfig {
    fn default() -> Self {
        Self {
            subtitle_roi: NormalizedRoi {
                y_min: 0.78,
                y_max: 1.00,
                x_min: 0.00,
                x_max: 1.00,
            },
            caption_roi: NormalizedRoi {
                y_min: 0.05,
                y_max: 0.72,
                x_min: 0.00,
                x_max: 1.00,
            },
        }
    }
}

#[derive(Debug, Clone)]
struct ActiveTextRun {
    text: String,
    start_ms: u64,
    end_ms: u64,
    is_caption: bool,
}

/// Extract hardcoded bottom subtitles (`line:90%`) and upper/mid title captions (`line:20%`)
/// using native `pure-onnx-ocr` (`det.onnx`, `rec.onnx`, `keys.txt`) over a 4fps FFmpeg stream.
pub fn extract_ocr_cues(video_path: &Path, ocr_model_dir: &Path) -> Result<Vec<RawSubtitleCue>> {
    extract_ocr_cues_with_roi(video_path, ocr_model_dir, &OcrRoiConfig::default())
}

/// Extract OCR subtitles and captions with explicit `OcrRoiConfig` ROI bounds.
pub fn extract_ocr_cues_with_roi(
    video_path: &Path,
    ocr_model_dir: &Path,
    roi_cfg: &OcrRoiConfig,
) -> Result<Vec<RawSubtitleCue>> {
    let det_path = ocr_model_dir.join("det.onnx");
    let rec_path = ocr_model_dir.join("rec.onnx");
    let keys_path = ocr_model_dir.join("keys.txt");
    if !det_path.exists() || !rec_path.exists() || !keys_path.exists() {
        anyhow::bail!(
            "Missing OCR model files (det.onnx, rec.onnx, keys.txt) in {}",
            ocr_model_dir.display()
        );
    }

    let engine = OcrEngineBuilder::new()
        .det_model_path(det_path.to_string_lossy().as_ref())
        .rec_model_path(rec_path.to_string_lossy().as_ref())
        .dictionary_path(keys_path.to_string_lossy().as_ref())
        .det_limit_side_len(640)
        .build()
        .context("Failed to initialize pure-onnx-ocr OcrEngine")?;

    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(video_path)
        .args([
            "-vf",
            "fps=4,scale=640:360:flags=bilinear",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("Failed to spawn ffmpeg for OCR frame streaming")?;

    let mut stdout = child
        .stdout
        .take()
        .context("Failed to capture ffmpeg stdout")?;
    let frame_bytes_len = FRAME_W * FRAME_H * 3;
    let mut frame_buf = vec![0u8; frame_bytes_len];

    let mut prev_sub_roi: Vec<u8> = Vec::new();
    let mut prev_cap_roi: Vec<u8> = Vec::new();
    let mut last_sub_text = String::new();
    let mut last_cap_text = String::new();

    let mut sub_runs: Vec<ActiveTextRun> = Vec::new();
    let mut cap_runs: Vec<ActiveTextRun> = Vec::new();
    let mut active_sub: Option<ActiveTextRun> = None;
    let mut active_cap: Option<ActiveTextRun> = None;

    let (sub_x0, sub_y0, sub_x1, sub_y1) = roi_cfg.subtitle_roi.to_pixel_bounds(FRAME_W, FRAME_H);
    let (cap_x0, cap_y0, cap_x1, cap_y1) = roi_cfg.caption_roi.to_pixel_bounds(FRAME_W, FRAME_H);
    let sub_w = sub_x1 - sub_x0;
    let sub_h = sub_y1 - sub_y0;
    let cap_w = cap_x1 - cap_x0;
    let cap_h = cap_y1 - cap_y0;

    let mut frame_idx = 0u64;
    while stdout.read_exact(&mut frame_buf).is_ok() {
        let ts_ms = frame_idx * 250; // 4 fps => 250ms step

        // 1. Subtitle ROI
        let sub_slice = crop_rgb24_region(&frame_buf, FRAME_W, sub_x0, sub_y0, sub_w, sub_h);
        let sub_diff = mean_abs_diff(&prev_sub_roi, &sub_slice);
        if prev_sub_roi.is_empty() || sub_diff > 4.5 {
            prev_sub_roi = sub_slice;
            last_sub_text =
                run_ocr_on_rgb_slice(&engine, &prev_sub_roi, sub_w, sub_h, 0.65, 10.0, false)?;
        }
        update_text_run(
            &mut active_sub,
            &mut sub_runs,
            &last_sub_text,
            ts_ms,
            250,
            false,
        );

        // 2. Caption ROI (checked at 2 fps for speed)
        if frame_idx.is_multiple_of(2) {
            let cap_slice = crop_rgb24_region(&frame_buf, FRAME_W, cap_x0, cap_y0, cap_w, cap_h);
            let cap_diff = mean_abs_diff(&prev_cap_roi, &cap_slice);
            if prev_cap_roi.is_empty() || cap_diff > 7.0 {
                prev_cap_roi = cap_slice;
                last_cap_text =
                    run_ocr_on_rgb_slice(&engine, &prev_cap_roi, cap_w, cap_h, 0.78, 16.0, true)?;
            }
            update_text_run(
                &mut active_cap,
                &mut cap_runs,
                &last_cap_text,
                ts_ms,
                500,
                true,
            );
        }

        frame_idx += 1;
    }

    let _ = child.wait();
    if let Some(r) = active_sub.take() {
        sub_runs.push(r);
    }
    if let Some(r) = active_cap.take() {
        cap_runs.push(r);
    }

    let mut cues = Vec::new();
    for run in sub_runs.into_iter().chain(cap_runs) {
        if run.end_ms.saturating_sub(run.start_ms) < 250 || !contains_cjk(&run.text) {
            continue;
        }
        let raw_text = if run.is_caption {
            let cards: Vec<String> = run
                .text
                .lines()
                .map(|l| l.trim_matches(['《', '》', '〈', '〉', ' ']))
                .filter(|l| l.chars().count() >= 2)
                .map(|l| format!("〈{}〉", l))
                .collect();
            if cards.is_empty() {
                continue;
            }
            cards.join("\n")
        } else {
            run.text
        };

        cues.push(RawSubtitleCue {
            id: 0,
            start_ms: run.start_ms,
            end_ms: run.end_ms,
            raw_text,
            vtt_settings: Some(if run.is_caption {
                "line:20%".to_string()
            } else {
                "line:90%".to_string()
            }),
            active_face_id: None,
            is_monologue: false,
            is_crowd_chorus: false,
            speech_mode: if run.is_caption {
                SpeechMode::NarratorSystem
            } else {
                SpeechMode::DirectDialogue
            },
            reverb_score: 0.0,
        });
    }

    cues.sort_by_key(|c| (c.start_ms, c.vtt_settings.clone()));
    for (idx, cue) in cues.iter_mut().enumerate() {
        cue.id = idx + 1;
    }
    Ok(cues)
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

    // 1. Enrich OCR dialogue cues with Whisper DSP reverb/monologue signals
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

    // 2. Supplement with ASR cues that have no overlapping OCR dialogue cue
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

fn crop_rgb24_region(
    frame: &[u8],
    frame_w: usize,
    x0: usize,
    y0: usize,
    crop_w: usize,
    crop_h: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(crop_w * crop_h * 3);
    for y in y0..(y0 + crop_h) {
        let row_start = (y * frame_w + x0) * 3;
        let row_end = row_start + crop_w * 3;
        out.extend_from_slice(&frame[row_start..row_end]);
    }
    out
}

#[derive(Debug, Clone)]
struct OcrBox {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    text: String,
}

fn cluster_caption_boxes_ltr(boxes: Vec<OcrBox>) -> String {
    if boxes.is_empty() {
        return String::new();
    }
    let mut sorted = boxes;
    sorted.sort_by(|a, b| {
        a.min_x
            .total_cmp(&b.min_x)
            .then_with(|| a.min_y.total_cmp(&b.min_y))
    });

    let mut clusters: Vec<Vec<OcrBox>> = Vec::new();
    for b in sorted {
        let bx_mid = (b.min_x + b.max_x) * 0.5;
        let by_mid = (b.min_y + b.max_y) * 0.5;
        let target = clusters.iter_mut().find(|cluster| {
            let c_min_x = cluster.iter().map(|c| c.min_x).fold(f64::MAX, f64::min);
            let c_max_x = cluster.iter().map(|c| c.max_x).fold(f64::MIN, f64::max);
            let c_min_y = cluster.iter().map(|c| c.min_y).fold(f64::MAX, f64::min);
            let c_max_y = cluster.iter().map(|c| c.max_y).fold(f64::MIN, f64::max);
            let cx_mid = (c_min_x + c_max_x) * 0.5;
            let cy_mid = (c_min_y + c_max_y) * 0.5;
            (bx_mid - cx_mid).abs() <= 115.0 && (by_mid - cy_mid).abs() <= 65.0
        });
        match target {
            Some(c) => c.push(b),
            None => clusters.push(vec![b]),
        }
    }

    // Order distinct cards left->right (= top->bottom in VTT), tie-breaking top->bottom
    clusters.sort_by(|a, b| {
        let ax = a.iter().map(|c| c.min_x).fold(f64::MAX, f64::min);
        let bx = b.iter().map(|c| c.min_x).fold(f64::MAX, f64::min);
        let ay = a.iter().map(|c| c.min_y).fold(f64::MAX, f64::min);
        let by = b.iter().map(|c| c.min_y).fold(f64::MAX, f64::min);
        ax.total_cmp(&bx).then_with(|| ay.total_cmp(&by))
    });

    clusters
        .into_iter()
        .map(|mut cluster| {
            cluster.sort_by(|a, b| {
                a.min_y
                    .total_cmp(&b.min_y)
                    .then_with(|| a.min_x.total_cmp(&b.min_x))
            });
            cluster
                .into_iter()
                .map(|b| b.text)
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn run_ocr_on_rgb_slice(
    engine: &OcrEngine,
    rgb_bytes: &[u8],
    width: usize,
    height: usize,
    min_conf: f32,
    min_box_h: f64,
    is_caption: bool,
) -> Result<String> {
    let Some(img_buf) = RgbImage::from_raw(width as u32, height as u32, rgb_bytes.to_vec()) else {
        return Ok(String::new());
    };
    let dynamic_img = DynamicImage::ImageRgb8(img_buf);
    let results = engine.run_from_image(&dynamic_img)?;

    let mut boxes: Vec<OcrBox> = Vec::new();
    for res in results {
        if res.confidence < min_conf {
            continue;
        }
        let text = res.text.trim();
        if text.is_empty() || !contains_cjk(text) {
            continue;
        }
        let mut min_x = f64::MAX;
        let mut max_x = f64::MIN;
        let mut min_y = f64::MAX;
        let mut max_y = f64::MIN;
        for pt in res.bounding_box.exterior().points() {
            min_x = min_x.min(pt.x());
            max_x = max_x.max(pt.x());
            min_y = min_y.min(pt.y());
            max_y = max_y.max(pt.y());
        }
        let box_h = max_y - min_y;
        if box_h < min_box_h {
            continue;
        }
        boxes.push(OcrBox {
            min_x,
            max_x,
            min_y,
            max_y,
            text: text.to_string(),
        });
    }

    if is_caption {
        return Ok(cluster_caption_boxes_ltr(boxes));
    }

    boxes.sort_by(|a, b| {
        a.min_y
            .total_cmp(&b.min_y)
            .then_with(|| a.min_x.total_cmp(&b.min_x))
    });
    let joined = boxes
        .into_iter()
        .map(|b| b.text)
        .collect::<Vec<_>>()
        .join(" ");
    Ok(joined.trim().to_string())
}

fn update_text_run(
    active: &mut Option<ActiveTextRun>,
    finished: &mut Vec<ActiveTextRun>,
    text: &str,
    ts_ms: u64,
    step_ms: u64,
    is_caption: bool,
) {
    let cleaned = text.trim();
    if cleaned.is_empty() {
        if let Some(run) = active.take() {
            finished.push(run);
        }
        return;
    }

    match active {
        Some(run) if text_similarity(&run.text, cleaned) >= 0.7 => {
            run.end_ms = ts_ms + step_ms;
            if cleaned.chars().count() > run.text.chars().count() {
                run.text = cleaned.to_string();
            }
        }
        Some(run) => {
            let old = std::mem::replace(
                run,
                ActiveTextRun {
                    text: cleaned.to_string(),
                    start_ms: ts_ms,
                    end_ms: ts_ms + step_ms,
                    is_caption,
                },
            );
            finished.push(old);
        }
        None => {
            *active = Some(ActiveTextRun {
                text: cleaned.to_string(),
                start_ms: ts_ms,
                end_ms: ts_ms + step_ms,
                is_caption,
            });
        }
    }
}

fn mean_abs_diff(prev: &[u8], curr: &[u8]) -> f32 {
    if prev.len() != curr.len() || prev.is_empty() {
        return 255.0;
    }
    let mut sum = 0u64;
    let mut count = 0u64;
    for (a, b) in prev.iter().step_by(4).zip(curr.iter().step_by(4)) {
        sum += a.abs_diff(*b) as u64;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        sum as f32 / count as f32
    }
}

fn text_similarity(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.0;
    }
    let a_chars: Vec<char> = a.chars().filter(|c| !c.is_whitespace()).collect();
    let b_chars: Vec<char> = b.chars().filter(|c| !c.is_whitespace()).collect();
    if a_chars.is_empty() || b_chars.is_empty() {
        return 0.0;
    }
    let matches = a_chars.iter().filter(|c| b_chars.contains(c)).count();
    (2.0 * matches as f32) / (a_chars.len() + b_chars.len()) as f32
}

fn contains_cjk(text: &str) -> bool {
    text.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
}

fn overlap_ms(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> u64 {
    let s = a_start.max(b_start);
    let e = a_end.min(b_end);
    e.saturating_sub(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_merge_ocr_and_asr_preserves_captions_and_enriches_reverb() {
        let ocr = vec![
            RawSubtitleCue {
                id: 1,
                start_ms: 450,
                end_ms: 1500,
                raw_text: "来了".into(),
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
                text: "陆清安".into(),
            },
            OcrBox {
                min_x: 430.0,
                max_x: 540.0,
                min_y: 70.0,
                max_y: 95.0,
                text: "妖魔躯状态".into(),
            },
            OcrBox {
                min_x: 90.0,
                max_x: 190.0,
                min_y: 50.0,
                max_y: 75.0,
                text: "雪天妃".into(),
            },
        ];
        let clustered = cluster_caption_boxes_ltr(boxes);
        assert_eq!(clustered, "雪天妃\n陆清安 妖魔躯状态");
    }
}
