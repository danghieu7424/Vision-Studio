//! Caption OCR state machine (`5 fps`, `line:20%`):
//! supports horizontal & vertical title cards, 2-phase watermark frequency filtering (>40%),
//! left->right = top->bottom card clustering, and multi-frame voting.

use super::shared::{
    FRAME_H, FRAME_W, NormalizedRoi, OcrBox, contains_cjk, crop_rgb24_region,
    detect_boxes_on_rgb_slice, mean_abs_diff, text_similarity, vote_majority_string,
};
use anyhow::Result;
use core_types::{RawSubtitleCue, SpeechMode};
use pure_onnx_ocr::OcrEngine;
use std::collections::HashMap;

#[derive(Debug, Clone)]
struct SampledCaptionFrame {
    ts_ms: u64,
    boxes: Vec<OcrBox>,
}

#[derive(Debug, Clone)]
struct CaptionRun {
    candidates: Vec<String>,
    start_ms: u64,
    end_ms: u64,
}

/// Stateful 5fps caption extractor with 2-phase watermark filtering and vertical/horizontal clustering.
pub struct CaptionTracker {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    step_ms: u64,
    prev_roi: Vec<u8>,
    last_boxes: Vec<OcrBox>,
    samples: Vec<SampledCaptionFrame>,
}

impl CaptionTracker {
    pub fn new(roi: NormalizedRoi, fps: u32) -> Self {
        let (x0, y0, x1, y1) = roi.to_pixel_bounds(FRAME_W, FRAME_H);
        let step_ms = (1000 / fps.max(1)) as u64;
        Self {
            x0,
            y0,
            w: x1 - x0,
            h: y1 - y0,
            step_ms,
            prev_roi: Vec::new(),
            last_boxes: Vec::new(),
            samples: Vec::new(),
        }
    }

    pub fn process_frame(
        &mut self,
        engine: &OcrEngine,
        frame_buf: &[u8],
        ts_ms: u64,
    ) -> Result<()> {
        let slice = crop_rgb24_region(frame_buf, FRAME_W, self.x0, self.y0, self.w, self.h);
        let diff = mean_abs_diff(&self.prev_roi, &slice);
        if self.prev_roi.is_empty() || diff > 6.5 {
            self.prev_roi = slice;
            self.last_boxes =
                detect_boxes_on_rgb_slice(engine, &self.prev_roi, self.w, self.h, 0.78, 15.0)?;
        }
        self.samples.push(SampledCaptionFrame {
            ts_ms,
            boxes: self.last_boxes.clone(),
        });
        Ok(())
    }

    pub fn finalize(self, duration_ms: Option<u64>) -> Vec<RawSubtitleCue> {
        let total = self.samples.len();
        if total == 0 {
            return Vec::new();
        }

        // Phase 2: Watermark frequency filter (text appearing at same quantized region >40% of frames)
        let mut freq: HashMap<(String, usize, usize), usize> = HashMap::new();
        for sample in &self.samples {
            for b in &sample.boxes {
                let qx = (b.min_x / 40.0).round() as usize;
                let qy = (b.min_y / 40.0).round() as usize;
                *freq.entry((b.text.clone(), qx, qy)).or_insert(0) += 1;
            }
        }
        let max_allowed = ((total as f32) * 0.40).ceil() as usize;

        let mut runs: Vec<CaptionRun> = Vec::new();
        let mut active: Option<CaptionRun> = None;

        for sample in self.samples {
            let filtered: Vec<OcrBox> = sample
                .boxes
                .into_iter()
                .filter(|b| {
                    let qx = (b.min_x / 40.0).round() as usize;
                    let qy = (b.min_y / 40.0).round() as usize;
                    freq.get(&(b.text.clone(), qx, qy)).copied().unwrap_or(0) <= max_allowed
                })
                .collect();

            let text = cluster_caption_boxes_ltr(filtered, self.w as f64);
            if text.is_empty() {
                if let Some(done) = active.take() {
                    runs.push(done);
                }
                continue;
            }

            match &mut active {
                Some(run) => {
                    let rep = run
                        .candidates
                        .last()
                        .map(String::as_str)
                        .unwrap_or_default();
                    if text_similarity(rep, &text) >= 0.7 {
                        run.end_ms = sample.ts_ms + self.step_ms;
                        run.candidates.push(text);
                    } else {
                        let old = std::mem::replace(
                            run,
                            CaptionRun {
                                candidates: vec![text],
                                start_ms: sample.ts_ms,
                                end_ms: sample.ts_ms + self.step_ms,
                            },
                        );
                        runs.push(old);
                    }
                }
                None => {
                    active = Some(CaptionRun {
                        candidates: vec![text],
                        start_ms: sample.ts_ms,
                        end_ms: sample.ts_ms + self.step_ms,
                    });
                }
            }
        }
        if let Some(done) = active.take() {
            runs.push(done);
        }

        let mut cues = Vec::new();
        for run in runs {
            if run.end_ms.saturating_sub(run.start_ms) < 500 {
                continue;
            }
            let voted = vote_majority_string(&run.candidates);
            let cards: Vec<String> = voted
                .lines()
                .map(|l| l.trim_matches(['《', '》', '〈', '〉', ' ']))
                .filter(|l| l.chars().count() >= 2 && contains_cjk(l))
                .map(|l| format!("〈{}〉", l))
                .collect();
            if cards.is_empty() {
                continue;
            }

            let mut end_ms = run.end_ms + 100;
            if let Some(max_dur) = duration_ms {
                end_ms = end_ms.min(max_dur);
            }
            cues.push(RawSubtitleCue {
                id: cues.len() + 1,
                start_ms: run.start_ms,
                end_ms,
                raw_text: cards.join("\n"),
                asr_evidence: None,
                vtt_settings: Some("line:20%".to_string()),
                active_face_id: None,
                is_monologue: false,
                is_crowd_chorus: false,
                speech_mode: SpeechMode::NarratorSystem,
                reverb_score: 0.0,
            });
        }
        cues
    }
}

/// Group caption boxes into distinct title cards (supporting vertical columns & horizontal text),
/// ordered left->right = top->bottom in WebVTT.
pub fn cluster_caption_boxes_ltr(boxes: Vec<OcrBox>, roi_w: f64) -> String {
    if boxes.is_empty() {
        return String::new();
    }
    let mut sorted = boxes;
    sorted.sort_by(|a, b| {
        a.min_x
            .total_cmp(&b.min_x)
            .then_with(|| a.min_y.total_cmp(&b.min_y))
    });

    let col_tol = (roi_w * 0.06).max(32.0);
    let mut clusters: Vec<Vec<OcrBox>> = Vec::new();
    for b in sorted {
        let bx_mid = (b.min_x + b.max_x) * 0.5;
        let by_mid = (b.min_y + b.max_y) * 0.5;
        let is_vertical = (b.max_y - b.min_y) > (b.max_x - b.min_x) * 1.2;

        let target = clusters.iter_mut().find(|cluster| {
            let c_min_x = cluster.iter().map(|c| c.min_x).fold(f64::MAX, f64::min);
            let c_max_x = cluster.iter().map(|c| c.max_x).fold(f64::MIN, f64::max);
            let c_min_y = cluster.iter().map(|c| c.min_y).fold(f64::MAX, f64::min);
            let c_max_y = cluster.iter().map(|c| c.max_y).fold(f64::MIN, f64::max);
            let cx_mid = (c_min_x + c_max_x) * 0.5;
            let cy_mid = (c_min_y + c_max_y) * 0.5;
            if is_vertical {
                (bx_mid - cx_mid).abs() <= col_tol && (by_mid - cy_mid).abs() <= 140.0
            } else {
                (bx_mid - cx_mid).abs() <= 115.0 && (by_mid - cy_mid).abs() <= 65.0
            }
        });

        match target {
            Some(c) => c.push(b),
            None => clusters.push(vec![b]),
        }
    }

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
            let vertical_count = cluster
                .iter()
                .filter(|b| (b.max_y - b.min_y) > (b.max_x - b.min_x) * 1.2)
                .count();
            if vertical_count > cluster.len() / 2 {
                // Vertical column: read top->bottom, join without spaces
                cluster.sort_by(|a, b| {
                    a.min_y
                        .total_cmp(&b.min_y)
                        .then_with(|| a.min_x.total_cmp(&b.min_x))
                });
                cluster
                    .into_iter()
                    .map(|b| b.text)
                    .collect::<Vec<_>>()
                    .join("")
            } else {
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
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}
