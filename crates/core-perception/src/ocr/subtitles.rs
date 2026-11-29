//! Subtitle OCR state machine (`10 fps`, `line:90%`):
//! pixel-diff skipping, gap-bridging for transient occlusions, multi-frame consensus voting,
//! and millisecond timestamp padding.

use super::shared::{
    FRAME_H, FRAME_W, NormalizedRoi, contains_cjk, crop_rgb24_region, detect_boxes_on_rgb_slice,
    mean_abs_diff, text_similarity, vote_character_consensus, vote_majority_string,
};
use anyhow::Result;
use core_types::{RawSubtitleCue, SpeechMode};
use pure_onnx_ocr::OcrEngine;

#[derive(Debug, Clone)]
struct SubtitleRun {
    candidates: Vec<String>,
    start_ms: u64,
    end_ms: u64,
    last_seen_ms: u64,
}

/// Stateful 10fps subtitle extractor for the bottom dialogue ROI.
pub struct SubtitleTracker {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    step_ms: u64,
    prev_roi: Vec<u8>,
    last_text: String,
    active: Option<SubtitleRun>,
    finished: Vec<SubtitleRun>,
}

impl SubtitleTracker {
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
            last_text: String::new(),
            active: None,
            finished: Vec::new(),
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
        if self.prev_roi.is_empty() || diff > 4.0 {
            self.prev_roi = slice;
            let mut boxes =
                detect_boxes_on_rgb_slice(engine, &self.prev_roi, self.w, self.h, 0.65, 9.0)?;
            boxes.sort_by(|a, b| {
                a.min_y
                    .total_cmp(&b.min_y)
                    .then_with(|| a.min_x.total_cmp(&b.min_x))
            });
            self.last_text = boxes
                .into_iter()
                .map(|b| b.text)
                .collect::<Vec<_>>()
                .join(" ")
                .trim()
                .to_string();
        }

        let cleaned = self.last_text.trim().to_string();
        if cleaned.is_empty() {
            // Allow 1-frame occlusion gap (<= 200ms) before closing the active run
            if let Some(run) = &self.active
                && ts_ms.saturating_sub(run.last_seen_ms) > 200
                && let Some(done) = self.active.take()
            {
                self.finished.push(done);
            }
            return Ok(());
        }

        match &mut self.active {
            Some(run) => {
                let rep = run
                    .candidates
                    .last()
                    .map(String::as_str)
                    .unwrap_or_default();
                if text_similarity(rep, &cleaned) >= 0.7 {
                    run.end_ms = ts_ms + self.step_ms;
                    run.last_seen_ms = ts_ms;
                    run.candidates.push(cleaned);
                } else {
                    let old = std::mem::replace(
                        run,
                        SubtitleRun {
                            candidates: vec![cleaned],
                            start_ms: ts_ms,
                            end_ms: ts_ms + self.step_ms,
                            last_seen_ms: ts_ms,
                        },
                    );
                    self.finished.push(old);
                }
            }
            None => {
                self.active = Some(SubtitleRun {
                    candidates: vec![cleaned],
                    start_ms: ts_ms,
                    end_ms: ts_ms + self.step_ms,
                    last_seen_ms: ts_ms,
                });
            }
        }
        Ok(())
    }

    pub fn finalize(mut self, duration_ms: Option<u64>) -> Vec<RawSubtitleCue> {
        if let Some(done) = self.active.take() {
            self.finished.push(done);
        }

        let mut cues: Vec<RawSubtitleCue> = Vec::new();
        for run in self.finished {
            if run.end_ms.saturating_sub(run.start_ms) < 200 {
                continue;
            }
            let voted = if run.candidates.len() >= 3 {
                vote_character_consensus(&run.candidates, 0.35)
            } else {
                vote_majority_string(&run.candidates)
            };
            if !contains_cjk(&voted) {
                continue;
            }

            // Timestamp compensation: +/- 50ms without overlapping previous cue
            let prev_end = cues.last().map(|c| c.end_ms).unwrap_or(0);
            let start_ms = run.start_ms.saturating_sub(50).max(prev_end);
            let mut end_ms = run.end_ms + 50;
            if let Some(max_dur) = duration_ms {
                end_ms = end_ms.min(max_dur);
            }
            if end_ms <= start_ms {
                end_ms = run.end_ms;
            }

            cues.push(RawSubtitleCue {
                id: cues.len() + 1,
                start_ms,
                end_ms,
                raw_text: voted,
                asr_evidence: None,
                vtt_settings: Some("line:90%".to_string()),
                active_face_id: None,
                is_monologue: false,
                is_crowd_chorus: false,
                speech_mode: SpeechMode::DirectDialogue,
                reverb_score: 0.0,
            });
        }
        cues
    }
}
