//! Shared OCR utilities: ROI geometry, pixel-diff filtering, ONNX box detection,
//! and multi-frame temporal character consensus voting.

use anyhow::Result;
use image::{DynamicImage, RgbImage};
use pure_onnx_ocr::OcrEngine;
use std::collections::HashMap;

pub const FRAME_W: usize = 640;
pub const FRAME_H: usize = 360;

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

    pub fn to_pixel_bounds(self, frame_w: usize, frame_h: usize) -> (usize, usize, usize, usize) {
        let x0 = ((self.x_min * frame_w as f32).round() as usize).min(frame_w.saturating_sub(1));
        let x1 = ((self.x_max * frame_w as f32).round() as usize).clamp(x0 + 1, frame_w);
        let y0 = ((self.y_min * frame_h as f32).round() as usize).min(frame_h.saturating_sub(1));
        let y1 = ((self.y_max * frame_h as f32).round() as usize).clamp(y0 + 1, frame_h);
        (x0, y0, x1, y1)
    }
}

/// Configurable ROIs and FPS for subtitle (`line:90%`) and caption (`line:20%`) OCR extraction.
#[derive(Debug, Clone, Copy)]
pub struct OcrRoiConfig {
    pub subtitle_roi: NormalizedRoi,
    pub caption_roi: NormalizedRoi,
    pub subtitle_fps: u32,
    pub caption_fps: u32,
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
            subtitle_fps: 10,
            caption_fps: 5,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OcrBox {
    pub min_x: f64,
    pub max_x: f64,
    pub min_y: f64,
    pub max_y: f64,
    pub confidence: f32,
    pub text: String,
}

pub fn crop_rgb24_region(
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

pub fn detect_boxes_on_rgb_slice(
    engine: &OcrEngine,
    rgb_bytes: &[u8],
    width: usize,
    height: usize,
    min_conf: f32,
    min_box_h: f64,
) -> Result<Vec<OcrBox>> {
    let Some(img_buf) = RgbImage::from_raw(width as u32, height as u32, rgb_bytes.to_vec()) else {
        return Ok(Vec::new());
    };
    let dynamic_img = DynamicImage::ImageRgb8(img_buf);
    let results = engine.run_from_image(&dynamic_img)?;

    let mut boxes = Vec::new();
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
        if (max_y - min_y) < min_box_h {
            continue;
        }
        boxes.push(OcrBox {
            min_x,
            max_x,
            min_y,
            max_y,
            confidence: res.confidence,
            text: text.to_string(),
        });
    }
    Ok(boxes)
}

pub fn mean_abs_diff(prev: &[u8], curr: &[u8]) -> f32 {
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

pub fn contains_cjk(text: &str) -> bool {
    text.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
}

pub fn text_similarity(a: &str, b: &str) -> f32 {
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

/// Majority-vote string across multiple consecutive frames, breaking ties by longer/earlier string.
pub fn vote_majority_string<S: AsRef<str>>(candidates: &[S]) -> String {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    let mut first_seen: HashMap<&str, usize> = HashMap::new();

    for (idx, item) in candidates.iter().enumerate() {
        let s = item.as_ref().trim();
        if !s.is_empty() {
            *counts.entry(s).or_insert(0) += 1;
            first_seen.entry(s).or_insert(idx);
        }
    }

    counts
        .into_iter()
        .max_by(|(s1, c1), (s2, c2)| {
            c1.cmp(c2)
                .then_with(|| s1.chars().count().cmp(&s2.chars().count()))
                .then_with(|| {
                    let i1 = first_seen.get(s1).copied().unwrap_or(usize::MAX);
                    let i2 = first_seen.get(s2).copied().unwrap_or(usize::MAX);
                    i2.cmp(&i1)
                })
        })
        .map(|(s, _)| s.to_string())
        .unwrap_or_default()
}

/// Character-level consensus voting across multi-frame OCR candidates to strip transient occlusion noise.
pub fn vote_character_consensus<S: AsRef<str>>(
    candidates: &[S],
    min_presence_ratio: f32,
) -> String {
    let valid: Vec<&str> = candidates
        .iter()
        .map(|s| s.as_ref().trim())
        .filter(|s| !s.is_empty())
        .collect();
    if valid.is_empty() {
        return String::new();
    }
    if valid.len() == 1 {
        return valid[0].to_string();
    }

    let mut best_pivot = valid[0];
    let mut best_score = -1.0f32;
    for &cand in &valid {
        let sim_sum: f32 = valid.iter().map(|&o| text_similarity(cand, o)).sum();
        if sim_sum > best_score {
            best_score = sim_sum;
            best_pivot = cand;
        }
    }

    let pivot_chars: Vec<char> = best_pivot.chars().collect();
    let min_votes = ((valid.len() as f32) * min_presence_ratio.clamp(0.1, 1.0)).ceil() as usize;
    let mut consensus = String::new();

    for (pos, &pivot_ch) in pivot_chars.iter().enumerate() {
        let mut votes: HashMap<char, usize> = HashMap::new();
        votes.insert(pivot_ch, 1);

        for &cand in &valid {
            if cand == best_pivot {
                continue;
            }
            let cand_chars: Vec<char> = cand.chars().collect();
            let start = pos.saturating_sub(2);
            let end = (pos + 3).min(cand_chars.len());
            if start < end {
                if cand_chars[start..end].contains(&pivot_ch) {
                    *votes.entry(pivot_ch).or_insert(0) += 1;
                } else if let Some(&ch) = cand_chars.get(pos) {
                    *votes.entry(ch).or_insert(0) += 1;
                }
            }
        }

        if let Some((&winner, &count)) = votes.iter().max_by_key(|&(_, c)| c)
            && count >= min_votes
        {
            consensus.push(winner);
        }
    }

    if consensus.is_empty() {
        vote_majority_string(&valid)
    } else {
        consensus
    }
}
