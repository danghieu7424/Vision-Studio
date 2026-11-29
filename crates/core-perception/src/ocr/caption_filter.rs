//! Position-independent recurrence analysis for OCR text that may be a video overlay.

use core_types::RawSubtitleCue;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy)]
pub struct RecurrenceSettings {
    pub min_occurrences: usize,
    pub min_separation_ms: u64,
    pub long_dwell_ms: u64,
}

impl Default for RecurrenceSettings {
    fn default() -> Self {
        Self {
            min_occurrences: 3,
            min_separation_ms: 8_000,
            long_dwell_ms: 20_000,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecurrentTextCandidate {
    pub text: String,
    pub cue_ids: Vec<usize>,
    pub occurrences: usize,
    pub first_start_ms: u64,
    pub last_end_ms: u64,
    pub regions: Vec<String>,
}

#[derive(Debug, Clone)]
struct CandidateAccumulator {
    text: String,
    cues: Vec<RawSubtitleCue>,
}

/// Find repeated OCR text without assuming that it stays in one screen position.
/// This only creates evidence groups; it never merges or edits subtitle cues.
pub fn find_recurrent_text_candidates(
    cues: &[RawSubtitleCue],
    settings: RecurrenceSettings,
) -> Vec<RecurrentTextCandidate> {
    let mut sorted: Vec<&RawSubtitleCue> = cues.iter().collect();
    sorted.sort_by_key(|cue| (cue.start_ms, cue.end_ms));

    let mut groups: Vec<CandidateAccumulator> = Vec::new();
    for cue in sorted {
        for line in cue
            .raw_text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
        {
            let normalized = normalize_candidate_text(line);
            if normalized.chars().count() < 2 {
                continue;
            }

            let group = groups.iter_mut().find(|group| {
                text_similarity(&normalize_candidate_text(&group.text), &normalized) >= 0.82
            });
            match group {
                Some(group) => group.cues.push(cue.clone()),
                None => groups.push(CandidateAccumulator {
                    text: line.to_string(),
                    cues: vec![cue.clone()],
                }),
            }
        }
    }

    groups
        .into_iter()
        .filter_map(|group| {
            let mut events: Vec<(u64, u64)> = Vec::new();
            let mut cue_ids = Vec::new();
            let mut regions = Vec::new();
            for cue in &group.cues {
                cue_ids.push(cue.id);
                let region = cue.vtt_settings.as_deref().unwrap_or("unspecified");
                if !regions.iter().any(|known| known == region) {
                    regions.push(region.to_string());
                }
                if let Some(last) = events.last_mut()
                    && cue.start_ms <= last.1.saturating_add(settings.min_separation_ms)
                {
                    last.1 = last.1.max(cue.end_ms);
                } else {
                    events.push((cue.start_ms, cue.end_ms));
                }
            }

            let first_start_ms = events.first()?.0;
            let last_end_ms = events.last()?.1;
            cue_ids.sort_unstable();
            cue_ids.dedup();
            let has_recurrence = events.len() >= settings.min_occurrences;
            let has_long_dwell = events
                .iter()
                .any(|(start, end)| end.saturating_sub(*start) >= settings.long_dwell_ms);
            if !has_recurrence && !has_long_dwell {
                return None;
            }
            let occurrences = events.len();

            Some(RecurrentTextCandidate {
                text: group.text,
                cue_ids,
                occurrences,
                first_start_ms,
                last_end_ms,
                regions,
            })
        })
        .collect()
}

fn normalize_candidate_text(text: &str) -> String {
    text.chars()
        .filter(|ch| ch.is_alphanumeric() || ('\u{4E00}'..='\u{9FFF}').contains(ch))
        .flat_map(char::to_lowercase)
        .collect()
}

fn text_similarity(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.0;
    }
    let left: Vec<char> = a.chars().collect();
    let right: Vec<char> = b.chars().collect();
    if left.is_empty() || right.is_empty() {
        return 0.0;
    }
    let common = left.iter().filter(|ch| right.contains(ch)).count();
    (2.0 * common as f32) / (left.len() + right.len()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_types::SpeechMode;

    fn cue(id: usize, start_ms: u64, end_ms: u64, text: &str, region: &str) -> RawSubtitleCue {
        RawSubtitleCue {
            id,
            start_ms,
            end_ms,
            raw_text: text.to_string(),
            asr_evidence: None,
            vtt_settings: Some(region.to_string()),
            active_face_id: None,
            is_monologue: false,
            is_crowd_chorus: false,
            speech_mode: SpeechMode::DirectDialogue,
            reverb_score: 0.0,
        }
    }

    #[test]
    fn finds_repeated_text_even_when_it_moves_between_ocr_regions() {
        let cues = vec![
            cue(1, 1_000, 2_000, "〈Channel@Studio〉", "line:20%"),
            cue(2, 20_000, 21_000, "Channel Studio", "line:90%"),
            cue(3, 50_000, 51_000, "channel-studio", "line:40%"),
        ];
        let candidates = find_recurrent_text_candidates(
            &cues,
            RecurrenceSettings {
                min_occurrences: 3,
                min_separation_ms: 1_000,
                long_dwell_ms: 30_000,
            },
        );
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].cue_ids, vec![1, 2, 3]);
        assert_eq!(candidates[0].occurrences, 3);
        assert_eq!(candidates[0].regions.len(), 3);
    }

    #[test]
    fn keeps_single_character_interjections_out_of_recurrence_candidates() {
        let cues = vec![
            cue(1, 1_000, 1_500, "嗯", "line:90%"),
            cue(2, 20_000, 20_500, "嗯", "line:90%"),
            cue(3, 50_000, 50_500, "嗯", "line:90%"),
        ];
        assert!(find_recurrent_text_candidates(&cues, RecurrenceSettings::default()).is_empty());
    }

    #[test]
    fn flags_a_long_single_overlay_without_merging_its_cue() {
        let cues = vec![cue(7, 5_000, 30_000, "Original@Studio", "line:20%")];
        let candidates = find_recurrent_text_candidates(
            &cues,
            RecurrenceSettings {
                min_occurrences: 3,
                min_separation_ms: 8_000,
                long_dwell_ms: 20_000,
            },
        );
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].cue_ids, vec![7]);
    }

    #[test]
    fn detects_a_repeated_line_inside_multiline_caption_cues() {
        let cues = vec![
            cue(1, 161_000, 162_300, "〈北京酒酒〉\n〈北酒〉", "line:20%"),
            cue(2, 172_200, 172_900, "〈北京酒酒〉", "line:20%"),
        ];
        let candidates = find_recurrent_text_candidates(
            &cues,
            RecurrenceSettings {
                min_occurrences: 2,
                min_separation_ms: 8_000,
                long_dwell_ms: 20_000,
            },
        );
        assert!(candidates.iter().any(|candidate| {
            normalize_candidate_text(&candidate.text) == "北京酒酒"
                && candidate.cue_ids == vec![1, 2]
        }));
        assert!(
            candidates
                .iter()
                .all(|candidate| !candidate.text.contains('\n'))
        );
    }
}
