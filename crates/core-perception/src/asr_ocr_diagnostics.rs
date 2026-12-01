use crate::sherpa::SherpaWindowResult;
use core_types::RawSubtitleCue;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

const MIN_REPEATED_FRAGMENT_CHARS: usize = 4;
const MAX_REPEATED_FRAGMENT_CHARS: usize = 12;
const MIN_REPEATED_FRAGMENT_CUES: usize = 3;
const MIN_MATCH_OVERLAP_MS: u64 = 150;
const MIN_MATCH_SIMILARITY: f32 = 0.5;

#[derive(Debug, Clone, Copy, Serialize)]
pub struct DiagnosticRange {
    pub start_ms: u64,
    pub end_ms: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct RepeatedTextFragment {
    pub text: String,
    pub cue_ids: Vec<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SpanMatch {
    pub sherpa_cue_id: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    pub overlap_ms: u64,
    pub char_similarity: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct WindowMatch {
    pub window_start_ms: u64,
    pub window_end_ms: u64,
    pub spans: Vec<SpanMatch>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OcrCueDiagnostic {
    pub cue_id: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub raw_text: String,
    pub recurring_fragments: Vec<String>,
    pub normalized_text_without_recurring_fragments: String,
    pub text_status: String,
    pub sherpa_vad_matches: Vec<SpanMatch>,
    pub sherpa_ocr_window_matches: Vec<WindowMatch>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SherpaVadDiagnostic {
    pub cue_id: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    pub status: String,
    pub overlapping_ocr_cue_ids: Vec<usize>,
    pub recovery_candidate_id: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RecoveryCandidate {
    pub candidate_id: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    pub source: String,
    pub timing_quality: String,
    pub reason: String,
    pub overlapping_ocr_cue_ids: Vec<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AsrOcrDiagnosticReport {
    pub schema_version: u32,
    pub range: DiagnosticRange,
    pub padding_ms: u64,
    pub repeated_text_fragment_min_cues: usize,
    pub repeated_text_fragments: Vec<RepeatedTextFragment>,
    pub ocr_cues: Vec<OcrCueDiagnostic>,
    pub sherpa_vad_spans: Vec<SherpaVadDiagnostic>,
    pub sherpa_ocr_windows: Vec<SherpaWindowResult>,
    pub recovery_candidates: Vec<RecoveryCandidate>,
}

pub fn build_asr_ocr_diagnostic(
    range: DiagnosticRange,
    padding_ms: u64,
    ocr_cues: &[RawSubtitleCue],
    sherpa_vad_cues: &[RawSubtitleCue],
    sherpa_window_results: &[SherpaWindowResult],
) -> AsrOcrDiagnosticReport {
    let ocr_cues: Vec<&RawSubtitleCue> = ocr_cues
        .iter()
        .filter(|cue| {
            cue.vtt_settings.as_deref() == Some("line:90%")
                && overlaps_range(cue.start_ms, cue.end_ms, range)
        })
        .collect();
    let sherpa_vad_cues: Vec<&RawSubtitleCue> = sherpa_vad_cues
        .iter()
        .filter(|cue| overlaps_range(cue.start_ms, cue.end_ms, range))
        .collect();

    let repeated_text_fragments = find_repeated_text_fragments(&ocr_cues);
    let cue_text: Vec<(usize, String, Vec<String>, String)> = ocr_cues
        .iter()
        .map(|cue| {
            let normalized = normalize_text(&cue.raw_text);
            let fragments = repeated_text_fragments
                .iter()
                .filter(|fragment| normalized.contains(&normalize_text(&fragment.text)))
                .map(|fragment| fragment.text.clone())
                .collect::<Vec<_>>();
            let cleaned = remove_repeated_fragments(&cue.raw_text, &fragments);
            let status = if normalized.is_empty() {
                "empty_ocr_text"
            } else if fragments.is_empty() {
                "no_repeated_fragment_detected"
            } else if cleaned.is_empty() {
                "watermark_only_candidate"
            } else {
                "possible_watermark_contamination"
            };
            (cue.id, cleaned, fragments, status.to_string())
        })
        .collect();

    let ocr_diagnostics = ocr_cues
        .iter()
        .map(|cue| {
            let (_, cleaned_text, fragments, text_status) = cue_text
                .iter()
                .find(|(cue_id, _, _, _)| cue.id == *cue_id)
                .expect("diagnostic text was built for every selected OCR cue");

            let sherpa_vad_matches = sherpa_vad_cues
                .iter()
                .filter_map(|sherpa| build_span_match(cue, sherpa, cleaned_text))
                .collect();
            let sherpa_ocr_window_matches = sherpa_window_results
                .iter()
                .filter(|result| result.window.cue_ids.contains(&cue.id))
                .map(|result| WindowMatch {
                    window_start_ms: result.window.start_ms,
                    window_end_ms: result.window.end_ms,
                    spans: result
                        .cues
                        .iter()
                        .filter_map(|sherpa| build_span_match(cue, sherpa, cleaned_text))
                        .collect(),
                })
                .collect();

            OcrCueDiagnostic {
                cue_id: cue.id,
                start_ms: cue.start_ms,
                end_ms: cue.end_ms,
                raw_text: cue.raw_text.clone(),
                recurring_fragments: fragments.clone(),
                normalized_text_without_recurring_fragments: cleaned_text.clone(),
                text_status: text_status.clone(),
                sherpa_vad_matches,
                sherpa_ocr_window_matches,
            }
        })
        .collect();

    let mut recovery_candidates = Vec::new();
    let sherpa_vad_diagnostics = sherpa_vad_cues
        .iter()
        .map(|sherpa| {
            let overlaps: Vec<(&RawSubtitleCue, u64, f32, &str)> = ocr_cues
                .iter()
                .filter_map(|ocr| {
                    let overlap =
                        overlap_ms(sherpa.start_ms, sherpa.end_ms, ocr.start_ms, ocr.end_ms);
                    if overlap == 0 {
                        return None;
                    }
                    let (_, cleaned_text, _, text_status) = cue_text
                        .iter()
                        .find(|(cue_id, _, _, _)| ocr.id == *cue_id)
                        .expect("diagnostic text was built for every selected OCR cue");
                    Some((
                        *ocr,
                        overlap,
                        character_similarity(cleaned_text, &sherpa.raw_text),
                        text_status.as_str(),
                    ))
                })
                .collect();
            let has_text_match = overlaps.iter().any(|(_, overlap, similarity, _)| {
                *overlap >= MIN_MATCH_OVERLAP_MS && *similarity >= MIN_MATCH_SIMILARITY
            });
            let all_overlapping_ocr_is_unreadable = !overlaps.is_empty()
                && overlaps.iter().all(|(_, _, _, status)| {
                    matches!(*status, "empty_ocr_text" | "watermark_only_candidate")
                });
            let can_propose_recovery = !has_text_match
                && (overlaps.is_empty() || all_overlapping_ocr_is_unreadable);

            let candidate_id = if can_propose_recovery {
                let id = recovery_candidates.len() + 1;
                let reason = if overlaps.is_empty() {
                    "Sherpa VAD detected speech with no overlapping OCR dialogue cue"
                } else {
                    "Overlapping OCR dialogue cues are empty or contain only recurring text fragments"
                };
                recovery_candidates.push(RecoveryCandidate {
                    candidate_id: id,
                    start_ms: sherpa.start_ms,
                    end_ms: sherpa.end_ms,
                    text: sherpa.raw_text.clone(),
                    source: "sherpa_vad".to_string(),
                    timing_quality: "approximate_vad_segment".to_string(),
                    reason: reason.to_string(),
                    overlapping_ocr_cue_ids: overlaps.iter().map(|(cue, _, _, _)| cue.id).collect(),
                });
                Some(id)
            } else {
                None
            };

            let status = if has_text_match {
                "ocr_text_supported"
            } else if overlaps.is_empty() {
                "speech_without_ocr_cue"
            } else if all_overlapping_ocr_is_unreadable {
                "speech_over_watermark_or_empty_ocr"
            } else {
                "text_mismatch_needs_review"
            };

            SherpaVadDiagnostic {
                cue_id: sherpa.id,
                start_ms: sherpa.start_ms,
                end_ms: sherpa.end_ms,
                text: sherpa.raw_text.clone(),
                status: status.to_string(),
                overlapping_ocr_cue_ids: overlaps.iter().map(|(cue, _, _, _)| cue.id).collect(),
                recovery_candidate_id: candidate_id,
            }
        })
        .collect();

    AsrOcrDiagnosticReport {
        schema_version: 1,
        range,
        padding_ms,
        repeated_text_fragment_min_cues: MIN_REPEATED_FRAGMENT_CUES,
        repeated_text_fragments,
        ocr_cues: ocr_diagnostics,
        sherpa_vad_spans: sherpa_vad_diagnostics,
        sherpa_ocr_windows: sherpa_window_results.to_vec(),
        recovery_candidates,
    }
}

fn build_span_match(
    ocr: &RawSubtitleCue,
    sherpa: &RawSubtitleCue,
    cleaned_ocr_text: &str,
) -> Option<SpanMatch> {
    let overlap = overlap_ms(ocr.start_ms, ocr.end_ms, sherpa.start_ms, sherpa.end_ms);
    (overlap > 0).then(|| SpanMatch {
        sherpa_cue_id: sherpa.id,
        start_ms: sherpa.start_ms,
        end_ms: sherpa.end_ms,
        text: sherpa.raw_text.clone(),
        overlap_ms: overlap,
        char_similarity: character_similarity(cleaned_ocr_text, &sherpa.raw_text),
    })
}

fn find_repeated_text_fragments(cues: &[&RawSubtitleCue]) -> Vec<RepeatedTextFragment> {
    let mut fragment_cues = BTreeMap::<String, BTreeSet<usize>>::new();
    for cue in cues {
        let chars: Vec<char> = normalize_text(&cue.raw_text).chars().collect();
        let max_len = chars.len().min(MAX_REPEATED_FRAGMENT_CHARS);
        if max_len < MIN_REPEATED_FRAGMENT_CHARS {
            continue;
        }
        for length in MIN_REPEATED_FRAGMENT_CHARS..=max_len {
            for start in 0..=chars.len() - length {
                let fragment: String = chars[start..start + length].iter().collect();
                fragment_cues.entry(fragment).or_default().insert(cue.id);
            }
        }
    }

    let mut candidates: Vec<RepeatedTextFragment> = fragment_cues
        .into_iter()
        .filter(|(_, cue_ids)| cue_ids.len() >= MIN_REPEATED_FRAGMENT_CUES)
        .map(|(text, cue_ids)| RepeatedTextFragment {
            text,
            cue_ids: cue_ids.into_iter().collect(),
        })
        .collect();
    candidates.sort_by(|left, right| {
        right
            .cue_ids
            .len()
            .cmp(&left.cue_ids.len())
            .then_with(|| right.text.chars().count().cmp(&left.text.chars().count()))
            .then_with(|| left.text.cmp(&right.text))
    });

    let mut selected: Vec<RepeatedTextFragment> = Vec::new();
    for candidate in candidates {
        let redundant = selected.iter().any(|longer| {
            longer.text.contains(&candidate.text)
                && candidate
                    .cue_ids
                    .iter()
                    .all(|cue_id| longer.cue_ids.contains(cue_id))
        });
        if !redundant {
            selected.push(candidate);
        }
    }
    selected.sort_by(|left, right| left.text.cmp(&right.text));
    selected
}

fn remove_repeated_fragments(text: &str, fragments: &[String]) -> String {
    let mut cleaned = normalize_text(text);
    let mut fragments = fragments.to_vec();
    fragments.sort_by_key(|fragment| std::cmp::Reverse(fragment.chars().count()));
    for fragment in fragments {
        cleaned = cleaned.replace(&normalize_text(&fragment), "");
    }
    cleaned
}

fn normalize_text(text: &str) -> String {
    text.chars()
        .filter(|character| {
            character.is_alphanumeric() || ('\u{4E00}'..='\u{9FFF}').contains(character)
        })
        .flat_map(char::to_lowercase)
        .collect()
}

fn character_similarity(left: &str, right: &str) -> f32 {
    let left: Vec<char> = normalize_text(left).chars().collect();
    let right: Vec<char> = normalize_text(right).chars().collect();
    if left.is_empty() || right.is_empty() {
        return 0.0;
    }
    let (shorter, longer) = if left.len() <= right.len() {
        (&left, &right)
    } else {
        (&right, &left)
    };
    let mut previous = vec![0usize; shorter.len() + 1];
    let mut current = vec![0usize; shorter.len() + 1];
    for longer_char in longer {
        for (index, shorter_char) in shorter.iter().enumerate() {
            current[index + 1] = if longer_char == shorter_char {
                previous[index] + 1
            } else {
                current[index].max(previous[index + 1])
            };
        }
        std::mem::swap(&mut previous, &mut current);
        current.fill(0);
    }
    previous[shorter.len()] as f32 / shorter.len() as f32
}

fn overlap_ms(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> u64 {
    a_end.min(b_end).saturating_sub(a_start.max(b_start))
}

fn overlaps_range(start_ms: u64, end_ms: u64, range: DiagnosticRange) -> bool {
    overlap_ms(start_ms, end_ms, range.start_ms, range.end_ms) > 0
}

#[cfg(test)]
mod tests {
    use super::{DiagnosticRange, build_asr_ocr_diagnostic};
    use crate::sherpa::SherpaWindowResult;
    use core_types::{RawSubtitleCue, SpeechMode};

    fn cue(id: usize, start_ms: u64, end_ms: u64, text: &str) -> RawSubtitleCue {
        RawSubtitleCue {
            id,
            start_ms,
            end_ms,
            raw_text: text.to_string(),
            asr_evidence: None,
            vtt_settings: Some("line:90%".to_string()),
            active_face_id: None,
            is_monologue: false,
            is_crowd_chorus: false,
            speech_mode: SpeechMode::DirectDialogue,
            reverb_score: 0.0,
        }
    }

    #[test]
    fn suggests_recovery_for_speech_over_only_repeated_ocr_text() {
        let ocr = vec![
            cue(1, 900, 1_200, "原创@大虎动画"),
            cue(2, 1_200, 1_500, "原创大虎动画"),
            cue(3, 1_500, 1_800, "原创@大虎动画"),
            cue(4, 2_000, 2_500, "你好"),
        ];
        let sherpa = vec![
            cue(1, 1_000, 1_450, "说话内容"),
            cue(2, 2_100, 2_400, "你好"),
        ];
        let report = build_asr_ocr_diagnostic(
            DiagnosticRange {
                start_ms: 800,
                end_ms: 2_600,
            },
            300,
            &ocr,
            &sherpa,
            &[] as &[SherpaWindowResult],
        );

        assert!(
            report
                .repeated_text_fragments
                .iter()
                .any(|fragment| fragment.text == "原创大虎动画")
        );
        assert_eq!(report.recovery_candidates.len(), 1);
        assert_eq!(report.recovery_candidates[0].text, "说话内容");
        assert_eq!(
            report.sherpa_vad_spans[0].status,
            "speech_over_watermark_or_empty_ocr"
        );
        assert_eq!(report.sherpa_vad_spans[1].status, "ocr_text_supported");
    }

    #[test]
    fn suggests_recovery_when_sherpa_span_has_no_ocr_cue() {
        let report = build_asr_ocr_diagnostic(
            DiagnosticRange {
                start_ms: 1_000,
                end_ms: 3_000,
            },
            300,
            &[],
            &[cue(1, 1_500, 2_000, "漏掉的话")],
            &[],
        );

        assert_eq!(report.recovery_candidates.len(), 1);
        assert_eq!(
            report.recovery_candidates[0].reason,
            "Sherpa VAD detected speech with no overlapping OCR dialogue cue"
        );
    }

    #[test]
    fn suggests_recovery_when_overlapping_ocr_text_is_empty() {
        let report = build_asr_ocr_diagnostic(
            DiagnosticRange {
                start_ms: 1_000,
                end_ms: 3_000,
            },
            300,
            &[cue(1, 1_200, 1_800, "")],
            &[cue(1, 1_300, 1_700, "漏掉的话")],
            &[],
        );

        assert_eq!(report.recovery_candidates.len(), 1);
        assert_eq!(report.ocr_cues[0].text_status, "empty_ocr_text");
    }
}
