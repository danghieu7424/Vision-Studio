//! Deterministic Vietnamese pronoun linter, CPS checker, line wrapper, and `.vi.vtt`/`.srt` exporters.

use anyhow::{Context, Result};
use core_ontology::DirectedRelationshipGraph;
use core_types::{
    FinalSubtitleCue, RawSubtitleCue, StitchChunkPrediction, TranslatedCue, parse_spk_utt_txt,
    stitch_spk_utt_txt_chunks,
};
use std::collections::HashMap;
use std::fmt::Write as _;

/// Error returned when a translated cue violates directed pronoun rules or index-lock invariants.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum QaLintError {
    #[error("Cue ID mismatch: expected {expected}, got {actual}")]
    IdMismatch { expected: usize, actual: usize },
    #[error(
        "LỖI ĐẢO VAI XƯNG HÔ: '{speaker_name}' ({speaker_id} -> {listener_id}) không được dùng từ '{forbidden}'. Gợi ý gọi đối phương: {suggestions:?}"
    )]
    ForbiddenPronoun {
        speaker_id: String,
        speaker_name: String,
        listener_id: String,
        forbidden: String,
        suggestions: Vec<String>,
    },
    #[error(
        "LỖI ĐẢO VAI XƯNG HÔ: {speaker_id} -> {listener_id} dùng cặp tự xưng/gọi đối phương theo hướng ngược ('{self_pronoun}' rồi '{target_pronoun}')"
    )]
    ReversedPronounPair {
        speaker_id: String,
        listener_id: String,
        self_pronoun: String,
        target_pronoun: String,
    },
    #[error("Translated text for cue {0} is empty")]
    EmptyTranslation(usize),
    #[error(
        "LỖI CHƯA DỊCH (Cue {0}): vi_text vẫn còn chữ Hán! Bắt buộc phải dịch hoàn toàn sang tiếng Việt, KHÔNG được để nguyên tiếng Trung."
    )]
    UntranslatedChinese(usize),
}

/// Deterministic linter validating VLM translations against `DirectedRelationshipGraph`.
pub struct PronounLinter;

impl PronounLinter {
    /// Validate a single translated cue against its raw anchor and the directed relationship graph.
    pub fn validate_cue(
        graph: &DirectedRelationshipGraph,
        raw: &RawSubtitleCue,
        translated: &TranslatedCue,
    ) -> Result<(), QaLintError> {
        if raw.id != translated.id {
            return Err(QaLintError::IdMismatch {
                expected: raw.id,
                actual: translated.id,
            });
        }
        if translated.vi_text.trim().is_empty() {
            return Err(QaLintError::EmptyTranslation(translated.id));
        }
        if translated
            .vi_text
            .chars()
            .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
        {
            return Err(QaLintError::UntranslatedChinese(translated.id));
        }

        if let Some(edge) = graph.get_directed_rule(&translated.speaker_id, &translated.listener_id)
        {
            let speaker_name = graph
                .get_character(&translated.speaker_id)
                .map(|c| c.name.clone())
                .unwrap_or_else(|| translated.speaker_id.clone());

            let lower_text = translated.vi_text.to_lowercase();
            let tokens: Vec<&str> = lower_text
                .split_whitespace()
                .map(|w| w.trim_matches(|c: char| !c.is_alphabetic()))
                .filter(|w| !w.is_empty())
                .collect();

            for forbidden in &edge.forbidden_words {
                let forbidden_lower = forbidden.to_lowercase();
                if contains_phrase(&tokens, &forbidden_lower) {
                    return Err(QaLintError::ForbiddenPronoun {
                        speaker_id: translated.speaker_id.clone(),
                        speaker_name,
                        listener_id: translated.listener_id.clone(),
                        forbidden: forbidden.clone(),
                        suggestions: edge.target_pronouns.clone(),
                    });
                }
            }

            if !has_ordered_pronoun_pair(&tokens, &edge.self_pronouns, &edge.target_pronouns)
                && let Some(reverse_edge) =
                    graph.get_directed_rule(&translated.listener_id, &translated.speaker_id)
                && let Some((self_pronoun, target_pronoun)) = find_ordered_pronoun_pair(
                    &tokens,
                    &reverse_edge.self_pronouns,
                    &reverse_edge.target_pronouns,
                )
            {
                return Err(QaLintError::ReversedPronounPair {
                    speaker_id: translated.speaker_id.clone(),
                    listener_id: translated.listener_id.clone(),
                    self_pronoun,
                    target_pronoun,
                });
            }
        }

        Ok(())
    }

    /// Post-process inner monologue cues to wrap in `<i>...</i>` if not already italicized.
    pub fn format_monologue_italics(text: &str, is_monologue: bool) -> String {
        let trimmed = text.trim();
        if !is_monologue || (trimmed.starts_with("<i>") && trimmed.ends_with("</i>")) {
            return trimmed.to_string();
        }
        format!("<i>{}</i>", trimmed)
    }
}

fn contains_phrase(tokens: &[&str], phrase: &str) -> bool {
    let phrase_tokens: Vec<&str> = phrase.split_whitespace().collect();
    if phrase_tokens.is_empty() || tokens.len() < phrase_tokens.len() {
        return false;
    }
    tokens
        .windows(phrase_tokens.len())
        .any(|win| win == phrase_tokens.as_slice())
}

fn has_ordered_pronoun_pair(
    tokens: &[&str],
    self_pronouns: &[String],
    target_pronouns: &[String],
) -> bool {
    find_ordered_pronoun_pair(tokens, self_pronouns, target_pronouns).is_some()
}

fn find_ordered_pronoun_pair(
    tokens: &[&str],
    self_pronouns: &[String],
    target_pronouns: &[String],
) -> Option<(String, String)> {
    self_pronouns.iter().find_map(|self_pronoun| {
        target_pronouns
            .iter()
            .find(|target_pronoun| contains_ordered_phrases(tokens, self_pronoun, target_pronoun))
            .map(|target_pronoun| (self_pronoun.clone(), target_pronoun.clone()))
    })
}

fn contains_ordered_phrases(tokens: &[&str], first: &str, second: &str) -> bool {
    let first_tokens: Vec<&str> = first.split_whitespace().collect();
    let second_tokens: Vec<&str> = second.split_whitespace().collect();
    if first_tokens.is_empty() || second_tokens.is_empty() {
        return false;
    }

    tokens
        .windows(first_tokens.len())
        .enumerate()
        .any(|(start, window)| {
            window == first_tokens.as_slice()
                && tokens[start + first_tokens.len()..]
                    .windows(second_tokens.len())
                    .any(|following| following == second_tokens.as_slice())
        })
}

/// Calculate reading speed in Characters Per Second (CPS).
pub fn calculate_cps(text: &str, start_ms: u64, end_ms: u64) -> f32 {
    let duration_s = (end_ms.saturating_sub(start_ms) as f32) / 1000.0;
    if duration_s <= 0.05 {
        return 0.0;
    }
    let char_count = text.chars().filter(|c| !c.is_whitespace()).count() as f32;
    char_count / duration_s
}

/// Wrap long subtitle lines into at most 2 balanced lines at word boundaries.
pub fn wrap_two_lines(text: &str, max_chars_per_line: usize) -> String {
    let cleaned = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if cleaned.chars().count() <= max_chars_per_line || max_chars_per_line < 8 {
        return cleaned;
    }

    let words: Vec<&str> = cleaned.split(' ').collect();
    if words.len() <= 1 {
        return cleaned;
    }

    let total_len = cleaned.chars().count();
    let target_mid = total_len / 2;
    let mut best_split = 1;
    let mut best_diff = usize::MAX;
    let mut acc = 0;

    for (idx, word) in words.iter().enumerate().take(words.len() - 1) {
        acc += word.chars().count() + usize::from(idx > 0);
        let diff = acc.abs_diff(target_mid);
        if diff < best_diff {
            best_diff = diff;
            best_split = idx + 1;
        }
    }

    let first = words[..best_split].join(" ");
    let second = words[best_split..].join(" ");
    format!("{}\n{}", first, second)
}

/// Format milliseconds as WebVTT timestamp (`HH:MM:SS.mmm`).
pub fn format_vtt_timestamp(ms: u64) -> String {
    let hours = ms / 3_600_000;
    let minutes = (ms % 3_600_000) / 60_000;
    let seconds = (ms % 60_000) / 1_000;
    let millis = ms % 1_000;
    format!("{:02}:{:02}:{:02}.{:03}", hours, minutes, seconds, millis)
}

/// Format milliseconds as SubRip timestamp (`HH:MM:SS,mmm`).
pub fn format_srt_timestamp(ms: u64) -> String {
    let hours = ms / 3_600_000;
    let minutes = (ms % 3_600_000) / 60_000;
    let seconds = (ms % 60_000) / 1_000;
    let millis = ms % 1_000;
    format!("{:02}:{:02}:{:02},{:03}", hours, minutes, seconds, millis)
}

/// Parse a WebVTT or SRT timestamp (`HH:MM:SS.mmm` or `MM:SS.mmm` or `,`) into milliseconds.
pub fn parse_timestamp_ms(ts: &str) -> Result<u64> {
    let normalized = ts.trim().replace(',', ".");
    let (hms, ms_part) = normalized
        .rsplit_once('.')
        .context("Timestamp missing millisecond separator")?;
    let millis: u64 = ms_part
        .chars()
        .take(3)
        .collect::<String>()
        .parse()
        .context("Invalid millisecond digits")?;

    let parts: Vec<&str> = hms.split(':').collect();
    let (hours, minutes, seconds) = match parts.as_slice() {
        [m, s] => (0u64, m.parse::<u64>()?, s.parse::<u64>()?),
        [h, m, s] => (h.parse::<u64>()?, m.parse::<u64>()?, s.parse::<u64>()?),
        _ => anyhow::bail!("Unsupported timestamp format: {}", ts),
    };

    Ok((hours * 3_600 + minutes * 60 + seconds) * 1_000 + millis)
}

/// Parse a WebVTT file into index-locked `RawSubtitleCue` items (`[1..N]`).
pub fn parse_vtt_cues(vtt_content: &str) -> Result<Vec<RawSubtitleCue>> {
    let mut cues = Vec::new();
    let mut lines = vtt_content.lines().peekable();
    let mut next_id = 1usize;

    while let Some(line) = lines.next() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed == "WEBVTT" || !trimmed.contains("-->") {
            continue;
        }

        let (start_str, rest) = trimmed
            .split_once("-->")
            .context("Malformed WebVTT cue timing line")?;
        let start_ms = parse_timestamp_ms(start_str)?;
        let mut rest_tokens = rest.split_whitespace();
        let end_str = rest_tokens.next().context("Missing end timestamp")?;
        let end_ms = parse_timestamp_ms(end_str)?;
        let settings_str: String = rest_tokens.collect::<Vec<_>>().join(" ");
        let vtt_settings = if settings_str.is_empty() {
            None
        } else {
            Some(settings_str)
        };

        let mut text_lines = Vec::new();
        while let Some(next_line) = lines.peek() {
            if next_line.trim().is_empty() {
                lines.next();
                break;
            }
            text_lines.push(lines.next().unwrap().trim());
        }

        let raw_text = text_lines.join(" ");
        if !raw_text.is_empty() {
            cues.push(RawSubtitleCue {
                id: next_id,
                start_ms,
                end_ms,
                raw_text,
                asr_evidence: None,
                vtt_settings,
                active_face_id: None,
                is_monologue: false,
                is_crowd_chorus: false,
                speech_mode: Default::default(),
                reverb_score: 0.0,
            });
            next_id += 1;
        }
    }

    Ok(cues)
}

/// Export final cues to WebVTT (`.vi.vtt`).
pub fn export_vi_vtt(cues: &[FinalSubtitleCue], max_line_chars: usize) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for cue in cues {
        let start = format_vtt_timestamp(cue.start_ms);
        let end = format_vtt_timestamp(cue.end_ms);
        let wrapped =
            if cue.vtt_settings.as_deref() == Some("line:20%") && cue.vi_text.contains('\n') {
                cue.vi_text
                    .lines()
                    .map(|l| l.trim())
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                wrap_two_lines(&cue.vi_text, max_line_chars)
            };
        match &cue.vtt_settings {
            Some(settings) if !settings.is_empty() => {
                let _ = writeln!(out, "{} --> {} {}", start, end, settings);
            }
            _ => {
                let _ = writeln!(out, "{} --> {}", start, end);
            }
        }
        let text = if cue.vtt_settings.as_deref() == Some("line:20%") {
            wrapped
        } else if !is_unknown_speaker(&cue.speaker_id) && !wrapped.starts_with("<v ") {
            format!("<v {}>{}", cue.speaker_id, wrapped)
        } else {
            wrapped
        };
        let _ = writeln!(out, "{}\n", text);
    }
    out
}

fn is_unknown_speaker(speaker_id: &str) -> bool {
    let normalized = speaker_id.trim().to_ascii_lowercase();
    normalized.is_empty()
        || matches!(normalized.as_str(), "unknown" | "s_unknown")
}

/// Convert one model `SPK|UTT|TXT` chunk directly to WebVTT.
///
/// Speaker IDs are used as WebVTT voice labels only when they are not unknown.
/// A generic `S01` identifier is retained as a label because it is a stable
/// speaker identity; callers with a character-name map should resolve it
/// before constructing the final cue.
pub fn export_spk_utt_txt_vtt(raw: &str, max_line_chars: usize) -> Result<String> {
    let chunk = parse_spk_utt_txt(raw).map_err(anyhow::Error::msg)?;
    Ok(export_vi_vtt(
        &chunk.to_final_subtitle_cues(),
        max_line_chars,
    ))
}

/// Stitch chunk-local model outputs and export one episode WebVTT.
pub fn stitch_episode_vtt(
    chunks: &[StitchChunkPrediction],
    speaker_map: &HashMap<String, String>,
    overlap_ms: u64,
    max_line_chars: usize,
) -> Result<String> {
    let cues = stitch_spk_utt_txt_chunks(chunks, speaker_map, overlap_ms)
        .map_err(anyhow::Error::msg)?;
    Ok(export_vi_vtt(&cues, max_line_chars))
}

/// Export final cues to SubRip (`.srt`).
pub fn export_srt(cues: &[FinalSubtitleCue], max_line_chars: usize) -> String {
    let mut out = String::new();
    for (idx, cue) in cues.iter().enumerate() {
        let start = format_srt_timestamp(cue.start_ms);
        let end = format_srt_timestamp(cue.end_ms);
        let wrapped =
            if cue.vtt_settings.as_deref() == Some("line:20%") && cue.vi_text.contains('\n') {
                cue.vi_text
                    .lines()
                    .map(|l| l.trim())
                    .filter(|l| !l.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n")
            } else {
                wrap_two_lines(&cue.vi_text, max_line_chars)
            };
        let _ = writeln!(out, "{}\n{} --> {}\n{}\n", idx + 1, start, end, wrapped);
    }
    out
}

/// Export Advanced SubStation Alpha with deterministic styles for speech modes and captions.
pub fn export_ass(cues: &[FinalSubtitleCue], max_line_chars: usize) -> String {
    let mut out = String::from(
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\n\n[ V4+ Styles ]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\nStyle: Oral,Arial,48,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,0,2,60,60,42,1\nStyle: Monologue,Arial,48,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,1,0,0,100,100,0,0,1,2,0,2,60,60,42,1\nStyle: Telepathy,Arial,48,&H00FFFFB0,&H00FFFFB0,&H00000000,&H80000000,0,1,0,0,100,100,0,0,1,2,0,2,60,60,42,1\nStyle: Caption,Arial,42,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,0,8,60,60,36,1\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n",
    );
    for cue in cues {
        let style = if cue.vtt_settings.as_deref() == Some("line:20%") {
            "Caption"
        } else {
            match cue
                .speech_mode
                .as_deref()
                .map(str::to_ascii_lowercase)
                .as_deref()
            {
                Some("monologue") => "Monologue",
                Some("telepathy") => "Telepathy",
                _ => "Oral",
            }
        };
        let text = wrap_two_lines(&cue.vi_text, max_line_chars)
            .replace('\n', "\\N")
            .replace('{', "\\{")
            .replace('}', "\\}");
        let _ = writeln!(
            out,
            "Dialogue: 0,{},{},{},{},0,0,0,,{}",
            ass_timestamp(cue.start_ms),
            ass_timestamp(cue.end_ms),
            style,
            cue.speaker_id,
            text
        );
    }
    out
}

fn ass_timestamp(ms: u64) -> String {
    format!(
        "{}:{:02}:{:02}.{:02}",
        ms / 3_600_000,
        (ms / 60_000) % 60,
        (ms / 1_000) % 60,
        (ms % 1_000) / 10
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_types::{CharacterNode, DirectedPronounEdge, Gender};
    use proptest::prelude::*;

    #[test]
    fn test_prevent_wife_calling_husband_nang() {
        let mut graph = DirectedRelationshipGraph::new();
        graph.upsert_character(CharacterNode {
            id: "HUSBAND".into(),
            name: "Phó Thanh Thần".into(),
            gender: Gender::Male,
            role: "Phu quân".into(),
            alias_of: None,
        });
        graph.upsert_character(CharacterNode {
            id: "WIFE".into(),
            name: "Hàn Vân Nương".into(),
            gender: Gender::Female,
            role: "Nương tử".into(),
            alias_of: None,
        });
        graph.set_directed_edge(DirectedPronounEdge {
            from_id: "WIFE".into(),
            to_id: "HUSBAND".into(),
            self_pronouns: vec!["thiếp".into(), "em".into()],
            target_pronouns: vec!["chàng".into(), "quan nhân".into()],
            forbidden_words: vec!["nàng".into(), "ta".into()],
        });

        let raw = RawSubtitleCue {
            id: 1,
            start_ms: 1000,
            end_ms: 3000,
            raw_text: "你别担心".into(),
            asr_evidence: None,
            vtt_settings: None,
            active_face_id: Some("WIFE".into()),
            is_monologue: false,
            is_crowd_chorus: false,
            speech_mode: Default::default(),
            reverb_score: 0.0,
        };

        let buggy = TranslatedCue {
            id: 1,
            speaker_id: "WIFE".into(),
            listener_id: "HUSBAND".into(),
            corrected_origin: "你别担心".into(),
            vi_text: "Nàng đừng lo lắng quá, chuyện này cứ để thiếp lo.".into(),
        };
        assert!(matches!(
            PronounLinter::validate_cue(&graph, &raw, &buggy),
            Err(QaLintError::ForbiddenPronoun { .. })
        ));

        let fixed = TranslatedCue {
            id: 1,
            speaker_id: "WIFE".into(),
            listener_id: "HUSBAND".into(),
            corrected_origin: "你别担心".into(),
            vi_text: "Chàng đừng lo lắng quá, chuyện này cứ để thiếp lo.".into(),
        };
        assert!(PronounLinter::validate_cue(&graph, &raw, &fixed).is_ok());

        let untranslated = TranslatedCue {
            id: 1,
            speaker_id: "WIFE".into(),
            listener_id: "HUSBAND".into(),
            corrected_origin: "你别担心".into(),
            vi_text: "你别担心".into(),
        };
        assert!(matches!(
            PronounLinter::validate_cue(&graph, &raw, &untranslated),
            Err(QaLintError::UntranslatedChinese(1))
        ));
    }

    #[test]
    fn rejects_reversed_pronoun_pair_when_opposite_direction_rule_exists() {
        let mut graph = DirectedRelationshipGraph::new();
        graph.set_directed_edge(DirectedPronounEdge {
            from_id: "A".into(),
            to_id: "B".into(),
            self_pronouns: vec!["anh".into()],
            target_pronouns: vec!["em".into()],
            forbidden_words: vec![],
        });
        graph.set_directed_edge(DirectedPronounEdge {
            from_id: "B".into(),
            to_id: "A".into(),
            self_pronouns: vec!["em".into()],
            target_pronouns: vec!["anh".into()],
            forbidden_words: vec![],
        });
        let raw = RawSubtitleCue {
            id: 1,
            start_ms: 1000,
            end_ms: 3000,
            raw_text: "我有叫你啊".into(),
            asr_evidence: None,
            vtt_settings: None,
            active_face_id: None,
            is_monologue: false,
            is_crowd_chorus: false,
            speech_mode: Default::default(),
            reverb_score: 0.0,
        };
        let reversed = TranslatedCue {
            id: 1,
            speaker_id: "A".into(),
            listener_id: "B".into(),
            corrected_origin: "我有叫你啊".into(),
            vi_text: "Em có gọi anh mà.".into(),
        };
        let correct = TranslatedCue {
            vi_text: "Anh có gọi em mà.".into(),
            ..reversed.clone()
        };

        assert!(matches!(
            PronounLinter::validate_cue(&graph, &raw, &reversed),
            Err(QaLintError::ReversedPronounPair { .. })
        ));
        assert!(PronounLinter::validate_cue(&graph, &raw, &correct).is_ok());
    }

    #[test]
    fn exports_ass_styles_for_speech_modes_and_captions() {
        let cues = vec![
            FinalSubtitleCue {
                id: 1,
                start_ms: 1000,
                end_ms: 2500,
                speaker_id: "S1".into(),
                listener_id: "LISTENER".into(),
                origin_text: "原文".into(),
                vi_text: "Lời thoại".into(),
                vtt_settings: None,
                cps: 0.0,
                speech_mode: Some("oral".into()),
            },
            FinalSubtitleCue {
                id: 2,
                start_ms: 3000,
                end_ms: 4500,
                speaker_id: "S1".into(),
                listener_id: "LISTENER".into(),
                origin_text: "原文".into(),
                vi_text: "Suy nghĩ".into(),
                vtt_settings: None,
                cps: 0.0,
                speech_mode: Some("monologue".into()),
            },
            FinalSubtitleCue {
                id: 3,
                start_ms: 5000,
                end_ms: 6500,
                speaker_id: "UNKNOWN".into(),
                listener_id: "LISTENER".into(),
                origin_text: "招式".into(),
                vi_text: "Chiêu thức".into(),
                vtt_settings: Some("line:20%".into()),
                cps: 0.0,
                speech_mode: None,
            },
        ];
        let ass = export_ass(&cues, 38);
        assert!(ass.contains("Dialogue: 0,0:00:01.00,0:00:02.50,Oral"));
        assert!(ass.contains("Dialogue: 0,0:00:03.00,0:00:04.50,Monologue"));
        assert!(ass.contains("Dialogue: 0,0:00:05.00,0:00:06.50,Caption"));
    }

    #[test]
    fn exports_spk_utt_txt_as_vtt_with_voice_and_caption_positions() {
        let raw = "SPK|秦越|unknown|unknown\nUTT|00:00:01.000|00:00:02.500|秦越|oral|1.0|你好|世界\nTXT|00:00:03.000|00:00:04.000|cap|《夜晚》";
        let vtt = export_spk_utt_txt_vtt(raw, 38).unwrap();
        assert!(vtt.contains("00:00:01.000 --> 00:00:02.500 line:90%"));
        assert!(vtt.contains("<v 秦越>你好|世界"));
        assert!(vtt.contains("00:00:03.000 --> 00:00:04.000 line:20%"));
        assert!(vtt.contains("《夜晚》"));
        assert!(!vtt.contains("<v 秦越>《夜晚》"));
    }

    proptest! {
        #[test]
        fn prop_vtt_timestamp_roundtrip(ms in 0u64..359_999_999u64) {
            let formatted = format_vtt_timestamp(ms);
            let parsed = parse_timestamp_ms(&formatted).unwrap();
            prop_assert_eq!(parsed, ms);
        }

        #[test]
        fn prop_wrap_preserves_words(words in prop::collection::vec("[a-zA-Z]{2,10}", 1..20)) {
            let input = words.join(" ");
            let wrapped = wrap_two_lines(&input, 38);
            let rejoined = wrapped.replace('\n', " ");
            prop_assert_eq!(rejoined, input);
        }
    }
}
