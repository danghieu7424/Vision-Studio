//! Shared zero-copy data structures, index-locked subtitle cues, and directed pronoun edges.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

/// Character gender used by the deterministic pronoun linter to prevent role-swapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "UPPERCASE")]
pub enum Gender {
    Male,
    Female,
    #[default]
    Unknown,
}

/// Shared video frame bytes wrapped in `Arc<[u8]>` for zero-copy sharing across threads.
#[derive(Debug, Clone)]
pub struct SharedFrame {
    pub timestamp_ms: u64,
    pub width: u32,
    pub height: u32,
    pub jpeg_bytes: Arc<[u8]>,
}

/// Special speaking mode detected by audio-visual cues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SpeechMode {
    #[default]
    DirectDialogue,
    /// Closed mouth + artificial DSP reverb / ambient ducking.
    InnerMonologue,
    /// >= 3 active lip-sync faces or chorus acoustics.
    CrowdChorus,
    /// Off-screen speaker with normal room acoustics.
    OffScreen,
    /// Telepathic transmission (tu tiên / kiếm hiệp): eye-line match, closed mouths, high-pass audio.
    Telepathy,
    /// Narrator or system prompt with dry studio audio and no visible speaker.
    NarratorSystem,
}

/// Immutable time-anchored subtitle cue extracted from ASR/OCR (`[1..N]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawSubtitleCue {
    /// Index-locked 1-based cue ID (`1..=N`).
    pub id: usize,
    /// Start timestamp in milliseconds.
    pub start_ms: u64,
    /// End timestamp in milliseconds.
    pub end_ms: u64,
    /// Raw text from OCR or ASR.
    pub raw_text: String,
    /// Optional independent ASR transcripts overlapping an OCR cue; never replaces its text.
    #[serde(default)]
    pub asr_evidence: Option<AsrEvidence>,
    /// Optional WebVTT cue settings (e.g. `position:50% line:20% align:center`).
    #[serde(default)]
    pub vtt_settings: Option<String>,
    /// Active speaker face track ID from TalkNet/Light-ASD.
    #[serde(default)]
    pub active_face_id: Option<String>,
    /// Whether this cue is an inner monologue (`lip_sync < 0.15` + DSP reverb).
    #[serde(default)]
    pub is_monologue: bool,
    /// Whether this cue is a crowd chorus (`active_faces >= 3` or chorus text).
    #[serde(default)]
    pub is_crowd_chorus: bool,
    /// Detected speech mode combining visual and acoustic signals.
    #[serde(default)]
    pub speech_mode: SpeechMode,
    /// Measured DSP reverb score (`0.0..=1.0`).
    #[serde(default)]
    pub reverb_score: f32,
}

/// Speech-recognition evidence kept separate from the cue's OCR text and timing.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrEvidence {
    #[serde(default)]
    pub whisper: Vec<String>,
    #[serde(default)]
    pub sherpa: Vec<String>,
}

/// A scene chunk (typically 1–3 minutes) grouping contiguous cues and keyframes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneChunk {
    pub scene_index: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub is_flashback: bool,
    pub cues: Vec<RawSubtitleCue>,
    #[serde(skip)]
    pub keyframes: Vec<SharedFrame>,
}

/// Character node stored in the Directed Relationship Graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharacterNode {
    pub id: String,
    pub name: String,
    pub gender: Gender,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub alias_of: Option<String>,
}

/// One-way directed pronoun rule (`from_id` speaking to `to_id`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DirectedPronounEdge {
    pub from_id: String,
    pub to_id: String,
    pub self_pronouns: Vec<String>,
    pub target_pronouns: Vec<String>,
    pub forbidden_words: Vec<String>,
}

/// Two-phase structured VLM output: `speaker_id` and `listener_id` are filled before `vi_text`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranslatedCue {
    /// Must match `RawSubtitleCue.id` 1-to-1.
    pub id: usize,
    pub speaker_id: String,
    pub listener_id: String,
    pub corrected_origin: String,
    pub vi_text: String,
}

/// Final quality-checked cue ready for `.vi.vtt` / `.srt` export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FinalSubtitleCue {
    pub id: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub speaker_id: String,
    pub listener_id: String,
    pub origin_text: String,
    pub vi_text: String,
    pub vtt_settings: Option<String>,
    pub cps: f32,
    /// Model-reported speech mode used by downstream ASS styling.
    #[serde(default)]
    pub speech_mode: Option<String>,
}

/// A speaker declaration from the line-oriented multimodal model output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpkRecord {
    pub speaker_id: String,
    pub visual_desc: String,
    pub vocal_desc: String,
}

/// An utterance record from `UTT|t0|t1|speaker|mode|confidence|text`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UttRecord {
    pub start_ms: u64,
    pub end_ms: u64,
    pub speaker_id: String,
    pub speech_mode: String,
    pub confidence: String,
    pub text: String,
}

/// On-screen text from `TXT|t0|t1|kind|text`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TxtRecord {
    pub start_ms: u64,
    pub end_ms: u64,
    pub kind: String,
    pub text: String,
}

/// Parsed model output for one multimodal chunk.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpkUttTxtChunk {
    pub speakers: Vec<SpkRecord>,
    pub utterances: Vec<UttRecord>,
    pub screen_texts: Vec<TxtRecord>,
}

/// One model prediction and its position on the original episode timeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StitchChunkPrediction {
    pub start_ms: u64,
    pub prediction: String,
}

fn parse_timestamp_ms(value: &str) -> Result<u64, String> {
    let value = value.trim();
    let parts: Vec<&str> = value.split(':').collect();
    let seconds = if parts.len() == 3 {
        let hours = parts[0]
            .parse::<u64>()
            .map_err(|_| format!("invalid timestamp: {value}"))?;
        let minutes = parts[1]
            .parse::<u64>()
            .map_err(|_| format!("invalid timestamp: {value}"))?;
        let seconds = parts[2]
            .parse::<f64>()
            .map_err(|_| format!("invalid timestamp: {value}"))?;
        hours as f64 * 3600.0 + minutes as f64 * 60.0 + seconds
    } else if parts.len() == 2 {
        let minutes = parts[0]
            .parse::<u64>()
            .map_err(|_| format!("invalid timestamp: {value}"))?;
        let seconds = parts[1]
            .parse::<f64>()
            .map_err(|_| format!("invalid timestamp: {value}"))?;
        minutes as f64 * 60.0 + seconds
    } else {
        value
            .parse::<f64>()
            .map_err(|_| format!("invalid timestamp: {value}"))?
    };
    if !seconds.is_finite() || seconds < 0.0 {
        return Err(format!("invalid timestamp: {value}"));
    }
    Ok((seconds * 1000.0).round() as u64)
}

/// Parse line-oriented `SPK|...`, `UTT|...`, and `TXT|...` output.
/// The final text field is protected with `splitn`, so embedded pipes are preserved.
pub fn parse_spk_utt_txt(raw: &str) -> Result<SpkUttTxtChunk, String> {
    let mut output = SpkUttTxtChunk::default();
    for (line_number, line) in raw.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("SPK|") {
            let fields: Vec<&str> = rest.splitn(3, '|').collect();
            if fields.len() != 3 || fields.iter().any(|field| field.is_empty()) {
                return Err(format!("line {}: invalid SPK row", line_number + 1));
            }
            output.speakers.push(SpkRecord {
                speaker_id: fields[0].into(),
                visual_desc: fields[1].into(),
                vocal_desc: fields[2].into(),
            });
        } else if let Some(rest) = line.strip_prefix("UTT|") {
            let fields: Vec<&str> = rest.splitn(6, '|').collect();
            if fields.len() != 6 {
                return Err(format!("line {}: invalid UTT row", line_number + 1));
            }
            let start_ms = parse_timestamp_ms(fields[0])?;
            let end_ms = parse_timestamp_ms(fields[1])?;
            if end_ms <= start_ms {
                tracing::warn!(
                    "Skipping UTT cue with non-positive duration at line {}: {}..{} ms",
                    line_number + 1,
                    start_ms,
                    end_ms
                );
                continue;
            }
            output.utterances.push(UttRecord {
                start_ms,
                end_ms,
                speaker_id: fields[2].into(),
                speech_mode: fields[3].into(),
                confidence: fields[4].into(),
                text: fields[5].into(),
            });
        } else if let Some(rest) = line.strip_prefix("TXT|") {
            let fields: Vec<&str> = rest.splitn(4, '|').collect();
            if fields.len() != 4 {
                return Err(format!("line {}: invalid TXT row", line_number + 1));
            }
            let start_ms = parse_timestamp_ms(fields[0])?;
            let end_ms = parse_timestamp_ms(fields[1])?;
            if end_ms <= start_ms {
                tracing::warn!(
                    "Skipping TXT cue with non-positive duration at line {}: {}..{} ms",
                    line_number + 1,
                    start_ms,
                    end_ms
                );
                continue;
            }
            output.screen_texts.push(TxtRecord {
                start_ms,
                end_ms,
                kind: fields[2].into(),
                text: fields[3].into(),
            });
        } else {
            return Err(format!("line {}: unknown record prefix", line_number + 1));
        }
    }
    Ok(output)
}

impl SpkUttTxtChunk {
    /// Convert model records to subtitle cues. TXT rows are preferred; UTT rows fill gaps.
    pub fn to_final_subtitle_cues(&self) -> Vec<FinalSubtitleCue> {
        let mut rows: Vec<(u64, u64, String, String, Option<String>, Option<String>)> = self
            .screen_texts
            .iter()
            .filter(|row| row.kind != "ignore")
            .map(|row| {
                let utterance = self
                    .utterances
                    .iter()
                    .find(|utt| utt.start_ms < row.end_ms && row.start_ms < utt.end_ms);
                (
                    row.start_ms,
                    row.end_ms,
                    utterance
                        .map(|utt| utt.speaker_id.clone())
                        .unwrap_or_else(|| "UNKNOWN".into()),
                    row.text.clone(),
                    utterance.map(|utt| utt.speech_mode.clone()),
                    match row.kind.as_str() {
                        "cap" => Some("line:20%".into()),
                        "sub" => Some("line:90%".into()),
                        _ => None,
                    },
                )
            })
            .collect();
        let utterance_rows = self
            .utterances
            .iter()
            .filter(|utt| {
                !self.screen_texts.iter().any(|row| {
                    row.kind != "ignore" && utt.start_ms < row.end_ms && row.start_ms < utt.end_ms
                })
            })
            .map(|utt| {
                (
                    utt.start_ms,
                    utt.end_ms,
                    utt.speaker_id.clone(),
                    utt.text.clone(),
                    Some(utt.speech_mode.clone()),
                    Some("line:90%".into()),
                )
            });
        rows.extend(utterance_rows);
        rows.sort_by_key(|row| row.0);
        rows.into_iter()
            .enumerate()
            .map(
                |(index, (start_ms, end_ms, speaker_id, text, speech_mode, vtt_settings))| {
                    FinalSubtitleCue {
                        id: index + 1,
                        start_ms,
                        end_ms,
                        speaker_id,
                        listener_id: "LISTENER".into(),
                        origin_text: text.clone(),
                        vi_text: text,
                        vtt_settings,
                        cps: 0.0,
                        speech_mode,
                    }
                },
            )
            .collect()
    }
}

/// Stitch chunk-local model outputs onto one episode timeline.
///
/// Speaker IDs are resolved through `speaker_map`. Identical cues repeated in
/// an overlap window are coalesced while preserving the widest time span.
pub fn stitch_spk_utt_txt_chunks(
    chunks: &[StitchChunkPrediction],
    speaker_map: &HashMap<String, String>,
    overlap_ms: u64,
) -> Result<Vec<FinalSubtitleCue>, String> {
    let mut cues = Vec::new();
    for chunk in chunks {
        let parsed = parse_spk_utt_txt(&chunk.prediction)?;
        for mut cue in parsed.to_final_subtitle_cues() {
            cue.start_ms = cue.start_ms.saturating_add(chunk.start_ms);
            cue.end_ms = cue.end_ms.saturating_add(chunk.start_ms);
            if let Some(name) = speaker_map.get(&cue.speaker_id) {
                cue.speaker_id = name.clone();
            }
            cues.push(cue);
        }
    }
    cues.sort_by_key(|cue| (cue.start_ms, cue.end_ms));

    let mut stitched: Vec<FinalSubtitleCue> = Vec::with_capacity(cues.len());
    for cue in cues {
        let duplicate_index = stitched
            .iter()
            .enumerate()
            .rev()
            .take_while(|(_, previous)| previous.end_ms.saturating_add(overlap_ms) >= cue.start_ms)
            .find(|(_, previous)| {
                previous.speaker_id == cue.speaker_id
                    && previous.vi_text == cue.vi_text
                    && cue.start_ms <= previous.end_ms.saturating_add(overlap_ms)
                    && previous.start_ms.abs_diff(cue.start_ms) <= overlap_ms
            })
            .map(|(index, _)| index);
        if let Some(index) = duplicate_index {
            let previous = &mut stitched[index];
            previous.start_ms = previous.start_ms.min(cue.start_ms);
            previous.end_ms = previous.end_ms.max(cue.end_ms);
            continue;
        }
        stitched.push(cue);
    }
    for (index, cue) in stitched.iter_mut().enumerate() {
        cue.id = index + 1;
    }
    Ok(stitched)
}

#[cfg(test)]
mod spk_utt_txt_tests {
    use super::{StitchChunkPrediction, parse_spk_utt_txt, stitch_spk_utt_txt_chunks};
    use std::collections::HashMap;

    #[test]
    fn parses_schema_and_embedded_pipes() {
        let parsed = parse_spk_utt_txt("SPK|S1|blue|warm\nUTT|00:00:01.000|00:00:02.500|S1|oral|0.9|hello | world\nTXT|00:00:01.000|00:00:02.500|sub|hello | world").unwrap();
        assert_eq!(parsed.speakers[0].speaker_id, "S1");
        assert_eq!(parsed.utterances[0].text, "hello | world");
        assert_eq!(parsed.screen_texts[0].text, "hello | world");
        assert_eq!(parsed.utterances[0].start_ms, 1000);
        assert_eq!(parsed.utterances[0].end_ms, 2500);
    }

    #[test]
    fn stitches_overlap_and_resolves_speaker_names() {
        let chunks = vec![
            StitchChunkPrediction {
                start_ms: 0,
                prediction: "SPK|S01|x|y\nUTT|00:00:01.000|00:00:02.000|S01|oral|1|hello\nTXT|00:00:01.000|00:00:02.000|sub|hello".into(),
            },
            StitchChunkPrediction {
                start_ms: 1_000,
                prediction: "SPK|S01|x|y\nUTT|00:00:00.000|00:00:01.000|S01|oral|1|hello\nTXT|00:00:00.000|00:00:01.000|sub|hello\nUTT|00:00:01.000|00:00:02.000|S01|oral|1|next\nTXT|00:00:01.000|00:00:02.000|sub|next".into(),
            },
        ];
        let mut speakers = HashMap::new();
        speakers.insert("S01".into(), "秦越".into());
        let cues = stitch_spk_utt_txt_chunks(&chunks, &speakers, 1_000).unwrap();
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].speaker_id, "秦越");
        assert_eq!((cues[0].start_ms, cues[0].end_ms), (1_000, 2_000));
        assert_eq!(cues[1].vi_text, "next");
    }

    #[test]
    fn stitches_duplicate_dialogue_past_interleaved_caption() {
        let chunks = vec![
            StitchChunkPrediction {
                start_ms: 0,
                prediction: "SPK|S01|x|y\nUTT|00:00:01.000|00:00:02.000|S01|oral|1|hello\nTXT|00:00:01.000|00:00:02.000|sub|hello".into(),
            },
            StitchChunkPrediction {
                start_ms: 1_000,
                prediction: "SPK|S01|x|y\nTXT|00:00:00.400|00:00:00.600|cap|东西\nUTT|00:00:00.700|00:00:01.700|S01|oral|1|hello\nTXT|00:00:00.700|00:00:01.700|sub|hello".into(),
            },
        ];
        let cues = stitch_spk_utt_txt_chunks(&chunks, &HashMap::new(), 1_000).unwrap();
        assert_eq!(cues.len(), 2);
        assert_eq!(cues[0].vi_text, "hello");
        assert_eq!((cues[0].start_ms, cues[0].end_ms), (1_000, 2_700));
        assert_eq!(cues[1].vi_text, "东西");
    }

    #[test]
    fn converts_txt_without_duplicate_utt_cues() {
        let parsed = parse_spk_utt_txt("SPK|S1|unknown|unknown\nUTT|00:00:01.000|00:00:02.000|S1|monologue|unknown|thought\nTXT|00:00:01.000|00:00:02.000|sub|thought").unwrap();
        let cues = parsed.to_final_subtitle_cues();
        assert_eq!(cues.len(), 1);
        assert_eq!(cues[0].speech_mode.as_deref(), Some("monologue"));
    }

    #[test]
    fn parses_v01_prediction_fixture_shape() {
        let fixture = "SPK|S01|unknown|unknown\nUTT|00:00:01.000|00:00:03.700|S01|unknown|unknown|并且无微不至的照顾了我四年\nTXT|00:00:01.000|00:00:03.700|sub|并且无微不至的照顾了我四年";
        let parsed = parse_spk_utt_txt(fixture).unwrap();
        assert_eq!(parsed.speakers.len(), 1);
        assert_eq!(parsed.utterances[0].end_ms, 3700);
        assert_eq!(parsed.to_final_subtitle_cues().len(), 1);
    }

    #[test]
    fn skips_non_positive_duration_cues_and_keeps_parsing() {
        let parsed = parse_spk_utt_txt(
            "UTT|00:00:15.100|00:00:15.100|S1|oral|low|empty\n\
             TXT|00:00:02.000|00:00:01.000|sub|reversed\n\
             UTT|00:00:16.000|00:00:17.000|S1|oral|high|valid\n\
             TXT|00:00:16.000|00:00:17.000|sub|valid",
        )
        .unwrap();
        assert_eq!(parsed.utterances.len(), 1);
        assert_eq!(parsed.utterances[0].text, "valid");
        assert_eq!(parsed.screen_texts.len(), 1);
        assert_eq!(parsed.screen_texts[0].text, "valid");
    }
}
