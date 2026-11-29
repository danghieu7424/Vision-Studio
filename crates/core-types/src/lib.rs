//! Shared zero-copy data structures, index-locked subtitle cues, and directed pronoun edges.

use serde::{Deserialize, Serialize};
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
}
