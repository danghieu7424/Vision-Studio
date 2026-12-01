//! Native Vietnamese TTS & Dubbing crate (`VieNeu-TTS v3-Turbo`, voice `Trúc Ly`).
//! Synthesizes in RAM with up to 1.5x time-stretching while preserving the source timeline.

pub mod core;
pub mod dubbing;
pub mod engine;

pub fn log_event(events: &Option<core::events::EventCallback>, msg: impl AsRef<str>) {
    core::events::emit(
        events,
        core::events::TtsEvent::Log(msg.as_ref().to_string()),
    );
}

pub use dubbing::{
    DubbingOutput, MAX_TTS_SPEED, TTS_ALIGNMENT_POLICY_VERSION, VideoFreezeSegment,
    synthesize_aligned_dub, synthesize_aligned_dub_with_progress,
};
