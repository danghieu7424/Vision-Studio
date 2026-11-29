//! Native Vietnamese TTS & Dubbing crate (`VieNeu-TTS v3-Turbo`, voice `Trúc Ly`).
//! Synthesizes in RAM with WSOLA time-stretching (max 1.3x) and video-freeze alignment.

pub mod core;
pub mod dubbing;
pub mod engine;

pub fn log_event(events: &Option<core::events::EventCallback>, msg: impl AsRef<str>) {
    core::events::emit(
        events,
        core::events::TtsEvent::Log(msg.as_ref().to_string()),
    );
}

pub use dubbing::{DubbingOutput, VideoFreezeSegment, synthesize_aligned_dub};
