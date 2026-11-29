//! Video freeze-frame stretching and MKVToolNix (`mkvmerge.exe`) muxing crate.

pub mod mkvmerge;
pub mod video_stretch;

pub use mkvmerge::{mux_to_mkv, resolve_mkvmerge};
pub use video_stretch::stretch_video_if_needed;
