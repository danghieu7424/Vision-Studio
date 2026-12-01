//! Pipeline step 2 (Demux): FFmpeg split into `ori/` + 2-stem UVR-MDX separation
//! (`vocals` / `background`) and the 3-stream dubbing mix (dub + original vocals + background).

pub mod demux;
pub mod mdx;
pub mod mix;
pub mod pipeline;

pub use demux::{DemuxOutput, demux_video};
pub use mdx::{MdxParams, Stems, separate_stems, separate_stems_with_progress};
pub use mix::{
    MIX_RENDER_VERSION, MixConfig, MixStats, Stereo, decode_to_stereo, read_wav_stereo, render_mix,
    write_wav_f32,
};
pub use pipeline::{
    DubMixOutput, build_dub_mix, build_dub_mix_with_progress, build_dub_mix_with_stage_progress,
    ensure_audio_stems, ensure_audio_stems_with_progress, resolve_mdx_model,
};
