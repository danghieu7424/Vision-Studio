//! Pipeline step 2 (Demux): FFmpeg split into `ori/` + 2-stem UVR-MDX separation
//! (`vocals` / `background`) and the 3-stream dubbing mix (dub + original vocals + background).

pub mod demux;
pub mod mdx;
pub mod mix;
pub mod pipeline;

pub use demux::{DemuxOutput, demux_video};
pub use mdx::{MdxParams, Stems, separate_stems};
pub use mix::{
    MIX_RENDER_VERSION, MixConfig, MixStats, Stereo, decode_to_stereo, read_wav_stereo, render_mix,
    write_wav_f32,
};
pub use pipeline::{DubMixOutput, build_dub_mix, ensure_audio_stems, resolve_mdx_model};
