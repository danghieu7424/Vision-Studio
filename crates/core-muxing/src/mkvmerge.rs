//! MKVToolNix (`mkvmerge.exe`) production muxer producing a single `.mkv` output.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

pub const DEFAULT_MKVMERGE_WIN: &str = r"C:\Program Files\MKVToolNix\mkvmerge.exe";

pub fn resolve_mkvmerge(custom_path: Option<&Path>) -> PathBuf {
    if let Some(p) = custom_path
        && p.exists()
    {
        return p.to_path_buf();
    }
    let win_default = Path::new(DEFAULT_MKVMERGE_WIN);
    if win_default.exists() {
        return win_default.to_path_buf();
    }
    PathBuf::from("mkvmerge")
}

/// Mux video (+ original zho audio unless `keep_original_audio` is false), Vietnamese dubbed
/// AAC (`Thuyết minh`, the only default audio track), Vietnamese VTT (`Phụ đề Tiếng Việt`,
/// default), and Chinese VTT (`Phụ đề Tiếng Trung`) into a single `.mkv` file via `mkvmerge.exe`.
pub fn mux_to_mkv(
    mkvmerge_bin: &Path,
    output_mkv: &Path,
    video_input: &Path,
    dubbed_aac: Option<&Path>,
    vi_vtt: &Path,
    zh_vtt: Option<&Path>,
    keep_original_audio: bool,
) -> Result<()> {
    if let Some(parent) = output_mkv.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let mut cmd = Command::new(mkvmerge_bin);
    cmd.arg("-o").arg(output_mkv);
    if keep_original_audio {
        // Original voice stays available but is never the default track.
        cmd.args([
            "--language",
            "1:zho",
            "--track-name",
            "1:Âm thanh gốc",
            "--default-track-flag",
            "1:no",
        ]);
    } else {
        tracing::info!("[MUX] Bỏ track âm thanh gốc khỏi .mkv (original_vocal_volume = 0)");
        cmd.arg("--no-audio");
    }
    cmd.arg(video_input);

    if let Some(aac) = dubbed_aac
        && aac.exists()
    {
        cmd.args([
            "--language",
            "0:vie",
            "--track-name",
            "0:Thuyết minh",
            "--default-track-flag",
            "0:yes",
        ])
        .arg(aac);
    }

    cmd.args([
        "--language",
        "0:vie",
        "--track-name",
        "0:Phụ đề Tiếng Việt",
        "--default-track-flag",
        "0:yes",
    ])
    .arg(vi_vtt);

    if let Some(zh) = zh_vtt
        && zh.exists()
    {
        cmd.args([
            "--language",
            "0:zho",
            "--track-name",
            "0:Phụ đề Tiếng Trung",
        ])
        .arg(zh);
    }

    tracing::info!("[MUX] Running mkvmerge -> {}", output_mkv.display());
    let output = cmd
        .output()
        .with_context(|| format!("Failed to spawn mkvmerge at {}", mkvmerge_bin.display()))?;

    // mkvmerge exits 0 on success, 1 on warnings (still succeeds), 2 on error
    if output.status.code() == Some(2)
        || !output.status.success() && output.status.code() != Some(1)
    {
        anyhow::bail!(
            "mkvmerge failed (code {:?}): {}\n{}",
            output.status.code(),
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    Ok(())
}
