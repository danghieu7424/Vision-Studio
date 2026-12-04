/****
 * [ATOM]: v3turbo_downloader
 * Chức năng: Quản lý cấp phát và đồng bộ tài nguyên mô hình VieNeu-TTS v3-Turbo (ONNX INT8)
 * và MOSS Audio Tokenizer Decoder (48kHz) trên máy cục bộ hoặc từ Hugging Face.
 * Ranh giới bảo vệ: Tự động kiểm tra cache Hugging Face trước khi tải mới để tiết kiệm băng thông.
 ****/
use crate::core::events::EventCallback;
use crate::log_event;
use anyhow::{Result, anyhow};
use hf_hub::api::sync::ApiBuilder;
use std::fs;
use std::path::{Path, PathBuf};

pub const V3TURBO_HF_REPO: &str = "pnnbao-ump/VieNeu-TTS-v3-Turbo";
pub const MOSS_CODEC_HF_REPO: &str = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX";

/// Danh sách các file cốt lõi trong subfolder onnx_int8 của VieNeu-TTS-v3-Turbo
pub const V3TURBO_GRAPH_FILES: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "vieneu_v3_heads.npz",
    "vieneu_prefill.onnx",
    "vieneu_decode_step.onnx",
    "vieneu_acoustic_cached.onnx",
    "vieneu_backbone_shared.data",
];

/// Danh sách các file của MOSS Audio Codec Decoder (48kHz)
pub const MOSS_CODEC_FILES: &[&str] = &[
    "moss_audio_tokenizer_decode_full.onnx",
    "moss_audio_tokenizer_decode_shared.data",
];

fn file_ready(path: &Path) -> bool {
    path.is_file() && fs::metadata(path).is_ok_and(|metadata| metadata.len() > 0)
}

fn copy_atomic(source: &Path, destination: &Path) -> Result<()> {
    if file_ready(destination) {
        return Ok(());
    }
    if destination.exists() {
        fs::remove_file(destination)?;
    }
    let file_name = destination
        .file_name()
        .ok_or_else(|| anyhow!("Đường dẫn model không hợp lệ: {}", destination.display()))?;
    let temporary = destination.with_file_name(format!(
        "{}.{}.partial",
        file_name.to_string_lossy(),
        std::process::id()
    ));
    fs::copy(source, &temporary)?;
    if !file_ready(&temporary) {
        let _ = fs::remove_file(&temporary);
        return Err(anyhow!("File model rỗng: {}", source.display()));
    }
    fs::rename(&temporary, destination)?;
    Ok(())
}

/// Whether all VieNeu-TTS v3-Turbo and MOSS model files are installed.
pub fn v3turbo_models_ready(model_dir: &Path) -> bool {
    V3TURBO_GRAPH_FILES
        .iter()
        .chain(MOSS_CODEC_FILES)
        .chain(std::iter::once(&"voices_v3_turbo.json"))
        .all(|file| file_ready(&model_dir.join("tts").join("v3turbo").join(file)))
}

/// Ensures all VieNeu-TTS v3-Turbo files, reporting completed files.
pub fn ensure_v3turbo_models_with_progress(
    model_dir: &Path,
    events: &Option<EventCallback>,
    mut progress: impl FnMut(usize, usize),
) -> Result<PathBuf> {
    let target_dir = model_dir.join("tts").join("v3turbo");
    fs::create_dir_all(&target_dir)?;

    let all_files: Vec<&str> = V3TURBO_GRAPH_FILES
        .iter()
        .chain(MOSS_CODEC_FILES)
        .copied()
        .chain(std::iter::once("voices_v3_turbo.json"))
        .collect();
    let total = all_files.len();
    let mut completed = all_files
        .iter()
        .filter(|file| file_ready(&target_dir.join(file)))
        .count();
    progress(completed, total);
    if completed == total {
        return Ok(target_dir);
    }

    log_event(
        events,
        "Kiểm tra tài nguyên VieNeu-TTS v3 Turbo (ONNX INT8).",
    );

    let voices_dest = target_dir.join("voices_v3_turbo.json");
    if !file_ready(&voices_dest) {
        let local_voices_candidates = [
            model_dir.join("v3turbo").join("voices_v3_turbo.json"),
            model_dir.join("voices_v3_turbo.json"),
        ];
        if let Some(source) = local_voices_candidates.iter().find(|path| file_ready(path)) {
            copy_atomic(source, &voices_dest)?;
        } else {
            const EMBEDDED_VOICES: &str = include_str!("voices_v3_turbo.json");
            fs::write(&voices_dest, EMBEDDED_VOICES)?;
        }
        completed += 1;
        progress(completed, total);
    }

    let local_model_dir = model_dir.join("v3turbo");
    if local_model_dir.is_dir() {
        for file in V3TURBO_GRAPH_FILES.iter().chain(MOSS_CODEC_FILES) {
            let source = local_model_dir.join(file);
            let destination = target_dir.join(file);
            if !file_ready(&destination) && file_ready(&source) {
                copy_atomic(&source, &destination)?;
                completed += 1;
                progress(completed, total);
            }
        }
    }

    if completed < total {
        log_event(
            events,
            format!("Tải {} file còn thiếu từ Hugging Face.", total - completed),
        );
        let api = ApiBuilder::new()
            .with_progress(false)
            .build()
            .map_err(|e| anyhow!("Không thể khởi tạo HF API: {}", e))?;

        let v3_repo = api.model(V3TURBO_HF_REPO.to_string());
        for &file in V3TURBO_GRAPH_FILES {
            let destination = target_dir.join(file);
            if !file_ready(&destination) {
                let remote_rel = format!("onnx_int8/{file}");
                let downloaded = v3_repo.get(&remote_rel).map_err(|error| {
                    anyhow!("Lỗi tải {} từ {}: {:?}", remote_rel, V3TURBO_HF_REPO, error)
                })?;
                copy_atomic(&downloaded, &destination)?;
                completed += 1;
                progress(completed, total);
            }
        }

        let moss_repo = api.model(MOSS_CODEC_HF_REPO.to_string());
        for &file in MOSS_CODEC_FILES {
            let destination = target_dir.join(file);
            if !file_ready(&destination) {
                let downloaded = moss_repo.get(file).map_err(|error| {
                    anyhow!("Lỗi tải {} từ {}: {:?}", file, MOSS_CODEC_HF_REPO, error)
                })?;
                copy_atomic(&downloaded, &destination)?;
                completed += 1;
                progress(completed, total);
            }
        }
    }

    if !v3turbo_models_ready(model_dir) {
        return Err(anyhow!(
            "Bộ model VieNeu-TTS chưa đầy đủ trong {}",
            target_dir.display()
        ));
    }
    log_event(events, "VieNeu-TTS v3 Turbo INT8 đã sẵn sàng.");
    Ok(target_dir)
}

/// Ensures all VieNeu-TTS v3-Turbo files.
pub fn ensure_v3turbo_models(model_dir: &Path, events: &Option<EventCallback>) -> Result<PathBuf> {
    ensure_v3turbo_models_with_progress(model_dir, events, |_, _| {})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ready_models_report_a_complete_progress_value_without_network_access() {
        let root =
            std::env::temp_dir().join(format!("vision-core-tts-models-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model_dir = root.join("models");
        let target = model_dir.join("tts").join("v3turbo");
        fs::create_dir_all(&target).unwrap();
        for file in V3TURBO_GRAPH_FILES
            .iter()
            .chain(MOSS_CODEC_FILES)
            .copied()
            .chain(std::iter::once("voices_v3_turbo.json"))
        {
            fs::write(target.join(file), b"present").unwrap();
        }

        assert!(v3turbo_models_ready(&model_dir));
        let mut updates = Vec::new();
        let result = ensure_v3turbo_models_with_progress(&model_dir, &None, |current, total| {
            updates.push((current, total));
        })
        .unwrap();
        assert_eq!(result, target);
        assert_eq!(updates, vec![(10, 10)]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn missing_model_files_keep_the_model_set_unready() {
        let root = std::env::temp_dir().join(format!(
            "vision-core-tts-models-missing-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let target = root.join("tts").join("v3turbo");
        fs::create_dir_all(&target).unwrap();
        fs::write(target.join(V3TURBO_GRAPH_FILES[0]), b"present").unwrap();

        assert!(!v3turbo_models_ready(&root));
        fs::remove_dir_all(root).unwrap();
    }
}
