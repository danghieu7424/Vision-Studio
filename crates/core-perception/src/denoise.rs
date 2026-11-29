use anyhow::{Context, Result, bail};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

/// Denoise a separated vocal stem and reuse a current result when possible.
pub fn denoise_vocals(vocals_path: &Path, output_path: &Path, model_dir: &Path) -> Result<PathBuf> {
    if output_is_current(vocals_path, output_path) {
        tracing::info!("[Denoise] Dùng lại vocal đã lọc: {}", output_path.display());
        return Ok(output_path.to_path_buf());
    }

    let binary = locate_deepfilter(model_dir)?;
    let parent = output_path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent)?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let temp_dir = parent.join(format!(".deepfilter_temp_{nonce}"));
    std::fs::create_dir_all(&temp_dir)?;

    let output = Command::new(&binary)
        .arg(vocals_path)
        .arg("-o")
        .arg(&temp_dir)
        .output()
        .with_context(|| format!("Không chạy được DeepFilterNet: {}", binary.display()))?;
    if !output.status.success() {
        bail!(
            "DeepFilterNet thất bại ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }

    let produced = temp_dir.join(
        vocals_path
            .file_name()
            .context("Tên file vocal đầu vào không hợp lệ")?,
    );
    if !produced.is_file() || produced.metadata()?.len() == 0 {
        bail!(
            "DeepFilterNet không tạo file đầu ra hợp lệ: {}",
            produced.display()
        );
    }
    if output_path.exists() {
        std::fs::remove_file(output_path)?;
    }
    std::fs::rename(&produced, output_path).with_context(|| {
        format!(
            "Không chuyển được vocal đã lọc từ {} sang {}",
            produced.display(),
            output_path.display()
        )
    })?;
    let _ = std::fs::remove_dir_all(&temp_dir);
    tracing::info!("[Denoise] Đã lưu vocal sạch: {}", output_path.display());
    Ok(output_path.to_path_buf())
}

fn output_is_current(input: &Path, output: &Path) -> bool {
    let Ok(input_meta) = input.metadata() else {
        return false;
    };
    let Ok(output_meta) = output.metadata() else {
        return false;
    };
    output_meta.len() > 0
        && input_meta.modified().unwrap_or(SystemTime::UNIX_EPOCH)
            <= output_meta.modified().unwrap_or(SystemTime::UNIX_EPOCH)
}

fn locate_deepfilter(model_dir: &Path) -> Result<PathBuf> {
    let exe = if cfg!(windows) {
        "deep-filter.exe"
    } else {
        "deep-filter"
    };
    let mut candidates = Vec::new();
    if let Some(configured) = std::env::var_os("DEEP_FILTER_BIN") {
        candidates.push(PathBuf::from(configured));
    }
    candidates.push(model_dir.join("deepfilter").join(exe));
    candidates.push(model_dir.join(exe));
    candidates.push(
        Path::new("reference")
            .join("models")
            .join("deepfilter")
            .join(exe),
    );
    if let Some(path) = std::env::var_os("PATH") {
        candidates.extend(std::env::split_paths(&path).map(|dir| dir.join(exe)));
    }

    candidates
        .into_iter()
        .find(|path| path.is_file())
        .with_context(|| {
            format!(
                "Không tìm thấy {exe}. Đặt executable vào {} hoặc cấu hình DEEP_FILTER_BIN",
                model_dir.display()
            )
        })
}
