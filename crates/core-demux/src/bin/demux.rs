//! `demux` — Pipeline step 2 runner: demux → UVR-MDX 2-stem → 3-stream mix → preview.
//!
//! ```text
//! cargo run -p core-demux --release --bin demux -- --input input/S02E001.mp4
//! ```

use anyhow::{Context, Result, bail};
use core_demux::mix::ensure_44k_stereo_wav;
use core_demux::{
    MixConfig, Stereo, decode_to_stereo, demux_video, read_wav_stereo, render_mix, separate_stems,
    write_wav_f32,
};
use core_muxing::stretch_video_if_needed;
use core_tts::VideoFreezeSegment;
use std::path::{Path, PathBuf};
use std::process::Command;

const MODEL_CANDIDATES: [&str; 3] = [
    "models/Demux/Kim_Vocal_2.onnx",
    "models/Demux/UVR-MDX-NET-Voc_FT.onnx",
    "reference/models/Kim_Vocal_2.onnx",
];

struct Args {
    input: PathBuf,
    model: Option<PathBuf>,
    dub: Option<PathBuf>,
    freezes: Option<PathBuf>,
    output_dir: PathBuf,
    threads: usize,
    frames_fps: u32,
    extract_frames: bool,
    force_demux: bool,
    force_separate: bool,
    skip_preview: bool,
    config: MixConfig,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,ort=warn".into()),
        )
        .init();
    run(parse_args()?)
}

fn parse_args() -> Result<Args> {
    let mut args = std::env::args().skip(1);
    let mut input: Option<PathBuf> = None;
    let mut model = None;
    let mut dub = None;
    let mut freezes = None;
    let mut output_dir = PathBuf::from("output");
    let mut threads = 4usize;
    let mut frames_fps = 1u32;
    let mut extract_frames = false;
    let mut force_demux = false;
    let mut force_separate = false;
    let mut skip_preview = false;
    let mut config = MixConfig::default();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--input" | "-i" => {
                input = Some(PathBuf::from(args.next().context("--input cần giá trị")?))
            }
            "--model" => model = Some(PathBuf::from(args.next().context("--model cần giá trị")?)),
            "--dub" => dub = Some(PathBuf::from(args.next().context("--dub cần giá trị")?)),
            "--freezes" => {
                freezes = Some(PathBuf::from(args.next().context("--freezes cần giá trị")?))
            }
            "--output" | "-o" => {
                output_dir = PathBuf::from(args.next().context("--output cần giá trị")?)
            }
            "--threads" => {
                threads = args
                    .next()
                    .context("--threads cần giá trị")?
                    .parse()
                    .context("--threads phải là số")?
            }
            "--frames-fps" => {
                frames_fps = args
                    .next()
                    .context("--frames-fps cần giá trị")?
                    .parse()
                    .context("--frames-fps phải là số")?
            }
            "--frames" => extract_frames = true,
            "--force-demux" => force_demux = true,
            "--force-separate" => force_separate = true,
            "--skip-preview" => skip_preview = true,
            "--no-ducking" => config.ducking = false,
            "--ducking" => config.ducking = true,
            "--dub-volume" => {
                config.dub_volume = args
                    .next()
                    .context("--dub-volume cần giá trị")?
                    .parse()
                    .context("--dub-volume phải là số")?
            }
            "--original-volume" => {
                config.original_vocal_volume = args
                    .next()
                    .context("--original-volume cần giá trị")?
                    .parse()
                    .context("--original-volume phải là số")?
            }
            "--background-volume" => {
                config.background_volume = args
                    .next()
                    .context("--background-volume cần giá trị")?
                    .parse()
                    .context("--background-volume phải là số")?
            }
            "--duck-volume" => {
                config.duck_volume = args
                    .next()
                    .context("--duck-volume cần giá trị")?
                    .parse()
                    .context("--duck-volume phải là số")?
            }
            "--help" | "-h" => {
                print_help();
                std::process::exit(0);
            }
            other => bail!("Tham số không hợp lệ: {other} (dùng --help)"),
        }
    }

    Ok(Args {
        input: input.context("Thiếu --input <video>")?,
        model,
        dub,
        freezes,
        output_dir,
        threads,
        frames_fps,
        extract_frames,
        force_demux,
        force_separate,
        skip_preview,
        config,
    })
}

fn print_help() {
    println!(
        "demux — VisionSub Studio step 2\n\
         \n\
         --input <video>          Video gốc (bắt buộc)\n\
         --model <onnx>           Model MDX-Net (mặc định models/Demux/Kim_Vocal_2.onnx)\n\
         --dub <audio>            Track thuyết minh (mặc định .tmp_<stem>/TTS/align.aac)\n\
         --freezes <json>         Điểm freeze (mặc định .tmp_<stem>/TTS/freezes.json)\n\
         --output <dir>           Thư mục xuất preview (mặc định output)\n\
         --threads <n>            Số luồng ONNX (mặc định 4)\n\
         --frames                 Trích thêm frames PNG\n\
         --frames-fps <fps>       FPS trích frames (mặc định 1)\n\
         --force-demux            Tách lại audio/video dù đã có cache\n\
         --force-separate         Tách lại stem dù đã có cache\n\
         --no-ducking             Tắt auto-ducking nhạc nền\n\
         --dub-volume <f>         Âm lượng thuyết minh (mặc định 1.1)\n\
         --original-volume <f>    Âm lượng giọng gốc giữ lại (mặc định 0.15)\n\
         --background-volume <f>  Âm lượng nhạc nền (mặc định 1.2)\n\
         --duck-volume <f>        Nhạc nền khi có thoại (mặc định 0.85)\n\
         --skip-preview           Không xuất file preview .mp4"
    );
}

fn resolve_model(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = explicit {
        if path.exists() {
            return Ok(path.to_path_buf());
        }
        bail!("Không tìm thấy model: {}", path.display());
    }
    for candidate in MODEL_CANDIDATES {
        let path = Path::new(candidate);
        if path.exists() {
            return Ok(path.to_path_buf());
        }
    }
    bail!(
        "Không tìm thấy model MDX-Net. Đặt Kim_Vocal_2.onnx vào models/Demux/ hoặc truyền --model"
    )
}

fn load_freezes(path: Option<&Path>) -> Vec<VideoFreezeSegment> {
    let Some(path) = path else {
        return Vec::new();
    };
    if !path.exists() {
        tracing::warn!("[Demux] Không thấy file freeze: {}", path.display());
        return Vec::new();
    }
    match std::fs::read_to_string(path)
        .ok()
        .and_then(|txt| serde_json::from_str::<Vec<VideoFreezeSegment>>(&txt).ok())
    {
        Some(list) => list,
        None => {
            tracing::warn!("[Demux] Không đọc được freeze JSON: {}", path.display());
            Vec::new()
        }
    }
}

fn run(args: Args) -> Result<()> {
    let input = args.input.clone();
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("video")
        .to_string();
    let work_dir = input
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    std::fs::create_dir_all(&args.output_dir)?;

    // 1. Demux (reference/Demux layout).
    let demux = demux_video(&input, &work_dir, args.frames_fps, !args.extract_frames)?;
    let audio_dir = demux.tmp_dir.join("Audio");
    std::fs::create_dir_all(&audio_dir)?;

    // 2. 2-stem separation, cached in `.tmp_<stem>/Audio/`.
    let audio_44k = audio_dir.join("audio_44k.wav");
    if args.force_demux || !audio_44k.exists() {
        ensure_44k_stereo_wav(&demux.audio_ori, &audio_44k)?;
    }
    let vocals_path = audio_dir.join("vocals.wav");
    let background_path = audio_dir.join("background.wav");

    let (vocals, background) =
        if !args.force_separate && vocals_path.exists() && background_path.exists() {
            tracing::info!("[Demux] Dùng lại stem đã cache: {}", audio_dir.display());
            (
                read_wav_stereo(&vocals_path)?,
                read_wav_stereo(&background_path)?,
            )
        } else {
            let model = resolve_model(args.model.as_deref())?;
            let mix_44k = read_wav_stereo(&audio_44k)?;
            let stems = separate_stems(&mix_44k, &model, Default::default(), args.threads)?;
            write_wav_f32(&vocals_path, &stems.vocals)?;
            write_wav_f32(&background_path, &stems.background)?;
            tracing::info!("[Demux] Đã lưu stem: {}", audio_dir.display());
            (stems.vocals, stems.background)
        };

    // 3. Freeze points + dub track (silence-free timeline already padded by core-tts).
    let freezes_path = args
        .freezes
        .clone()
        .unwrap_or_else(|| demux.tmp_dir.join("TTS").join("freezes.json"));
    let freezes = load_freezes(Some(&freezes_path));

    let dub_path = args.dub.clone().or_else(|| {
        let candidate = demux.tmp_dir.join("TTS").join("align.aac");
        candidate.exists().then_some(candidate)
    });
    let dub: Option<Stereo> = match &dub_path {
        Some(path) if path.exists() => {
            tracing::info!("[Demux] Giải mã thuyết minh: {}", path.display());
            Some(decode_to_stereo(path, background.sample_rate)?)
        }
        _ => {
            tracing::warn!("[Demux] Không có track thuyết minh, mix chỉ gồm giọng gốc + nhạc nền");
            None
        }
    };

    let expected_ms = background.duration_ms() + freezes.iter().map(|f| f.freeze_ms).sum::<u64>();
    if let Some(d) = &dub {
        let dub_duration_ms = d.duration_ms();
        if dub_duration_ms > expected_ms.saturating_add(500) {
            tracing::warn!(
                "[Demux] Thuyết minh vượt timeline video {}ms; giữ video 1x và không cắt đuôi audio",
                dub_duration_ms - expected_ms,
            );
        } else if dub_duration_ms.saturating_add(500) < expected_ms {
            tracing::warn!(
                "[Demux] Thuyết minh ngắn hơn timeline video {}ms",
                expected_ms - dub_duration_ms,
            );
        }
    }

    // 4. Mix 3 luồng + soft limiter, ghi `.tmp_<stem>/Audio/mix.wav` để mix lại nhanh.
    let (mix_audio, stats) =
        render_mix(dub.as_ref(), &vocals, &background, &freezes, &args.config)?;
    let mix_wav = audio_dir.join("mix.wav");
    write_wav_f32(&mix_wav, &mix_audio)?;
    std::fs::write(
        audio_dir.join("mix_stats.json"),
        serde_json::to_string_pretty(&stats)?,
    )?;
    tracing::info!(
        "[Demux] Mix {:.1}s | peak {:.3} → {:.3} | clip trước limiter: {} mẫu | ducking {} ({:.0}%)",
        stats.duration_ms as f32 / 1000.0,
        stats.peak_before_limiter,
        stats.peak_after_limiter,
        stats.samples_over_0dbfs,
        stats.ducking,
        stats.duck_active_ratio * 100.0
    );

    // 5. Video freeze-frame stretch (reuse core-muxing) + preview mux for quality review.
    if !args.skip_preview {
        let mux_dir = demux.tmp_dir.join("Muxing");
        let stretched = stretch_video_if_needed(&input, &freezes, &mux_dir, &stem)?;
        let preview = args.output_dir.join(format!("{}.demux.mp4", stem));
        mux_preview(&stretched, &mix_wav, &preview)?;
        println!(
            "\n✔ Preview: {}\n  Stems:   {}\n  Mix WAV: {}",
            preview.display(),
            audio_dir.display(),
            mix_wav.display()
        );
    }

    Ok(())
}

fn mux_preview(video: &Path, mix_wav: &Path, output: &Path) -> Result<()> {
    if let Some(parent) = output.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let out = Command::new("ffmpeg")
        .args(["-y", "-v", "error", "-i"])
        .arg(video)
        .arg("-i")
        .arg(mix_wav)
        .args([
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar",
            "48000",
        ])
        .arg(output)
        .output()
        .context("Không chạy được ffmpeg để xuất preview")?;
    if !out.status.success() {
        bail!(
            "ffmpeg xuất preview thất bại: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(())
}
