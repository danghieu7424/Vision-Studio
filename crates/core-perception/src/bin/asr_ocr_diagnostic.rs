use anyhow::{Context, Result, bail};
use core_perception::{
    asr_ocr_diagnostics::{DiagnosticRange, build_asr_ocr_diagnostic},
    ocr::export_raw_vtt,
    sherpa::{build_sherpa_ocr_windows, transcribe_wav_windows_with_sherpa_with_progress},
};
use core_types::{RawSubtitleCue, SpeechMode};
use std::path::{Path, PathBuf};

struct Options {
    video: PathBuf,
    range: DiagnosticRange,
    padding_ms: u64,
    language: String,
    model_dir: PathBuf,
    output_dir: Option<PathBuf>,
}

fn main() -> Result<()> {
    let options = parse_args()?;
    run_diagnostic(options)
}

fn parse_args() -> Result<Options> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args
        .iter()
        .any(|arg| matches!(arg.as_str(), "--help" | "-h"))
    {
        print_usage();
        std::process::exit(0);
    }

    let mut video = None;
    let mut start_ms = None;
    let mut end_ms = None;
    let mut padding_ms = 300;
    let mut language = "zh".to_string();
    let mut model_dir = PathBuf::from("models/ASR");
    let mut output_dir = None;
    let mut index = 0;
    while index < args.len() {
        let value = |name: &str| {
            args.get(index + 1)
                .ok_or_else(|| anyhow::anyhow!("Missing value for {name}"))
        };
        match args[index].as_str() {
            "--video" => {
                video = Some(PathBuf::from(value("--video")?));
                index += 2;
            }
            "--from-ms" => {
                start_ms = Some(value("--from-ms")?.parse()?);
                index += 2;
            }
            "--to-ms" => {
                end_ms = Some(value("--to-ms")?.parse()?);
                index += 2;
            }
            "--padding-ms" => {
                padding_ms = value("--padding-ms")?.parse()?;
                index += 2;
            }
            "--language" => {
                language = value("--language")?.clone();
                index += 2;
            }
            "--model-dir" => {
                model_dir = PathBuf::from(value("--model-dir")?);
                index += 2;
            }
            "--output-dir" => {
                output_dir = Some(PathBuf::from(value("--output-dir")?));
                index += 2;
            }
            unknown => bail!("Unknown argument: {unknown}"),
        }
    }

    let video = video.ok_or_else(|| anyhow::anyhow!("Missing required --video <path>"))?;
    let start_ms = start_ms.ok_or_else(|| anyhow::anyhow!("Missing required --from-ms <ms>"))?;
    let end_ms = end_ms.ok_or_else(|| anyhow::anyhow!("Missing required --to-ms <ms>"))?;
    if end_ms <= start_ms {
        bail!("--to-ms must be greater than --from-ms");
    }

    Ok(Options {
        video,
        range: DiagnosticRange { start_ms, end_ms },
        padding_ms,
        language,
        model_dir,
        output_dir,
    })
}

fn run_diagnostic(options: Options) -> Result<()> {
    if !options.video.is_file() {
        bail!("Video file does not exist: {}", options.video.display());
    }
    let video_stem = options
        .video
        .file_stem()
        .and_then(|stem| stem.to_str())
        .context("Video filename must be valid UTF-8")?;
    let input_dir = options
        .video
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let temp_dir = input_dir.join(format!(".tmp_{video_stem}"));
    let ocr_dir = temp_dir.join("OCR");
    let asr_dir = temp_dir.join("ASR");
    let language_key = options
        .language
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character
            } else {
                '-'
            }
        })
        .collect::<String>();
    let ocr_cache = ocr_dir.join("ocr_cues.json");
    let sherpa_cache = asr_dir.join(format!("sherpa_{language_key}_vocal_clean_cues.json"));
    let vocal_wav = asr_dir.join(format!("{video_stem}.vocal-clean.16k.wav"));

    let ocr_cues: Vec<RawSubtitleCue> = read_json(&ocr_cache)?;
    let sherpa_vad_cues: Vec<RawSubtitleCue> = read_json(&sherpa_cache)?;
    let wav_reader = hound::WavReader::open(&vocal_wav)
        .with_context(|| format!("Could not open vocal WAV {}", vocal_wav.display()))?;
    let wav_spec = wav_reader.spec();
    if wav_spec.sample_rate != 16_000 || wav_spec.channels != 1 {
        bail!(
            "Expected mono 16 kHz vocal WAV, got {} Hz / {} channels",
            wav_spec.sample_rate,
            wav_spec.channels
        );
    }
    let duration_ms =
        u64::from(wav_reader.duration()).saturating_mul(1000) / u64::from(wav_spec.sample_rate);

    let selected_ocr_cues: Vec<RawSubtitleCue> = ocr_cues
        .iter()
        .filter(|cue| {
            cue.vtt_settings.as_deref() == Some("line:90%")
                && cue.start_ms < options.range.end_ms
                && cue.end_ms > options.range.start_ms
        })
        .map(|cue| {
            let mut cue = cue.clone();
            cue.start_ms = cue.start_ms.max(options.range.start_ms);
            cue.end_ms = cue.end_ms.min(options.range.end_ms);
            cue
        })
        .collect();
    let windows = build_sherpa_ocr_windows(&selected_ocr_cues, duration_ms, options.padding_ms);
    let model_path = options.model_dir.join("sherpa-sensevoice");
    for required in ["model.int8.onnx", "tokens.txt"] {
        let model_file = model_path.join(required);
        if !model_file.is_file() || model_file.metadata()?.len() == 0 {
            bail!(
                "Missing local Sherpa model file {}; refusing to download during diagnosis",
                model_file.display()
            );
        }
    }

    eprintln!(
        "OCR-window Sherpa: {} windows, {} OCR dialogue cues, {} ms padding",
        windows.len(),
        selected_ocr_cues.len(),
        options.padding_ms
    );
    let window_results = transcribe_wav_windows_with_sherpa_with_progress(
        &vocal_wav,
        &options.model_dir,
        Some(&options.language),
        &windows,
        |current, total| eprintln!("Sherpa window {current}/{total}"),
    )?;

    let report = build_asr_ocr_diagnostic(
        options.range,
        options.padding_ms,
        &ocr_cues,
        &sherpa_vad_cues,
        &window_results,
    );
    let output_dir = options.output_dir.unwrap_or(asr_dir);
    std::fs::create_dir_all(&output_dir)?;
    let range_key = format!("{}_{}", options.range.start_ms, options.range.end_ms);
    let report_path = output_dir.join(format!("asr_ocr_diagnostic_{range_key}.json"));
    let candidates_path = output_dir.join(format!("asr_ocr_recovery_candidates_{range_key}.vtt"));
    let report_bytes = serde_json::to_vec_pretty(&report)?;
    std::fs::write(&report_path, report_bytes)?;

    let candidate_cues: Vec<RawSubtitleCue> = report
        .recovery_candidates
        .iter()
        .map(|candidate| RawSubtitleCue {
            id: candidate.candidate_id,
            start_ms: candidate.start_ms,
            end_ms: candidate.end_ms,
            raw_text: format!(
                "[PROPOSED Sherpa VAD - approximate timing - review required]\n{}",
                candidate.text
            ),
            asr_evidence: None,
            vtt_settings: Some("line:90%".to_string()),
            active_face_id: None,
            is_monologue: false,
            is_crowd_chorus: false,
            speech_mode: SpeechMode::DirectDialogue,
            reverb_score: 0.0,
        })
        .collect();
    std::fs::write(&candidates_path, export_raw_vtt(&candidate_cues))?;

    println!("OCR cues analyzed: {}", report.ocr_cues.len());
    println!(
        "Full-track Sherpa VAD spans analyzed: {}",
        report.sherpa_vad_spans.len()
    );
    println!(
        "OCR-window Sherpa windows: {}",
        report.sherpa_ocr_windows.len()
    );
    println!("Recovery candidates: {}", report.recovery_candidates.len());
    println!("Diagnostic JSON: {}", report_path.display());
    println!("Review VTT: {}", candidates_path.display());
    Ok(())
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("Could not read cached artifact {}", path.display()))?;
    serde_json::from_slice(&bytes)
        .with_context(|| format!("Could not parse cached artifact {}", path.display()))
}

fn print_usage() {
    println!(
        "Generate an OCR/Sherpa diagnostic and recovery-candidate sidecars from existing caches.\n\n\
         Usage: cargo run -p core-perception --bin asr-ocr-diagnostic -- --video <VIDEO> --from-ms <MS> --to-ms <MS> [options]\n\n\
         Options:\n\
         --padding-ms <MS>  OCR-window padding (default: 300)\n\
         --language <LANG> Sherpa language (default: zh)\n\
         --model-dir <DIR> Sherpa model root (default: models/ASR)\n\
         --output-dir <DIR> Sidecar directory (default: the video's ASR cache directory)"
    );
}
