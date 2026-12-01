//! VisionSub Studio: terminal pipeline runner with optional local web UI.

mod terminal_ui;

use axum::{
    Json, Router,
    extract::State,
    http::{StatusCode, Uri, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use core_demux::{
    MIX_RENDER_VERSION, MixConfig, build_dub_mix_with_stage_progress,
    ensure_audio_stems_with_progress,
};
use core_ingestion::{
    chunk_cues_into_scenes_with_limit, detect_scene_cuts, extract_audio_16khz_mono,
    extract_keyframe, probe_duration_ms,
};
use core_muxing::{mux_to_mkv, resolve_mkvmerge, stretch_video_if_needed};
use core_ontology::{DirectedRelationshipGraph, GenreProfile};
use core_perception::{
    denoise::denoise_vocals,
    enrich_cues_with_audio_dsp,
    ocr::{
        NormalizedRoi, OcrRoiConfig,
        caption_filter::{RecurrenceSettings, find_recurrent_text_candidates},
        export_raw_vtt, export_raw_vtt_with_speakers, extract_ocr_separated_with_progress,
        merge_ocr_and_asr_cues,
    },
    sherpa::{
        SherpaWindowResult, build_sherpa_ocr_windows,
        transcribe_wav_windows_with_sherpa_with_progress, transcribe_wav_with_sherpa_with_progress,
    },
    transcribe_wav_with_whisper_with_progress,
};
use core_qa::export_vi_vtt;
use core_tts::synthesize_aligned_dub_with_progress;
use core_types::{AsrEvidence, DirectedPronounEdge, FinalSubtitleCue, RawSubtitleCue, SharedFrame};
use core_vlm::{
    GeminiVlmBackend, GlossaryFallbackBackend, OllamaVlmBackend, OpenAiCompatibleBackend,
    VlmBackend, translate_scene_with_qa, vram_manager::VramOrchestrator,
};
use rust_embed::Embed;
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, hash_map::DefaultHasher},
    hash::{Hash, Hasher},
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, mpsc::Sender},
};
use tokio::net::TcpListener;

#[derive(Embed)]
#[folder = "../../frontend/dist"]
struct EmbeddedFrontendAssets;

#[derive(Embed)]
#[folder = "../../genres"]
struct EmbeddedGenreCartridges;

struct AppState {
    models_dir: PathBuf,
    use_vulkan: bool,
    graph: Mutex<DirectedRelationshipGraph>,
    last_cues: Mutex<Vec<FinalSubtitleCue>>,
}

#[derive(Deserialize)]
struct TranslateJobRequest {
    video_path: String,
    output_dir: Option<String>,
    genre_id: String,
    ollama_model: Option<String>,
}

#[derive(Serialize)]
struct TranslateJobResponse {
    status: &'static str,
    message: String,
    cues_count: usize,
    vtt_path: Option<String>,
    srt_path: Option<String>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args
        .iter()
        .any(|arg| matches!(arg.as_str(), "--help" | "-h"))
    {
        println!(
            "VisionSub Studio\n\n\
             Usage: vss [--config FILE] [--input VIDEO_OR_DIR] [--output DIR] [options]\n\
             Default: open the TUI and process the configured input\n\
             --cli   run without the TUI\n\
             --web   open the legacy local web interface\n\
             --ocr-window-sherpa  enable OCR-timed Sherpa cross-check\n\
             --ocr-window-padding-ms N  set the OCR audio-window padding\n\
             --help  show this help"
        );
        return Ok(());
    }

    if args.iter().any(|a| a == "--cli") {
        init_console_tracing()?;
        return run_cli_mode(&args[1..], None).await;
    }
    if args.iter().any(|arg| arg == "--web") {
        init_console_tracing()?;
    } else {
        return terminal_ui::run_tui_mode(args[1..].to_vec()).await;
    }

    let exe_dir = std::env::current_exe()?
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();

    let shared_state = Arc::new(AppState {
        models_dir: exe_dir.join("models"),
        use_vulkan: true,
        graph: Mutex::new(DirectedRelationshipGraph::new()),
        last_cues: Mutex::new(Vec::new()),
    });

    let app = Router::new()
        .route("/api/health", get(health_check))
        .route("/api/genres", get(list_available_genres))
        .route("/api/cues", get(get_last_cues))
        .route("/api/graph/edge", post(upsert_graph_edge))
        .route("/api/translate", post(start_translation_job))
        .fallback(serve_embedded_ui)
        .with_state(shared_state);

    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let local_addr: SocketAddr = listener.local_addr()?;
    let app_url = format!("http://{}", local_addr);

    tracing::info!("VisionSub Studio Local Server running at: {}", app_url);
    if std::env::var("VISIONSUB_NO_BROWSER").is_err()
        && let Err(err) = open::that(&app_url)
    {
        tracing::warn!("Could not open browser ({}). Visit: {}", err, app_url);
    }

    axum::serve(listener, app).await?;
    Ok(())
}

fn init_console_tracing() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .try_init()
        .map_err(|error| anyhow::anyhow!("Could not initialize console logging: {error}"))?;
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BackendKind {
    Auto,
    Gemini,
    OpenAi,
    Ollama,
    Fallback,
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct AppConfig {
    paths: PathsConfig,
    ocr: OcrSectionConfig,
    asr: AsrSectionConfig,
    vlm: VlmSectionConfig,
    tts: TtsSectionConfig,
    muxing: MuxingSectionConfig,
    mix: MixSectionConfig,
    stages: StagesSectionConfig,
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct PathsConfig {
    input: Option<String>,
    output: Option<String>,
    genre: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct OcrSectionConfig {
    subtitle_roi: Option<String>,
    caption_roi: Option<String>,
    subtitle_fps: Option<u32>,
    caption_fps: Option<u32>,
    caption_filter_enabled: Option<bool>,
    caption_repeat_min_occurrences: Option<usize>,
    caption_repeat_min_separation_seconds: Option<u64>,
    caption_long_dwell_seconds: Option<u64>,
    caption_filter_confidence: Option<f32>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct AsrSectionConfig {
    whisper_enabled: Option<bool>,
    sherpa_enabled: Option<bool>,
    sherpa_language: Option<String>,
    ocr_window_sherpa_enabled: Option<bool>,
    ocr_window_padding_ms: Option<u64>,
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct VlmSectionConfig {
    backend: Option<String>,
    model: Option<String>,
    api_base: Option<String>,
    rate_limit_ms: Option<u64>,
}

#[derive(Debug, Deserialize)]
#[serde(default)]
struct TtsSectionConfig {
    enabled: bool,
    voice: String,
    threads: usize,
}

impl Default for TtsSectionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            voice: "Trúc Ly".to_string(),
            threads: 4,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(default)]
struct MuxingSectionConfig {
    enabled: bool,
    mkvmerge_path: Option<String>,
    only_mkv_in_output: bool,
}

impl Default for MuxingSectionConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            mkvmerge_path: None,
            only_mkv_in_output: true,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(default)]
struct MixSectionConfig {
    dub_volume: f32,
    original_vocal_volume: f32,
    background_volume: f32,
    ducking: bool,
    duck_volume: f32,
}

impl Default for MixSectionConfig {
    fn default() -> Self {
        let mix = MixConfig::default();
        Self {
            dub_volume: mix.dub_volume,
            original_vocal_volume: mix.original_vocal_volume,
            background_volume: mix.background_volume,
            ducking: mix.ducking,
            duck_volume: mix.duck_volume,
        }
    }
}

impl MixSectionConfig {
    fn to_mix_config(&self) -> MixConfig {
        MixConfig {
            dub_volume: self.dub_volume,
            original_vocal_volume: self.original_vocal_volume,
            background_volume: self.background_volume,
            ducking: self.ducking,
            duck_volume: self.duck_volume,
            ..MixConfig::default()
        }
    }
}

#[derive(Debug, Deserialize, Default)]
#[serde(default)]
struct StagesSectionConfig {
    force_ocr: bool,
    force_asr: bool,
    force_vlm: bool,
    force_tts: bool,
    force_mux: bool,
}

#[derive(Clone)]
struct PipelineOptions {
    backend: BackendKind,
    model: Option<String>,
    api_base: Option<String>,
    rate_limit_ms: u64,
    roi_cfg: OcrRoiConfig,
    caption_filter: CaptionFilterOptions,
    whisper_enabled: bool,
    sherpa_enabled: bool,
    sherpa_language: Option<String>,
    ocr_window_sherpa_enabled: bool,
    ocr_window_padding_ms: u64,
    progress_tx: Option<Sender<PipelineProgress>>,
    tts_enabled: bool,
    tts_voice: String,
    tts_threads: usize,
    mux_enabled: bool,
    mkvmerge_path: Option<PathBuf>,
    only_mkv_in_output: bool,
    mix: MixConfig,
    force_ocr: bool,
    force_asr: bool,
    force_vlm: bool,
    force_tts: bool,
    force_mux: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct PipelineProgress {
    pub(crate) stage: String,
    pub(crate) current: usize,
    pub(crate) total: Option<usize>,
    pub(crate) unit: String,
    pub(crate) detail: String,
}

fn report_pipeline_progress(
    opts: &PipelineOptions,
    stage: impl Into<String>,
    current: usize,
    total: usize,
    detail: impl Into<String>,
) {
    report_pipeline_progress_with_unit(opts, stage, current, total, "bước", detail);
}

fn report_pipeline_progress_with_unit(
    opts: &PipelineOptions,
    stage: impl Into<String>,
    current: usize,
    total: usize,
    unit: impl Into<String>,
    detail: impl Into<String>,
) {
    if let Some(tx) = &opts.progress_tx {
        let _ = tx.send(PipelineProgress {
            stage: stage.into(),
            current,
            total: Some(total.max(1)),
            unit: unit.into(),
            detail: detail.into(),
        });
    }
}

fn report_pipeline_loading(
    opts: &PipelineOptions,
    stage: impl Into<String>,
    detail: impl Into<String>,
) {
    if let Some(tx) = &opts.progress_tx {
        let _ = tx.send(PipelineProgress {
            stage: stage.into(),
            current: 0,
            total: None,
            unit: "bước".to_string(),
            detail: detail.into(),
        });
    }
}

#[derive(Clone, Copy)]
struct CaptionFilterOptions {
    enabled: bool,
    min_occurrences: usize,
    min_separation_ms: u64,
    long_dwell_ms: u64,
    confidence_threshold: f32,
}

#[derive(Debug, Serialize, Deserialize)]
struct CaptionFilterReport {
    version: u32,
    signature: u64,
    candidates: Vec<CaptionCandidateReview>,
    removed_cue_ids: Vec<usize>,
    edits: Vec<CaptionCueEdit>,
}

#[derive(Debug, Serialize, Deserialize)]
struct CaptionCueEdit {
    cue_id: usize,
    raw_text: String,
}

#[derive(Debug, Serialize, Deserialize)]
struct CaptionCandidateReview {
    text: String,
    cue_ids: Vec<usize>,
    occurrences: usize,
    regions: Vec<String>,
    classification: String,
    confidence: f32,
    rationale: String,
    suppressed_lines: Vec<String>,
    affected_cue_ids: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct CaptionAgentResponse {
    classification: String,
    confidence: f32,
    rationale: String,
    #[serde(default)]
    suppress_lines: Vec<String>,
}

impl Default for PipelineOptions {
    fn default() -> Self {
        Self {
            backend: BackendKind::Auto,
            model: None,
            api_base: None,
            rate_limit_ms: 4500,
            roi_cfg: OcrRoiConfig::default(),
            caption_filter: CaptionFilterOptions {
                enabled: true,
                min_occurrences: 2,
                min_separation_ms: 8_000,
                long_dwell_ms: 20_000,
                confidence_threshold: 0.9,
            },
            whisper_enabled: false,
            sherpa_enabled: true,
            sherpa_language: None,
            ocr_window_sherpa_enabled: false,
            ocr_window_padding_ms: 300,
            progress_tx: None,
            tts_enabled: true,
            tts_voice: "Trúc Ly".to_string(),
            tts_threads: 4,
            mux_enabled: true,
            mkvmerge_path: None,
            only_mkv_in_output: true,
            mix: MixConfig::default(),
            force_ocr: false,
            force_asr: false,
            force_vlm: false,
            force_tts: false,
            force_mux: false,
        }
    }
}

fn load_env_file_into(path: &str, map: &mut HashMap<String, String>) {
    let Ok(content) = std::fs::read_to_string(path) else {
        return;
    };
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim().to_string();
            let val = v.trim().trim_matches('"').trim_matches('\'').to_string();
            if !key.is_empty() && !val.is_empty() {
                map.insert(key, val);
            }
        }
    }
}

fn load_dotenv_map() -> HashMap<String, String> {
    let mut map = HashMap::new();
    load_env_file_into(".env", &mut map);
    load_env_file_into(".key.env", &mut map);
    map
}

fn collect_gemini_keys(dotenv: &HashMap<String, String>) -> Vec<String> {
    let mut keys = Vec::new();
    if let Ok(env_k) = std::env::var("GEMINI_API_KEY")
        && !env_k.trim().is_empty()
    {
        keys.push(env_k.trim().to_string());
    }
    let mut numbered: Vec<(String, String)> = dotenv
        .iter()
        .filter(|(k, _)| k.starts_with("GEMINI_API_KEY"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    numbered.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, val) in numbered {
        if !val.trim().is_empty() && !keys.contains(&val) {
            keys.push(val);
        }
    }
    keys
}

fn get_secret(dotenv: &HashMap<String, String>, key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| dotenv.get(key).cloned())
}

fn parse_backend_kind(s: &str) -> BackendKind {
    match s.to_ascii_lowercase().as_str() {
        "gemini" => BackendKind::Gemini,
        "openai" => BackendKind::OpenAi,
        "ollama" => BackendKind::Ollama,
        "fallback" => BackendKind::Fallback,
        _ => BackendKind::Auto,
    }
}

pub(crate) async fn run_cli_mode(
    args: &[String],
    progress_tx: Option<Sender<PipelineProgress>>,
) -> anyhow::Result<()> {
    let mut config_path = PathBuf::from("config.toml");
    for idx in 0..args.len() {
        if (args[idx] == "--config" || args[idx] == "-c") && idx + 1 < args.len() {
            config_path = PathBuf::from(&args[idx + 1]);
        }
    }

    let cfg: AppConfig = if config_path.exists() {
        let raw = std::fs::read_to_string(&config_path)?;
        tracing::info!("Loaded configuration from '{}'", config_path.display());
        toml::from_str(&raw)?
    } else {
        AppConfig::default()
    };

    let mut input_path: Option<PathBuf> = cfg.paths.input.as_deref().map(PathBuf::from);
    let mut output_dir: PathBuf = PathBuf::from(cfg.paths.output.as_deref().unwrap_or("output"));
    let mut genre_id = cfg
        .paths
        .genre
        .clone()
        .unwrap_or_else(|| "xianxia_tutien".to_string());

    let mut opts = PipelineOptions {
        backend: cfg
            .vlm
            .backend
            .as_deref()
            .map(parse_backend_kind)
            .unwrap_or(BackendKind::Auto),
        model: cfg.vlm.model.clone(),
        api_base: cfg.vlm.api_base.clone(),
        rate_limit_ms: cfg.vlm.rate_limit_ms.unwrap_or(4500),
        roi_cfg: OcrRoiConfig {
            subtitle_roi: cfg
                .ocr
                .subtitle_roi
                .as_deref()
                .and_then(NormalizedRoi::parse)
                .unwrap_or(OcrRoiConfig::default().subtitle_roi),
            caption_roi: cfg
                .ocr
                .caption_roi
                .as_deref()
                .and_then(NormalizedRoi::parse)
                .unwrap_or(OcrRoiConfig::default().caption_roi),
            subtitle_fps: cfg.ocr.subtitle_fps.unwrap_or(10),
            caption_fps: cfg.ocr.caption_fps.unwrap_or(5),
        },
        caption_filter: CaptionFilterOptions {
            enabled: cfg.ocr.caption_filter_enabled.unwrap_or(true),
            min_occurrences: cfg.ocr.caption_repeat_min_occurrences.unwrap_or(2).max(2),
            min_separation_ms: cfg
                .ocr
                .caption_repeat_min_separation_seconds
                .unwrap_or(8)
                .saturating_mul(1000),
            long_dwell_ms: cfg
                .ocr
                .caption_long_dwell_seconds
                .unwrap_or(20)
                .saturating_mul(1000),
            confidence_threshold: cfg
                .ocr
                .caption_filter_confidence
                .unwrap_or(0.9)
                .clamp(0.0, 1.0),
        },
        whisper_enabled: cfg.asr.whisper_enabled.unwrap_or(false),
        sherpa_enabled: cfg.asr.sherpa_enabled.unwrap_or(true),
        sherpa_language: cfg.asr.sherpa_language.clone(),
        ocr_window_sherpa_enabled: cfg.asr.ocr_window_sherpa_enabled.unwrap_or(false),
        ocr_window_padding_ms: cfg.asr.ocr_window_padding_ms.unwrap_or(300),
        progress_tx,
        tts_enabled: cfg.tts.enabled,
        tts_voice: cfg.tts.voice,
        tts_threads: cfg.tts.threads,
        mux_enabled: cfg.muxing.enabled,
        mkvmerge_path: cfg.muxing.mkvmerge_path.as_deref().map(PathBuf::from),
        only_mkv_in_output: cfg.muxing.only_mkv_in_output,
        mix: cfg.mix.to_mix_config(),
        force_ocr: cfg.stages.force_ocr,
        force_asr: cfg.stages.force_asr,
        force_vlm: cfg.stages.force_vlm,
        force_tts: cfg.stages.force_tts,
        force_mux: cfg.stages.force_mux,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--input" | "-i" if i + 1 < args.len() => {
                input_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--output" | "-o" if i + 1 < args.len() => {
                output_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--genre" | "-g" if i + 1 < args.len() => {
                genre_id = args[i + 1].clone();
                i += 2;
            }
            "--backend" | "-b" if i + 1 < args.len() => {
                opts.backend = parse_backend_kind(&args[i + 1]);
                i += 2;
            }
            "--model" | "--ollama-model" if i + 1 < args.len() => {
                opts.model = Some(args[i + 1].clone());
                i += 2;
            }
            "--api-base" if i + 1 < args.len() => {
                opts.api_base = Some(args[i + 1].clone());
                i += 2;
            }
            "--rate-limit-ms" if i + 1 < args.len() => {
                if let Ok(ms) = args[i + 1].parse::<u64>() {
                    opts.rate_limit_ms = ms;
                }
                i += 2;
            }
            "--subtitle-roi" if i + 1 < args.len() => {
                opts.roi_cfg.subtitle_roi =
                    NormalizedRoi::parse(&args[i + 1]).ok_or_else(|| {
                        anyhow::anyhow!("Invalid --subtitle-roi (expected y_min,y_max,x_min,x_max)")
                    })?;
                i += 2;
            }
            "--caption-roi" if i + 1 < args.len() => {
                opts.roi_cfg.caption_roi = NormalizedRoi::parse(&args[i + 1]).ok_or_else(|| {
                    anyhow::anyhow!("Invalid --caption-roi (expected y_min,y_max,x_min,x_max)")
                })?;
                i += 2;
            }
            "--ocr-window-sherpa" => {
                opts.ocr_window_sherpa_enabled = true;
                i += 1;
            }
            "--no-ocr-window-sherpa" => {
                opts.ocr_window_sherpa_enabled = false;
                i += 1;
            }
            "--ocr-window-padding-ms" if i + 1 < args.len() => {
                opts.ocr_window_padding_ms = args[i + 1].parse().map_err(|_| {
                    anyhow::anyhow!("Invalid --ocr-window-padding-ms (expected milliseconds)")
                })?;
                i += 2;
            }
            "--ocr-window-padding-ms" => {
                anyhow::bail!("Missing value for --ocr-window-padding-ms");
            }
            "--no-tts" => {
                opts.tts_enabled = false;
                i += 1;
            }
            "--no-mux" => {
                opts.mux_enabled = false;
                i += 1;
            }
            "--fallback" => {
                opts.backend = BackendKind::Fallback;
                i += 1;
            }
            _ => i += 1,
        }
    }

    if opts.ocr_window_sherpa_enabled && !opts.sherpa_enabled {
        anyhow::bail!("[asr].ocr_window_sherpa_enabled requires [asr].sherpa_enabled = true");
    }

    let input = input_path.ok_or_else(|| {
        anyhow::anyhow!("Missing --input <video_or_dir> (or set [paths].input in config.toml)")
    })?;
    let mut videos = Vec::new();
    if input.is_dir() {
        for entry in std::fs::read_dir(&input)? {
            let path = entry?.path();
            if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| matches!(e.to_ascii_lowercase().as_str(), "mp4" | "mkv" | "mov"))
            {
                videos.push(path);
            }
        }
        videos.sort();
    } else {
        videos.push(input);
    }

    let genre = load_genre_profile(&genre_id)?;
    let graph = DirectedRelationshipGraph::from_genre_profile(&genre)?;
    let total_videos = videos.len();
    for (index, video) in videos.into_iter().enumerate() {
        report_pipeline_progress(
            &opts,
            "Video",
            index,
            total_videos,
            video.display().to_string(),
        );
        let (out_path, cues) =
            process_video_pipeline(&video, &output_dir, &genre, &graph, &opts).await?;
        tracing::info!(
            "Processed {} -> {} cues | Output: {}",
            video.display(),
            cues.len(),
            out_path.display()
        );
        report_pipeline_progress(
            &opts,
            "Video",
            index + 1,
            total_videos,
            format!("Hoàn tất {}", video.display()),
        );
    }
    Ok(())
}

fn load_genre_profile(genre_id: &str) -> anyhow::Result<GenreProfile> {
    let disk_path = Path::new("genres").join(format!("{}.toml", genre_id));
    if disk_path.exists() {
        return GenreProfile::from_file(&disk_path);
    }
    let embedded_name = format!("{}.toml", genre_id);
    if let Some(file) = EmbeddedGenreCartridges::get(&embedded_name) {
        let text = std::str::from_utf8(&file.data)?;
        return GenreProfile::from_toml_str(text);
    }
    anyhow::bail!("Genre cartridge '{}' not found", genre_id)
}

fn source_language_speaker_names(
    cues: &[FinalSubtitleCue],
    genre: &GenreProfile,
) -> HashMap<usize, String> {
    cues.iter()
        .filter(|cue| cue.vtt_settings.as_deref() != Some("line:20%"))
        .filter(|cue| {
            !matches!(
                cue.speaker_id.trim().to_ascii_lowercase().as_str(),
                "" | "unknown" | "s_unknown"
            )
        })
        .map(|cue| {
            let mut source_names = genre
                .glossary
                .iter()
                .filter_map(|(source, translated)| {
                    translated
                        .trim()
                        .eq_ignore_ascii_case(cue.speaker_id.trim())
                        .then_some(source.as_str())
                })
                .collect::<Vec<_>>();
            source_names.sort_by_key(|name| (name.chars().count(), name.to_string()));
            let source_name = source_names
                .first()
                .copied()
                .unwrap_or(cue.speaker_id.trim());
            (cue.id, source_name.to_string())
        })
        .collect()
}

#[cfg(test)]
mod speaker_label_tests {
    use super::*;

    #[test]
    fn source_language_labels_use_glossary_names_and_skip_unknown_or_caption_cues() {
        let genre = GenreProfile::from_toml_str(
            r#"
[meta]
genre_id = "test"
display_name = "Test"
style_guide = "Modern dialogue"

[glossary]
"郑屿" = "Trịnh Vũ"
"许安然" = "Hứa An Nhiên"
"#,
        )
        .unwrap();
        let cues = vec![
            FinalSubtitleCue {
                id: 1,
                start_ms: 1000,
                end_ms: 2000,
                speaker_id: "Trịnh Vũ".into(),
                listener_id: "Hứa An Nhiên".into(),
                origin_text: "你好".into(),
                vi_text: "Chào em.".into(),
                vtt_settings: Some("line:90%".into()),
                cps: 5.0,
                speech_mode: Some("directdialogue".into()),
            },
            FinalSubtitleCue {
                id: 2,
                start_ms: 2100,
                end_ms: 3000,
                speaker_id: "UNKNOWN".into(),
                listener_id: "UNKNOWN".into(),
                origin_text: "不知道".into(),
                vi_text: "Không biết.".into(),
                vtt_settings: Some("line:90%".into()),
                cps: 5.0,
                speech_mode: Some("directdialogue".into()),
            },
            FinalSubtitleCue {
                id: 3,
                start_ms: 3100,
                end_ms: 4000,
                speaker_id: "Hứa An Nhiên".into(),
                listener_id: "UNKNOWN".into(),
                origin_text: "〈许安然女主〉".into(),
                vi_text: "〈Hứa An Nhiên – Nữ chính〉".into(),
                vtt_settings: Some("line:20%".into()),
                cps: 5.0,
                speech_mode: Some("narratorsystem".into()),
            },
        ];

        assert_eq!(
            source_language_speaker_names(&cues, &genre),
            HashMap::from([(1, "郑屿".to_string())])
        );
    }
}

fn build_vlm_backend(
    opts: &PipelineOptions,
    genre: &GenreProfile,
) -> anyhow::Result<(Box<dyn VlmBackend>, String, bool)> {
    let dotenv = load_dotenv_map();
    let gemini_keys = collect_gemini_keys(&dotenv);
    let openai_key = get_secret(&dotenv, "OPENAI_API_KEY");

    let resolved = match opts.backend {
        BackendKind::Auto => {
            if !gemini_keys.is_empty() {
                BackendKind::Gemini
            } else if openai_key.is_some() {
                BackendKind::OpenAi
            } else {
                BackendKind::Ollama
            }
        }
        other => other,
    };

    match resolved {
        BackendKind::Gemini => {
            if gemini_keys.is_empty() {
                anyhow::bail!("No GEMINI_API_KEY* found in environment, .env, or .key.env");
            }
            tracing::info!(
                "Loaded {} Gemini API key(s) for rotation",
                gemini_keys.len()
            );
            let model = opts
                .model
                .clone()
                .or_else(|| get_secret(&dotenv, "GEMINI_MODEL"))
                .unwrap_or_else(|| "gemini-3.5-flash-lite".to_string());
            Ok((
                Box::new(GeminiVlmBackend::new_with_keys(
                    gemini_keys,
                    model.clone(),
                    opts.rate_limit_ms,
                )),
                model,
                true,
            ))
        }
        BackendKind::OpenAi => {
            let key = openai_key.ok_or_else(|| {
                anyhow::anyhow!("OPENAI_API_KEY not found in environment or .env")
            })?;
            let endpoint = opts
                .api_base
                .clone()
                .or_else(|| get_secret(&dotenv, "OPENAI_API_BASE"))
                .unwrap_or_else(|| "https://api.openai.com/v1".to_string());
            let model = opts
                .model
                .clone()
                .or_else(|| get_secret(&dotenv, "OPENAI_MODEL"))
                .unwrap_or_else(|| "gpt-4o-mini".to_string());
            Ok((
                Box::new(OpenAiCompatibleBackend::new(
                    endpoint,
                    key,
                    model.clone(),
                    opts.rate_limit_ms,
                )),
                model,
                true,
            ))
        }
        BackendKind::Ollama | BackendKind::Auto => {
            let model = opts
                .model
                .clone()
                .unwrap_or_else(|| "qwen2.5vl:3b".to_string());
            Ok((
                Box::new(OllamaVlmBackend::new("http://127.0.0.1:11434", &model)),
                model,
                false,
            ))
        }
        BackendKind::Fallback => Ok((
            Box::new(GlossaryFallbackBackend::new(genre.clone())),
            "glossary-fallback".to_string(),
            false,
        )),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "The helper receives separate filter inputs and its progress callback"
)]
async fn classify_recurrent_ocr_cues<F>(
    backend: &dyn VlmBackend,
    video_path: &Path,
    ocr_cues: &[RawSubtitleCue],
    asr_cues: &[RawSubtitleCue],
    report_path: &Path,
    options: CaptionFilterOptions,
    force_review: bool,
    mut on_progress: F,
) -> anyhow::Result<(Vec<RawSubtitleCue>, CaptionFilterReport)>
where
    F: FnMut(usize, usize),
{
    let candidates = if options.enabled {
        find_recurrent_caption_candidates(
            ocr_cues,
            RecurrenceSettings {
                min_occurrences: options.min_occurrences,
                min_separation_ms: options.min_separation_ms,
                long_dwell_ms: options.long_dwell_ms,
            },
        )
    } else {
        Vec::new()
    };
    let total_candidates = candidates.len().max(1);
    on_progress(0, total_candidates);
    let signature_payload = serde_json::to_vec(&(
        &candidates,
        asr_cues,
        backend.name(),
        options.enabled,
        options.min_occurrences,
        options.min_separation_ms,
        options.long_dwell_ms,
        options.confidence_threshold,
    ))?;
    let mut hasher = DefaultHasher::new();
    signature_payload.hash(&mut hasher);
    let signature = hasher.finish();

    if !force_review
        && let Ok(contents) = std::fs::read_to_string(report_path)
        && let Ok(cached) = serde_json::from_str::<CaptionFilterReport>(&contents)
        && cached.version == 3
        && cached.signature == signature
    {
        let filtered = apply_caption_filter_report(ocr_cues, &cached);
        on_progress(total_candidates, total_candidates);
        return Ok((filtered, cached));
    }

    let cue_by_id: HashMap<usize, &RawSubtitleCue> =
        ocr_cues.iter().map(|cue| (cue.id, cue)).collect();
    let mut reviews = Vec::with_capacity(candidates.len());
    let mut removed_cue_ids = Vec::new();
    let mut edits = HashMap::<usize, String>::new();

    for (candidate_index, candidate) in candidates.into_iter().enumerate() {
        let candidate_cues: Vec<&RawSubtitleCue> = candidate
            .cue_ids
            .iter()
            .filter_map(|id| cue_by_id.get(id).copied())
            .collect();
        let overlapping_asr: Vec<&RawSubtitleCue> = asr_cues
            .iter()
            .filter(|asr| {
                candidate_cues
                    .iter()
                    .any(|ocr| overlap_ms(ocr.start_ms, ocr.end_ms, asr.start_ms, asr.end_ms) > 0)
            })
            .collect();
        let mut review = CaptionCandidateReview {
            text: candidate.text.clone(),
            cue_ids: candidate.cue_ids.clone(),
            occurrences: candidate.occurrences,
            regions: candidate.regions.clone(),
            classification: "uncertain".to_string(),
            confidence: 0.0,
            rationale: "No visual classification was available; kept conservatively.".to_string(),
            suppressed_lines: Vec::new(),
            affected_cue_ids: Vec::new(),
        };

        if backend.name() != "glossary-fallback" {
            let frames = candidate_sample_times(&candidate_cues)
                .into_iter()
                .filter_map(|ts| extract_keyframe(video_path, ts).ok())
                .collect::<Vec<_>>();
            if !frames.is_empty() {
                let frames = make_caption_contact_sheet(&frames)
                    .map(|frame| vec![frame])
                    .unwrap_or_else(|| frames.into_iter().take(1).collect());
                let evidence = serde_json::json!({
                    "candidate_text": candidate.text,
                    "occurrence_count": candidate.occurrences,
                    "first_start_ms": candidate.first_start_ms,
                    "last_end_ms": candidate.last_end_ms,
                    "ocr_regions": candidate.regions,
                    "candidate_ocr_lines": candidate_cues.iter()
                        .flat_map(|cue| cue.raw_text.lines().map(str::trim))
                        .filter(|line| !line.is_empty())
                        .collect::<Vec<_>>(),
                    "overlapping_asr_text": overlapping_asr.iter().map(|cue| {
                        serde_json::json!({"start_ms": cue.start_ms, "end_ms": cue.end_ms, "text": cue.raw_text})
                    }).collect::<Vec<_>>(),
                });
                let prompt = format!(
                    "Classify the repeated OCR text in the supplied video frames. It may move across the screen, overlap dialogue subtitles, or be part of the filmed scene. Do not infer from repetition alone. A persistent non-diegetic channel/platform watermark, creator credit, or UI overlay is `persistent_overlay`; text physically belonging to a sign, object, character label, or story card is `in_scene_text`; spoken subtitle content is `dialogue`; otherwise use `uncertain`. ASR text is supporting evidence only, not a rule. Return one JSON object only: {{\"classification\":\"persistent_overlay|in_scene_text|dialogue|uncertain\",\"confidence\":0.0,\"rationale\":\"short reason\",\"suppress_lines\":[\"exact complete OCR lines from candidate_ocr_lines that are definitely the overlay; otherwise empty\"]}}. Never return a line that is not copied exactly from candidate_ocr_lines. Evidence: {evidence}"
                );
                match backend.translate_json(prompt, frames).await {
                    Ok(raw) => {
                        if let Some(response) = parse_caption_agent_response(&raw) {
                            review.classification = response.classification.to_lowercase();
                            review.confidence = response.confidence.clamp(0.0, 1.0);
                            review.rationale = response.rationale;
                            if review.classification == "persistent_overlay"
                                && review.confidence >= options.confidence_threshold
                            {
                                for line in response.suppress_lines {
                                    if let Some(source_line) = candidate_cues
                                        .iter()
                                        .flat_map(|cue| cue.raw_text.lines().map(str::trim))
                                        .find(|source| {
                                            normalize_caption_line(source)
                                                == normalize_caption_line(&line)
                                        })
                                        && !review.suppressed_lines.iter().any(|known| {
                                            normalize_caption_line(known)
                                                == normalize_caption_line(source_line)
                                        })
                                    {
                                        review.suppressed_lines.push(source_line.to_string());
                                    }
                                }
                            }
                        } else {
                            review.rationale =
                                "The visual classifier returned an invalid response; kept conservatively."
                                    .to_string();
                            tracing::warn!(
                                "Caption classifier returned invalid JSON for candidate {:?}",
                                candidate.text
                            );
                        }
                    }
                    Err(error) => {
                        review.rationale =
                            format!("Visual classifier failed; kept conservatively: {error:#}");
                        tracing::warn!(
                            "Caption classifier failed for candidate {:?}: {error:#}",
                            candidate.text
                        );
                    }
                }
            } else {
                review.rationale =
                    "Could not extract context frames; kept conservatively.".to_string();
            }
        }

        if !review.suppressed_lines.is_empty() {
            for cue in &candidate_cues {
                let mut kept_lines = Vec::new();
                let mut changed = false;
                let current_text = edits.get(&cue.id).unwrap_or(&cue.raw_text);
                for line in current_text.lines() {
                    let should_suppress = review.suppressed_lines.iter().any(|suppressed| {
                        normalize_caption_line(line.trim()) == normalize_caption_line(suppressed)
                    });
                    let corroborated_as_speech = should_suppress
                        && overlapping_asr.iter().any(|asr| {
                            overlap_ms(cue.start_ms, cue.end_ms, asr.start_ms, asr.end_ms) > 0
                                && text_overlap_ratio(line.trim(), &asr.raw_text) >= 0.5
                        });
                    if should_suppress && !corroborated_as_speech {
                        changed = true;
                    } else {
                        kept_lines.push(line);
                    }
                }
                if changed {
                    review.affected_cue_ids.push(cue.id);
                    if kept_lines.is_empty() {
                        removed_cue_ids.push(cue.id);
                    } else {
                        edits.insert(cue.id, kept_lines.join("\n"));
                    }
                }
            }
        }
        reviews.push(review);
        on_progress(candidate_index + 1, total_candidates);
    }
    if reviews.is_empty() {
        on_progress(1, 1);
    }

    removed_cue_ids.sort_unstable();
    removed_cue_ids.dedup();
    let report = CaptionFilterReport {
        version: 3,
        signature,
        candidates: reviews,
        removed_cue_ids,
        edits: edits
            .into_iter()
            .map(|(cue_id, raw_text)| CaptionCueEdit { cue_id, raw_text })
            .collect(),
    };
    let filtered = apply_caption_filter_report(ocr_cues, &report);
    Ok((filtered, report))
}

fn find_recurrent_caption_candidates(
    ocr_cues: &[RawSubtitleCue],
    settings: RecurrenceSettings,
) -> Vec<core_perception::ocr::caption_filter::RecurrentTextCandidate> {
    let captions = ocr_cues
        .iter()
        .filter(|cue| cue.vtt_settings.as_deref() == Some("line:20%"))
        .cloned()
        .collect::<Vec<_>>();
    find_recurrent_text_candidates(&captions, settings)
}

fn normalize_caption_line(text: &str) -> String {
    text.chars()
        .filter(|ch| ch.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn apply_caption_filter_report(
    cues: &[RawSubtitleCue],
    report: &CaptionFilterReport,
) -> Vec<RawSubtitleCue> {
    cues.iter()
        .filter(|cue| !report.removed_cue_ids.contains(&cue.id))
        .cloned()
        .map(|mut cue| {
            if let Some(edit) = report.edits.iter().find(|edit| edit.cue_id == cue.id) {
                cue.raw_text.clone_from(&edit.raw_text);
            }
            cue
        })
        .collect()
}

#[cfg(test)]
mod caption_filter_tests {
    use super::*;
    use core_types::SpeechMode;

    fn cue(id: usize, start_ms: u64, text: &str, position: &str) -> RawSubtitleCue {
        RawSubtitleCue {
            id,
            start_ms,
            end_ms: start_ms + 500,
            raw_text: text.to_string(),
            asr_evidence: None,
            vtt_settings: Some(position.to_string()),
            active_face_id: None,
            is_monologue: false,
            is_crowd_chorus: false,
            speech_mode: SpeechMode::DirectDialogue,
            reverb_score: 0.0,
        }
    }

    #[test]
    fn watermark_candidates_only_include_caption_track_not_dialogue_subtitles() {
        let cues = vec![
            cue(1, 1_000, "Repeated dialogue", "line:90%"),
            cue(2, 15_000, "Repeated dialogue", "line:90%"),
            cue(3, 1_000, "Channel logo", "line:20%"),
            cue(4, 15_000, "Channel logo", "line:20%"),
        ];
        let candidates = find_recurrent_caption_candidates(
            &cues,
            RecurrenceSettings {
                min_occurrences: 2,
                min_separation_ms: 8_000,
                long_dwell_ms: 20_000,
            },
        );

        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].text, "Channel logo");
        assert_eq!(candidates[0].cue_ids, vec![3, 4]);
    }

    #[test]
    fn caption_filter_edits_only_matching_line_and_keeps_cue_timing() {
        let cue = RawSubtitleCue {
            id: 17,
            start_ms: 1_200,
            end_ms: 2_800,
            raw_text: "Creator@Channel\n嗯".to_string(),
            asr_evidence: None,
            vtt_settings: Some("line:20%".to_string()),
            active_face_id: None,
            is_monologue: false,
            is_crowd_chorus: false,
            speech_mode: SpeechMode::DirectDialogue,
            reverb_score: 0.0,
        };
        let report = CaptionFilterReport {
            version: 3,
            signature: 0,
            candidates: Vec::new(),
            removed_cue_ids: Vec::new(),
            edits: vec![CaptionCueEdit {
                cue_id: 17,
                raw_text: "嗯".to_string(),
            }],
        };

        let filtered = apply_caption_filter_report(&[cue], &report);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].raw_text, "嗯");
        assert_eq!(filtered[0].start_ms, 1_200);
        assert_eq!(filtered[0].end_ms, 2_800);
    }
}

fn candidate_sample_times(cues: &[&RawSubtitleCue]) -> Vec<u64> {
    let mut sorted = cues.to_vec();
    sorted.sort_by_key(|cue| cue.start_ms);
    let mut times = Vec::new();
    if let Some(first) = sorted.first() {
        times.push(first.start_ms + first.end_ms.saturating_sub(first.start_ms) / 2);
    }
    if sorted.len() > 2 {
        let middle = sorted[sorted.len() / 2];
        times.push(middle.start_ms + middle.end_ms.saturating_sub(middle.start_ms) / 2);
    }
    if let Some(last) = sorted.last()
        && sorted.len() > 1
    {
        times.push(last.start_ms + last.end_ms.saturating_sub(last.start_ms) / 2);
    }
    if sorted.len() == 1 {
        let cue = sorted[0];
        if cue.end_ms.saturating_sub(cue.start_ms) >= 3_000 {
            times.push(cue.start_ms + cue.end_ms.saturating_sub(cue.start_ms) / 4);
            times.push(cue.start_ms + cue.end_ms.saturating_sub(cue.start_ms) * 3 / 4);
        }
    }
    times.sort_unstable();
    times.dedup();
    times.into_iter().take(3).collect()
}

fn make_caption_contact_sheet(frames: &[SharedFrame]) -> Option<SharedFrame> {
    let first = frames.first()?;
    let width = first.width;
    let frame_height = first.height;
    let mut sheet = image::RgbImage::new(width, frame_height.saturating_mul(frames.len() as u32));
    for (index, frame) in frames.iter().enumerate() {
        let decoded = image::load_from_memory(&frame.jpeg_bytes).ok()?.to_rgb8();
        if decoded.width() != width || decoded.height() != frame_height {
            return None;
        }
        image::GenericImage::copy_from(
            &mut sheet,
            &decoded,
            0,
            frame_height.saturating_mul(index as u32),
        )
        .ok()?;
    }
    let mut encoded = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(sheet)
        .write_to(&mut encoded, image::ImageFormat::Jpeg)
        .ok()?;
    Some(SharedFrame {
        timestamp_ms: first.timestamp_ms,
        width,
        height: frame_height.saturating_mul(frames.len() as u32),
        jpeg_bytes: Arc::from(encoded.into_inner()),
    })
}

fn parse_caption_agent_response(raw: &str) -> Option<CaptionAgentResponse> {
    if let Ok(response) = serde_json::from_str(raw.trim()) {
        return Some(response);
    }
    let start = raw.find('{')?;
    let end = raw.rfind('}')?;
    serde_json::from_str(&raw[start..=end]).ok()
}

fn text_overlap_ratio(left: &str, right: &str) -> f32 {
    let normalize = |text: &str| {
        text.chars()
            .filter(|ch| ch.is_alphanumeric() || ('\u{4E00}'..='\u{9FFF}').contains(ch))
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    let left = normalize(left);
    let right = normalize(right);
    if left.is_empty() || right.is_empty() {
        return 0.0;
    }
    if left.contains(&right) || right.contains(&left) {
        return 1.0;
    }
    let left_chars: Vec<char> = left.chars().collect();
    let right_chars: Vec<char> = right.chars().collect();
    let common = left_chars
        .iter()
        .filter(|ch| right_chars.contains(ch))
        .count();
    common as f32 / left_chars.len().min(right_chars.len()) as f32
}

fn overlap_ms(a_start: u64, a_end: u64, b_start: u64, b_end: u64) -> u64 {
    a_end.min(b_end).saturating_sub(a_start.max(b_start))
}

fn file_is_current(input: &Path, output: &Path) -> bool {
    let Ok(input_meta) = input.metadata() else {
        return false;
    };
    let Ok(output_meta) = output.metadata() else {
        return false;
    };
    output_meta.len() > 0 && input_meta.modified().ok() <= output_meta.modified().ok()
}

fn overlapping_asr_texts(cue: &RawSubtitleCue, asr: &[RawSubtitleCue]) -> Vec<String> {
    let mut matches: Vec<(u64, String)> = asr
        .iter()
        .filter_map(|evidence| {
            let overlap = overlap_ms(cue.start_ms, cue.end_ms, evidence.start_ms, evidence.end_ms);
            (overlap > 0).then(|| (overlap, evidence.raw_text.clone()))
        })
        .collect();
    matches.sort_by_key(|item| std::cmp::Reverse(item.0));
    matches.into_iter().take(3).map(|(_, text)| text).collect()
}

fn attach_asr_evidence(
    cues: &mut [RawSubtitleCue],
    whisper: &[RawSubtitleCue],
    sherpa: &[RawSubtitleCue],
) {
    for cue in cues {
        let whisper_text = overlapping_asr_texts(cue, whisper);
        let sherpa_text = overlapping_asr_texts(cue, sherpa);
        if !whisper_text.is_empty() || !sherpa_text.is_empty() {
            cue.asr_evidence = Some(AsrEvidence {
                whisper: whisper_text,
                sherpa: sherpa_text,
            });
        }
    }
}

fn build_asr_ocr_crosscheck(
    ocr: &[RawSubtitleCue],
    whisper: &[RawSubtitleCue],
    sherpa: &[RawSubtitleCue],
    sherpa_ocr_windows: &[SherpaWindowResult],
) -> Vec<serde_json::Value> {
    ocr.iter()
        .map(|cue| {
            let best = |asr: &[RawSubtitleCue]| {
                asr.iter()
                    .filter_map(|candidate| {
                        let overlap = overlap_ms(
                            cue.start_ms,
                            cue.end_ms,
                            candidate.start_ms,
                            candidate.end_ms,
                        );
                        (overlap > 0).then_some((overlap, candidate))
                    })
                    .max_by_key(|(overlap, _)| *overlap)
                    .map(|(overlap, candidate)| {
                        serde_json::json!({
                            "text": candidate.raw_text,
                            "overlap_ms": overlap,
                            "text_overlap_ratio": text_overlap_ratio(&cue.raw_text, &candidate.raw_text),
                        })
                    })
            };
            let window_evidence: Vec<serde_json::Value> = sherpa_ocr_windows
                .iter()
                .filter(|result| result.window.cue_ids.contains(&cue.id))
                .map(|result| {
                    let spans: Vec<serde_json::Value> = result
                        .cues
                        .iter()
                        .filter_map(|candidate| {
                            let overlap = overlap_ms(
                                cue.start_ms,
                                cue.end_ms,
                                candidate.start_ms,
                                candidate.end_ms,
                            );
                            (overlap > 0).then(|| {
                                serde_json::json!({
                                    "text": candidate.raw_text,
                                    "start_ms": candidate.start_ms,
                                    "end_ms": candidate.end_ms,
                                    "overlap_ms": overlap,
                                    "text_overlap_ratio": text_overlap_ratio(
                                        &cue.raw_text,
                                        &candidate.raw_text,
                                    ),
                                })
                            })
                        })
                        .collect();
                    serde_json::json!({
                        "window_start_ms": result.window.start_ms,
                        "window_end_ms": result.window.end_ms,
                        "asr_spans_overlapping_cue": spans,
                    })
                })
                .collect();
            serde_json::json!({
                "ocr_cue_id": cue.id,
                "start_ms": cue.start_ms,
                "end_ms": cue.end_ms,
                "ocr_text": cue.raw_text,
                "whisper": best(whisper),
                "sherpa": best(sherpa),
                "sherpa_ocr_window": window_evidence,
            })
        })
        .collect()
}

fn sherpa_ocr_window_cache_path(
    asr_dir: &Path,
    wav_path: &Path,
    ocr_cues: &[RawSubtitleCue],
    language: Option<&str>,
    padding_ms: u64,
) -> anyhow::Result<PathBuf> {
    let dialogue_cues: Vec<(usize, u64, u64, &str)> = ocr_cues
        .iter()
        .filter(|cue| cue.vtt_settings.as_deref() == Some("line:90%"))
        .map(|cue| (cue.id, cue.start_ms, cue.end_ms, cue.raw_text.as_str()))
        .collect();
    let metadata = wav_path.metadata()?;
    let modified_ns = metadata
        .modified()?
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let cache_signature = serde_json::to_vec(&(
        1_u32,
        metadata.len(),
        modified_ns,
        language,
        padding_ms,
        dialogue_cues,
    ))?;
    let mut hasher = DefaultHasher::new();
    cache_signature.hash(&mut hasher);
    let language_key = language
        .unwrap_or("auto")
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' })
        .collect::<String>();
    Ok(asr_dir.join(format!(
        "sherpa_ocr_window_{language_key}_{:016x}.json",
        hasher.finish()
    )))
}

async fn process_video_pipeline(
    video_path: &Path,
    output_dir: &Path,
    genre: &GenreProfile,
    graph: &DirectedRelationshipGraph,
    opts: &PipelineOptions,
) -> anyhow::Result<(PathBuf, Vec<FinalSubtitleCue>)> {
    std::fs::create_dir_all(output_dir)?;
    let stem = video_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("video");
    let input_parent = video_path.parent().unwrap_or_else(|| Path::new("."));
    let tmp_dir = input_parent.join(format!(".tmp_{}", stem));
    let asr_dir = tmp_dir.join("ASR");
    let ocr_dir = tmp_dir.join("OCR");
    let vlm_dir = tmp_dir.join("VLM");
    std::fs::create_dir_all(&asr_dir)?;
    std::fs::create_dir_all(&ocr_dir)?;
    std::fs::create_dir_all(&vlm_dir)?;

    report_pipeline_loading(opts, "Chuẩn bị video", video_path.display().to_string());
    let duration_ms = probe_duration_ms(video_path)?;
    tracing::info!("Video '{}' duration: {} ms", stem, duration_ms);

    let scene_cuts = detect_scene_cuts(video_path, 0.35).unwrap_or_default();

    let (backend, vlm_model_name, is_cloud) = build_vlm_backend(opts, genre)?;
    let models_dir = Path::new("models");
    let wav_path = asr_dir.join(format!("{}.vocal-clean.16k.wav", stem));
    if opts.whisper_enabled || opts.sherpa_enabled {
        let (vocals_path, _) = ensure_audio_stems_with_progress(
            video_path,
            &tmp_dir,
            None,
            opts.tts_threads,
            false,
            |current, total| {
                report_pipeline_progress_with_unit(
                    opts,
                    "Tách vocal MDX",
                    current,
                    total,
                    "chunk",
                    format!("Chunk {current}/{total}"),
                );
            },
        )?;
        let denoised_vocals_path = asr_dir.join("vocals_clean.wav");
        denoise_vocals(
            &vocals_path,
            &denoised_vocals_path,
            &models_dir.join("Denoise"),
        )?;
        if !file_is_current(&denoised_vocals_path, &wav_path) {
            extract_audio_16khz_mono(&denoised_vocals_path, &wav_path)?;
        }
    }
    report_pipeline_progress(opts, "Chuẩn bị video", 1, 1, "Đã sẵn sàng media và vocal");
    let whisper_model = models_dir.join("ASR").join("ggml-small.bin");
    let sherpa_model_dir = models_dir.join("ASR");
    let ocr_model_dir = models_dir.join("OCR");
    let orchestrator = VramOrchestrator::new(false);

    let whisper_cache = asr_dir.join("whisper_vocal_clean_cues.json");
    let sherpa_language_key = opts
        .sherpa_language
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or("auto")
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' })
        .collect::<String>();
    let sherpa_cache = asr_dir.join(format!(
        "sherpa_{sherpa_language_key}_vocal_clean_cues.json"
    ));
    let ocr_cache = ocr_dir.join("ocr_cues.json");
    let merged_cache = tmp_dir.join("merged_cues.json");
    let caption_report_path = ocr_dir.join("caption_filter_report.json");

    report_pipeline_loading(opts, "OCR", "Đọc hoặc trích xuất cue OCR");
    let ocr_cues = if ocr_cache.exists() && !opts.force_ocr {
        let txt = std::fs::read_to_string(&ocr_cache)?;
        let cues: Vec<RawSubtitleCue> = serde_json::from_str(&txt)?;
        report_pipeline_progress_with_unit(
            opts,
            "OCR",
            1,
            1,
            "cue",
            format!("Dùng cache, {} cue OCR", cues.len()),
        );
        cues
    } else {
        let mut reported_progress = false;
        let separated = orchestrator.run_phase1(&ocr_model_dir, |_| {
            tracing::info!(
                "Running native PaddleOCR ONNX ({}, sub={}fps, cap={}fps) on '{}'",
                ocr_model_dir.display(),
                opts.roi_cfg.subtitle_fps,
                opts.roi_cfg.caption_fps,
                video_path.display()
            );
            extract_ocr_separated_with_progress(
                video_path,
                &ocr_model_dir,
                &opts.roi_cfg,
                Some(duration_ms),
                |current, total| {
                    reported_progress = true;
                    report_pipeline_progress_with_unit(
                        opts,
                        "OCR",
                        current,
                        total,
                        "frame",
                        format!("Frame {current}/{total}"),
                    );
                },
            )
        })?;
        std::fs::write(
            ocr_dir.join("subtitles.zh.vtt"),
            export_raw_vtt(&separated.subtitle_cues),
        )?;
        std::fs::write(
            ocr_dir.join("captions.zh.vtt"),
            export_raw_vtt(&separated.caption_cues),
        )?;
        let cues = separated.combined_sorted();
        std::fs::write(&ocr_cache, serde_json::to_string_pretty(&cues)?)?;
        if !reported_progress {
            report_pipeline_progress_with_unit(
                opts,
                "OCR",
                1,
                1,
                "frame",
                format!("Hoàn tất, {} cue OCR", cues.len()),
            );
        }
        cues
    };

    report_pipeline_loading(opts, "Whisper ASR", "Đối chiếu vocal nếu được bật");
    let whisper_cues = if !opts.whisper_enabled {
        tracing::info!(
            "Whisper ASR disabled by [asr].whisper_enabled; keeping OCR timestamps authoritative"
        );
        report_pipeline_progress_with_unit(opts, "Whisper ASR", 1, 1, "đoạn", "Đã tắt");
        Vec::new()
    } else if whisper_cache.exists() && !opts.force_asr {
        let txt = std::fs::read_to_string(&whisper_cache)?;
        let cues: Vec<RawSubtitleCue> = serde_json::from_str(&txt)?;
        report_pipeline_progress_with_unit(
            opts,
            "Whisper ASR",
            1,
            1,
            "đoạn",
            format!("Dùng cache, {} span", cues.len()),
        );
        cues
    } else {
        let mut reported_progress = false;
        let mut cues = orchestrator.run_phase1(models_dir, |_| {
            tracing::info!(
                "Running native Whisper ASR ({}) on denoised vocal '{}'",
                whisper_model.display(),
                wav_path.display()
            );
            transcribe_wav_with_whisper_with_progress(
                &wav_path,
                &whisper_model,
                "zh",
                |current, total| {
                    reported_progress = true;
                    report_pipeline_progress_with_unit(
                        opts,
                        "Whisper ASR",
                        current,
                        total,
                        "đoạn",
                        format!("Đoạn {current}/{total}"),
                    );
                },
            )
        })?;
        enrich_cues_with_audio_dsp(&wav_path, &mut cues)?;
        std::fs::write(
            asr_dir.join("whisper.vocal-clean.zh.vtt"),
            export_raw_vtt(&cues),
        )?;
        std::fs::write(&whisper_cache, serde_json::to_string_pretty(&cues)?)?;
        if !reported_progress {
            report_pipeline_progress_with_unit(
                opts,
                "Whisper ASR",
                1,
                1,
                "đoạn",
                "Không có đoạn thoại cần nhận dạng",
            );
        }
        cues
    };

    report_pipeline_loading(
        opts,
        "Sherpa theo OCR",
        "Đối chiếu cục bộ các cue thoại OCR",
    );
    let sherpa_ocr_windows = if opts.ocr_window_sherpa_enabled {
        let windows = build_sherpa_ocr_windows(&ocr_cues, duration_ms, opts.ocr_window_padding_ms);
        let cache_path = sherpa_ocr_window_cache_path(
            &asr_dir,
            &wav_path,
            &ocr_cues,
            opts.sherpa_language.as_deref(),
            opts.ocr_window_padding_ms,
        )?;
        let results = if cache_path.exists() && !opts.force_asr {
            let results: Vec<SherpaWindowResult> =
                serde_json::from_slice(&std::fs::read(&cache_path)?)?;
            report_pipeline_progress_with_unit(
                opts,
                "Sherpa theo OCR",
                1,
                1,
                "cửa sổ",
                format!("Dùng cache, {} cửa sổ OCR", results.len()),
            );
            results
        } else {
            tracing::info!(
                "Running OCR-window Sherpa on {} merged dialogue window(s), padding={}ms",
                windows.len(),
                opts.ocr_window_padding_ms
            );
            let mut reported_progress = false;
            let results = transcribe_wav_windows_with_sherpa_with_progress(
                &wav_path,
                &sherpa_model_dir,
                opts.sherpa_language.as_deref(),
                &windows,
                |current, total| {
                    reported_progress = true;
                    report_pipeline_progress_with_unit(
                        opts,
                        "Sherpa theo OCR",
                        current,
                        total,
                        "cửa sổ",
                        format!("Cửa sổ {current}/{total}"),
                    );
                },
            )?;
            if !reported_progress {
                report_pipeline_progress_with_unit(
                    opts,
                    "Sherpa theo OCR",
                    1,
                    1,
                    "cửa sổ",
                    "Không có cửa sổ OCR cần đối chiếu",
                );
            }
            std::fs::write(&cache_path, serde_json::to_vec_pretty(&results)?)?;
            results
        };
        let mut asr_cues = results
            .iter()
            .flat_map(|result: &SherpaWindowResult| result.cues.iter().cloned())
            .collect::<Vec<_>>();
        for (index, cue) in asr_cues.iter_mut().enumerate() {
            cue.id = index + 1;
        }
        std::fs::write(
            asr_dir.join("sherpa_ocr_windowed.vtt"),
            export_raw_vtt(&asr_cues),
        )?;
        std::fs::write(
            asr_dir.join("sherpa_ocr_windows.json"),
            serde_json::to_vec_pretty(&results)?,
        )?;
        results
    } else {
        report_pipeline_progress_with_unit(opts, "Sherpa theo OCR", 1, 1, "cửa sổ", "Đã tắt");
        Vec::new()
    };
    report_pipeline_loading(
        opts,
        "Sherpa VAD",
        "Đối chiếu lượt hai trên các đoạn VAD toàn vocal",
    );
    let sherpa_cues = if opts.sherpa_enabled {
        if sherpa_cache.exists() && !opts.force_asr {
            let txt = std::fs::read_to_string(&sherpa_cache)?;
            let cues: Vec<RawSubtitleCue> = serde_json::from_str(&txt)?;
            report_pipeline_progress_with_unit(
                opts,
                "Sherpa VAD",
                1,
                1,
                "đoạn",
                format!("Dùng cache, {} span", cues.len()),
            );
            cues
        } else {
            let mut reported_progress = false;
            let cues = orchestrator.run_phase1(&sherpa_model_dir, |_| {
                tracing::info!(
                    "Running Sherpa SenseVoice ({}) on denoised vocal '{}'",
                    opts.sherpa_language.as_deref().unwrap_or("auto"),
                    wav_path.display()
                );
                transcribe_wav_with_sherpa_with_progress(
                    &wav_path,
                    &sherpa_model_dir,
                    opts.sherpa_language.as_deref(),
                    |current, total| {
                        reported_progress = true;
                        report_pipeline_progress_with_unit(
                            opts,
                            "Sherpa VAD",
                            current,
                            total,
                            "đoạn",
                            format!("Đoạn {current}/{total}"),
                        );
                    },
                )
            })?;
            std::fs::write(
                asr_dir.join("sherpa.vocal-clean.vtt"),
                export_raw_vtt(&cues),
            )?;
            std::fs::write(&sherpa_cache, serde_json::to_string_pretty(&cues)?)?;
            if !reported_progress {
                report_pipeline_progress_with_unit(
                    opts,
                    "Sherpa VAD",
                    1,
                    1,
                    "đoạn",
                    "Không có đoạn thoại cần nhận dạng",
                );
            }
            cues
        }
    } else {
        report_pipeline_progress_with_unit(opts, "Sherpa VAD", 1, 1, "đoạn", "Đã tắt");
        Vec::new()
    };

    let asr_evidence_cues: Vec<RawSubtitleCue> = whisper_cues
        .iter()
        .chain(sherpa_cues.iter())
        .cloned()
        .collect();
    let crosscheck =
        build_asr_ocr_crosscheck(&ocr_cues, &whisper_cues, &sherpa_cues, &sherpa_ocr_windows);
    std::fs::write(
        asr_dir.join("asr_ocr_crosscheck.json"),
        serde_json::to_string_pretty(&crosscheck)?,
    )?;

    report_pipeline_loading(opts, "Lọc caption", "Phân loại overlay bằng chứng hình ảnh");
    let (filtered_ocr_cues, filter_report) = classify_recurrent_ocr_cues(
        backend.as_ref(),
        video_path,
        &ocr_cues,
        &asr_evidence_cues,
        &caption_report_path,
        opts.caption_filter,
        opts.force_vlm,
        |current, total| {
            report_pipeline_progress_with_unit(
                opts,
                "Lọc caption",
                current,
                total,
                "ứng viên",
                format!("Ứng viên {current}/{total}"),
            );
        },
    )
    .await?;
    let mut filtered_ocr_cues = filtered_ocr_cues;
    attach_asr_evidence(&mut filtered_ocr_cues, &whisper_cues, &sherpa_cues);
    std::fs::write(
        ocr_dir.join("captions.filtered.zh.vtt"),
        export_raw_vtt(&filtered_ocr_cues),
    )?;
    std::fs::write(
        &caption_report_path,
        serde_json::to_string_pretty(&filter_report)?,
    )?;
    tracing::info!(
        "Caption filter reviewed {} recurring candidate(s), suppressed {} OCR cue(s)",
        filter_report.candidates.len(),
        filter_report.removed_cue_ids.len()
    );
    let raw_cues = merge_ocr_and_asr_cues(filtered_ocr_cues, whisper_cues);
    std::fs::write(&merged_cache, serde_json::to_string_pretty(&raw_cues)?)?;
    tracing::info!("Loaded {} merged OCR+ASR cues", raw_cues.len());

    let max_cues = if is_cloud { 16 } else { 8 };
    let mut scenes = chunk_cues_into_scenes_with_limit(&raw_cues, &scene_cuts, 60_000, max_cues);
    for scene in &mut scenes {
        let mid_ms = (scene.start_ms + scene.end_ms) / 2;
        if let Ok(frame) = extract_keyframe(video_path, mid_ms) {
            scene.keyframes.push(frame);
        }
    }

    let mut all_final = Vec::new();
    orchestrator.run_phase2(&vlm_model_name, |_| Ok(()))?;

    let total_scenes = scenes.len().max(1);
    report_pipeline_progress_with_unit(
        opts,
        "Dịch cảnh",
        0,
        total_scenes,
        "cảnh",
        format!("{} cảnh cần xử lý", scenes.len()),
    );
    for (scene_index, scene) in scenes.iter().enumerate() {
        let ckpt_path = vlm_dir.join(format!("scene_{:03}.json", scene.scene_index));
        let signature_path = vlm_dir.join(format!("scene_{:03}.signature", scene.scene_index));
        let prompt_signature = core_vlm::build_scene_prompt(scene, genre, graph, None);
        let signature_bytes = serde_json::to_vec(&(
            &scene.cues,
            backend.name(),
            &vlm_model_name,
            prompt_signature,
        ))?;
        let mut signature_hasher = DefaultHasher::new();
        signature_bytes.hash(&mut signature_hasher);
        let scene_signature = signature_hasher.finish().to_string();
        if ckpt_path.exists()
            && !opts.force_vlm
            && std::fs::read_to_string(&signature_path)
                .is_ok_and(|cached| cached == scene_signature)
            && let Ok(txt) = std::fs::read_to_string(&ckpt_path)
            && let Ok(cached) = serde_json::from_str::<Vec<FinalSubtitleCue>>(&txt)
            && cached.len() == scene.cues.len()
        {
            tracing::info!(
                "[CACHE HIT] Scene {} ({} cues) loaded from checkpoint",
                scene.scene_index,
                cached.len()
            );
            all_final.extend(cached);
            report_pipeline_progress_with_unit(
                opts,
                "Dịch cảnh",
                scene_index + 1,
                total_scenes,
                "cảnh",
                format!("Đã dùng cache cảnh {}", scene.scene_index),
            );
            continue;
        }

        tracing::info!(
            "Translating scene {} ({} cues, {} images) via {} ({})",
            scene.scene_index,
            scene.cues.len(),
            scene.keyframes.len(),
            backend.name(),
            vlm_model_name
        );
        let translated = translate_scene_with_qa(backend.as_ref(), scene, genre, graph, 2).await?;
        std::fs::write(&ckpt_path, serde_json::to_string_pretty(&translated)?)?;
        std::fs::write(&signature_path, scene_signature)?;
        all_final.extend(translated);
        report_pipeline_progress_with_unit(
            opts,
            "Dịch cảnh",
            scene_index + 1,
            total_scenes,
            "cảnh",
            format!("Hoàn tất cảnh {}", scene.scene_index),
        );
    }
    if scenes.is_empty() {
        report_pipeline_progress_with_unit(
            opts,
            "Dịch cảnh",
            1,
            1,
            "cảnh",
            "Không có cảnh cần dịch",
        );
    }

    let tmp_vi_vtt = tmp_dir.join(format!("{}.vi.vtt", stem));
    let tmp_zh_vtt = tmp_dir.join(format!("{}.zh.vtt", stem));
    let mut final_cues = all_final;
    let mut final_zh_cues = raw_cues.clone();

    let tts_dir = tmp_dir.join("TTS");
    let mut align_aac_opt: Option<PathBuf> = None;
    let mut freezes = Vec::new();

    if opts.tts_enabled {
        report_pipeline_loading(opts, "TTS", "Đang tạo hoặc nạp audio lồng tiếng");
        let tts_model_dir = models_dir.join("TTS");
        let align_aac = tts_dir.join("align.aac");
        let freezes_cache = tts_dir.join("freezes.json");
        let alignment_version_cache = tts_dir.join("alignment.version");
        let alignment_cache_current = std::fs::read_to_string(&alignment_version_cache)
            .is_ok_and(|version| tts_alignment_cache_version_matches(&version));
        if align_aac.exists()
            && freezes_cache.exists()
            && alignment_cache_current
            && !opts.force_tts
        {
            tracing::info!(
                "[CACHE HIT] TTS dubbing loaded from {}",
                align_aac.display()
            );
            if let Ok(txt) = std::fs::read_to_string(&freezes_cache)
                && let Ok(cached_freezes) = serde_json::from_str(&txt)
            {
                freezes = cached_freezes;
            }
            final_cues = core_tts::dubbing::shift_vi_cues(&final_cues, &freezes);
            final_zh_cues = core_tts::dubbing::shift_zh_cues(&final_zh_cues, &freezes);
            align_aac_opt = Some(align_aac);
            report_pipeline_progress_with_unit(
                opts,
                "TTS",
                1,
                1,
                "cue",
                "Dùng audio lồng tiếng đã cache",
            );
        } else {
            if !final_cues
                .iter()
                .any(|cue| cue.vtt_settings.as_deref() != Some("line:20%"))
            {
                report_pipeline_progress_with_unit(
                    opts,
                    "TTS",
                    1,
                    1,
                    "cue",
                    "Không có cue thoại cần tổng hợp",
                );
            }
            let dub_out = synthesize_aligned_dub_with_progress(
                &final_cues,
                &final_zh_cues,
                &tts_model_dir,
                &tts_dir,
                &opts.tts_voice,
                opts.tts_threads,
                duration_ms,
                |current, total| {
                    report_pipeline_progress_with_unit(
                        opts,
                        "TTS",
                        current,
                        total,
                        "cue",
                        format!("Cue {current}/{total}"),
                    );
                },
                |current, total| {
                    report_pipeline_progress_with_unit(
                        opts,
                        "TTS AAC",
                        current,
                        total,
                        "chunk",
                        format!("Chunk {current}/{total}"),
                    );
                },
            )?;
            std::fs::write(
                &freezes_cache,
                serde_json::to_string_pretty(&dub_out.freeze_segments)?,
            )?;
            std::fs::write(
                &alignment_version_cache,
                format!("{}\n", core_tts::TTS_ALIGNMENT_POLICY_VERSION),
            )?;
            freezes = dub_out.freeze_segments;
            final_cues = dub_out.shifted_vi_cues;
            final_zh_cues = dub_out.shifted_zh_cues;
            align_aac_opt = Some(dub_out.align_aac_path);
        }
    }

    std::fs::write(&tmp_vi_vtt, export_vi_vtt(&final_cues, 42))?;
    let zh_speaker_names = source_language_speaker_names(&final_cues, genre);
    std::fs::write(
        &tmp_zh_vtt,
        export_raw_vtt_with_speakers(&final_zh_cues, &zh_speaker_names),
    )?;

    if opts.mux_enabled {
        report_pipeline_loading(opts, "Mux", "Đóng gói MKV");
        let output_mkv = output_dir.join(format!("{}.mkv", stem));
        let mux_tmp_dir = tmp_dir.join("Muxing");
        // Chỉ tái dùng .mkv cũ khi nó được mux với đúng cấu hình [mix] hiện tại.
        let mux_stamp = mux_tmp_dir.join("mux_stamp.json");
        // Keep the freeze-aligned source audio as an optional non-default track. The dubbed
        // mix remains the default track and already contains the configured original-vocal gain.
        let keep_original_audio = true;
        if !output_mkv.exists()
            || opts.force_mux
            || !mux_cache_matches(&mux_stamp, &opts.mix, keep_original_audio)
        {
            let stretched_video =
                stretch_video_if_needed(video_path, &freezes, &mux_tmp_dir, stem)?;
            let dubbed_track = build_dub_track(
                video_path,
                &tmp_dir,
                align_aac_opt.as_deref(),
                &freezes,
                opts,
                duration_ms,
            )?;
            let mkvmerge_bin = resolve_mkvmerge(opts.mkvmerge_path.as_deref());
            mux_to_mkv(
                &mkvmerge_bin,
                &output_mkv,
                &stretched_video,
                dubbed_track.as_deref(),
                &tmp_vi_vtt,
                Some(&tmp_zh_vtt),
                keep_original_audio,
            )?;
            write_mux_stamp(&mux_stamp, &opts.mix, keep_original_audio)?;
        } else {
            tracing::info!("[CACHE HIT] Output MKV exists: {}", output_mkv.display());
        }
        if !opts.only_mkv_in_output {
            std::fs::copy(&tmp_vi_vtt, output_dir.join(format!("{}.vi.vtt", stem)))?;
        }
        report_pipeline_progress(opts, "Mux", 1, 1, output_mkv.display().to_string());
        return Ok((output_mkv, final_cues));
    }

    let vtt_out = output_dir.join(format!("{}.vi.vtt", stem));
    std::fs::copy(&tmp_vi_vtt, &vtt_out)?;
    report_pipeline_progress(opts, "Xuất phụ đề", 1, 1, vtt_out.display().to_string());
    Ok((vtt_out, final_cues))
}

/// Build (or reuse) the 3-stream dub mix (`dub + vocals + background`, ducking + limiter) so the
/// muxed `.mkv` carries the mixed track instead of the dry `align.aac`.
/// `duration_ms` is the **original** (pre-freeze) video duration, used together with `freezes`
/// to hard-trim `mix.aac` to exactly the stretched video length — switching audio tracks in the
/// MKV never desyncs.
fn build_dub_track(
    video_path: &Path,
    tmp_dir: &Path,
    align_aac: Option<&Path>,
    freezes: &[core_tts::VideoFreezeSegment],
    opts: &PipelineOptions,
    duration_ms: u64,
) -> anyhow::Result<Option<PathBuf>> {
    let Some(aac) = align_aac.filter(|path| path.exists()) else {
        return Ok(None);
    };

    let audio_dir = tmp_dir.join("Audio");
    let cached = audio_dir.join("mix.aac");
    if cached.exists()
        && !opts.force_mux
        && !opts.force_tts
        && mix_cache_matches(&audio_dir.join("mix_stats.json"), &opts.mix)
    {
        tracing::info!("[MIX] Dùng lại mix 3 luồng: {}", cached.display());
        report_pipeline_progress_with_unit(opts, "Mix", 1, 1, "frame", "Dùng mix đã cache");
        return Ok(Some(cached));
    }

    tracing::info!(
        "[MIX] Phối 3 luồng (dub {:.2} | gốc {:.2} | nền {:.2} | ducking {} @ {:.2})",
        opts.mix.dub_volume,
        opts.mix.original_vocal_volume,
        opts.mix.background_volume,
        opts.mix.ducking,
        opts.mix.duck_volume
    );
    let out = build_dub_mix_with_stage_progress(
        video_path,
        tmp_dir,
        Some(aac),
        freezes,
        None,
        opts.tts_threads,
        &opts.mix,
        false,
        duration_ms,
        |stage, current, total| {
            let (stage_name, unit, detail) = match stage {
                "MDX" => (
                    "Tách vocal MDX",
                    "chunk",
                    format!("Chunk {current}/{total}"),
                ),
                "Mix" => ("Trộn audio", "frame", format!("Frame {current}/{total}")),
                "Mix AAC" => (
                    "Mã hóa mix AAC",
                    "chunk",
                    format!("Chunk {current}/{total}"),
                ),
                _ => return,
            };
            report_pipeline_progress_with_unit(opts, stage_name, current, total, unit, detail);
        },
    )?;
    Ok(Some(out.mix_aac))
}

/// Remember the `[mix]` settings a `.mkv` was muxed with, so later runs can tell when the
/// cached output no longer matches `config.toml`.
const MUX_STAMP_VERSION: u32 = 3;

/// Write the inputs that affect the MKV track layout as well as the mix settings.
///
/// The version forces one rebuild after changing muxing semantics, which prevents an
/// older MKV (possibly containing the original audio track) from being reused forever.
fn write_mux_stamp(path: &Path, mix: &MixConfig, keep_original_audio: bool) -> anyhow::Result<()> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }
    let stamp = serde_json::json!({
        "version": MUX_STAMP_VERSION,
        "mix_version": MIX_RENDER_VERSION,
        "dub_volume": mix.dub_volume,
        "original_vocal_volume": mix.original_vocal_volume,
        "background_volume": mix.background_volume,
        "ducking": mix.ducking,
        "duck_volume": mix.duck_volume,
        "keep_original_audio": keep_original_audio,
    });
    std::fs::write(path, serde_json::to_string_pretty(&stamp)?)?;
    Ok(())
}

#[cfg(test)]
mod mux_stamp_tests {
    use super::{MUX_STAMP_VERSION, MixConfig, write_mux_stamp};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn write_mux_stamp_creates_missing_parent_directory() {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "vision-sub-studio-mux-stamp-{}-{nonce}",
            std::process::id()
        ));
        let stamp_path = root.join("Muxing").join("mux_stamp.json");

        let write_result = write_mux_stamp(&stamp_path, &MixConfig::default(), true);
        let stamp_exists = stamp_path.is_file();
        let stamp_bytes_result = std::fs::read(&stamp_path);
        let cleanup_result = if root.exists() {
            std::fs::remove_dir_all(&root)
        } else {
            Ok(())
        };

        assert!(
            write_result.is_ok(),
            "writing mux stamp failed: {write_result:?}"
        );
        assert!(stamp_exists, "mux stamp was not created");
        let stamp_bytes = stamp_bytes_result.expect("could not read written mux stamp");
        let stamp: serde_json::Value =
            serde_json::from_slice(&stamp_bytes).expect("mux stamp JSON was invalid");
        cleanup_result.expect("could not clean up mux stamp test directory");
        assert_eq!(
            stamp.get("version").and_then(serde_json::Value::as_u64),
            Some(MUX_STAMP_VERSION as u64)
        );
    }
}

/// True when the cached mix was rendered with the same `[mix]` settings as the current run.
fn mix_cache_matches(stats_path: &Path, mix: &MixConfig) -> bool {
    let Ok(text) = std::fs::read_to_string(stats_path) else {
        return false;
    };
    let Ok(stats) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    mix_cache_stats_match(&stats, mix)
}

fn tts_alignment_cache_version_matches(version: &str) -> bool {
    version
        .trim()
        .parse::<u32>()
        .is_ok_and(|version| version == core_tts::TTS_ALIGNMENT_POLICY_VERSION)
}

fn mix_cache_stats_match(stats: &serde_json::Value, mix: &MixConfig) -> bool {
    if stats.get("mix_version").and_then(serde_json::Value::as_u64)
        != Some(MIX_RENDER_VERSION as u64)
    {
        return false;
    }
    let close = |key: &str, want: f32| {
        stats
            .get(key)
            .and_then(|value| value.as_f64())
            .is_some_and(|got| (got as f32 - want).abs() < 1e-4)
    };
    close("dub_volume", mix.dub_volume)
        && close("original_vocal_volume", mix.original_vocal_volume)
        && close("background_volume", mix.background_volume)
        && close("duck_volume", mix.duck_volume)
        && stats.get("ducking").and_then(|value| value.as_bool()) == Some(mix.ducking)
}

/// True when the cached MKV was muxed with the current mix settings and track layout.
fn mux_cache_matches(stamp_path: &Path, mix: &MixConfig, keep_original_audio: bool) -> bool {
    let Ok(text) = std::fs::read_to_string(stamp_path) else {
        return false;
    };
    let Ok(stamp) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
    if stamp.get("version").and_then(serde_json::Value::as_u64) != Some(MUX_STAMP_VERSION as u64)
        || stamp
            .get("keep_original_audio")
            .and_then(serde_json::Value::as_bool)
            != Some(keep_original_audio)
    {
        return false;
    }
    mix_cache_matches(stamp_path, mix)
}

async fn health_check(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ready",
        "backend": if state.use_vulkan { "vulkan" } else { "cuda" },
        "models_dir": state.models_dir
    }))
}

async fn list_available_genres() -> Json<Vec<serde_json::Value>> {
    let mut genres = HashMap::new();
    for file in EmbeddedGenreCartridges::iter() {
        if let Some(asset) = EmbeddedGenreCartridges::get(&file)
            && let Ok(text) = std::str::from_utf8(&asset.data)
            && let Ok(profile) = GenreProfile::from_toml_str(text)
        {
            genres.insert(
                profile.meta.genre_id.clone(),
                serde_json::json!({
                    "genre_id": profile.meta.genre_id,
                    "display_name": profile.meta.display_name,
                    "style_guide": profile.meta.style_guide,
                }),
            );
        }
    }
    Json(genres.into_values().collect())
}

async fn get_last_cues(State(state): State<Arc<AppState>>) -> Json<Vec<FinalSubtitleCue>> {
    let cues = state.last_cues.lock().unwrap().clone();
    Json(cues)
}

async fn upsert_graph_edge(
    State(state): State<Arc<AppState>>,
    Json(edge): Json<DirectedPronounEdge>,
) -> Json<serde_json::Value> {
    let mut graph = state.graph.lock().unwrap();
    graph.set_directed_edge(edge);
    Json(serde_json::json!({ "status": "updated", "edges_count": graph.edges().len() }))
}

async fn start_translation_job(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TranslateJobRequest>,
) -> (StatusCode, Json<TranslateJobResponse>) {
    let genre = match load_genre_profile(&payload.genre_id) {
        Ok(g) => g,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(TranslateJobResponse {
                    status: "error",
                    message: err.to_string(),
                    cues_count: 0,
                    vtt_path: None,
                    srt_path: None,
                }),
            );
        }
    };

    let mut graph = match DirectedRelationshipGraph::from_genre_profile(&genre) {
        Ok(graph) => graph,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(TranslateJobResponse {
                    status: "error",
                    message: err.to_string(),
                    cues_count: 0,
                    vtt_path: None,
                    srt_path: None,
                }),
            );
        }
    };
    let configured_edges = state.graph.lock().unwrap().edges();
    for edge in configured_edges {
        graph.set_directed_edge(edge);
    }
    let out_dir = PathBuf::from(payload.output_dir.as_deref().unwrap_or("output"));
    let opts = PipelineOptions {
        model: payload.ollama_model.clone(),
        ..PipelineOptions::default()
    };
    match process_video_pipeline(
        Path::new(&payload.video_path),
        &out_dir,
        &genre,
        &graph,
        &opts,
    )
    .await
    {
        Ok((vtt, cues)) => {
            let count = cues.len();
            *state.last_cues.lock().unwrap() = cues;
            (
                StatusCode::OK,
                Json(TranslateJobResponse {
                    status: "completed",
                    message: "Translation completed".into(),
                    cues_count: count,
                    vtt_path: Some(vtt.display().to_string()),
                    srt_path: None,
                }),
            )
        }
        Err(err) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            Json(TranslateJobResponse {
                status: "error",
                message: err.to_string(),
                cues_count: 0,
                vtt_path: None,
                srt_path: None,
            }),
        ),
    }
}

async fn serve_embedded_ui(uri: Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    let target_path = if path.is_empty() { "index.html" } else { path };

    match EmbeddedFrontendAssets::get(target_path) {
        Some(content) => {
            let mime = mime_guess::from_path(target_path).first_or_octet_stream();
            ([(header::CONTENT_TYPE, mime.as_ref())], content.data).into_response()
        }
        None => match EmbeddedFrontendAssets::get("index.html") {
            Some(index) => ([(header::CONTENT_TYPE, "text/html")], index.data).into_response(),
            None => (StatusCode::NOT_FOUND, "Missing embedded UI assets").into_response(),
        },
    }
}

#[cfg(test)]
mod asr_evidence_tests {
    use super::*;
    use core_perception::sherpa::SherpaAudioWindow;
    use core_types::SpeechMode;

    fn cue(id: usize, start_ms: u64, text: &str) -> RawSubtitleCue {
        RawSubtitleCue {
            id,
            start_ms,
            end_ms: start_ms + 500,
            raw_text: text.to_string(),
            asr_evidence: None,
            vtt_settings: Some("line:90%".to_string()),
            active_face_id: None,
            is_monologue: false,
            is_crowd_chorus: false,
            speech_mode: SpeechMode::DirectDialogue,
            reverb_score: 0.0,
        }
    }

    #[test]
    fn asr_adds_separate_evidence_without_rewriting_or_merging_ocr_cues() {
        let mut ocr = vec![cue(1, 1_000, "嗯"), cue(2, 2_000, "好")];
        let whisper = vec![cue(1, 1_050, "嗯")];
        let sherpa = vec![cue(1, 1_100, "嗯")];

        attach_asr_evidence(&mut ocr, &whisper, &sherpa);

        assert_eq!(ocr.len(), 2);
        assert_eq!(ocr[0].raw_text, "嗯");
        assert_eq!(ocr[1].raw_text, "好");
        let evidence = ocr[0].asr_evidence.as_ref().unwrap();
        assert_eq!(evidence.whisper, vec!["嗯"]);
        assert_eq!(evidence.sherpa, vec!["嗯"]);
        assert!(ocr[1].asr_evidence.is_none());
    }

    #[test]
    fn whisper_is_disabled_by_default() {
        let opts = PipelineOptions::default();
        assert!(!opts.whisper_enabled);
        assert!(!opts.ocr_window_sherpa_enabled);
    }

    #[test]
    fn crosscheck_maps_ocr_window_sherpa_only_to_its_dialogue_cues() {
        let dialogue = cue(1, 1_000, "你好吗");
        let mut caption = cue(2, 1_000, "Original@Studio");
        caption.vtt_settings = Some("line:20%".to_string());
        let window_results = vec![SherpaWindowResult {
            window: SherpaAudioWindow {
                cue_ids: vec![1],
                start_ms: 700,
                end_ms: 1_800,
            },
            cues: vec![cue(1, 1_000, "你好吗")],
        }];

        let report = build_asr_ocr_crosscheck(
            &[dialogue.clone(), caption.clone()],
            &[],
            &[],
            &window_results,
        );

        assert_eq!(
            report[0]["sherpa_ocr_window"][0]["asr_spans_overlapping_cue"][0]["text"],
            "你好吗"
        );
        assert_eq!(report[1]["sherpa_ocr_window"].as_array().unwrap().len(), 0);
    }
}

#[cfg(test)]
mod mix_cache_tests {
    use super::*;

    fn stats(version: Option<u32>, mix: &MixConfig) -> serde_json::Value {
        let mut stats = serde_json::json!({
            "dub_volume": mix.dub_volume,
            "original_vocal_volume": mix.original_vocal_volume,
            "background_volume": mix.background_volume,
            "duck_volume": mix.duck_volume,
            "ducking": mix.ducking,
        });
        if let Some(version) = version {
            stats["mix_version"] = serde_json::json!(version);
        }
        stats
    }

    #[test]
    fn mix_cache_rejects_stats_written_before_the_timeline_policy_change() {
        let mix = MixConfig::default();
        assert!(!mix_cache_stats_match(&stats(None, &mix), &mix));
        assert!(!mix_cache_stats_match(
            &stats(Some(MIX_RENDER_VERSION - 1), &mix),
            &mix
        ));
        assert!(mix_cache_stats_match(
            &stats(Some(MIX_RENDER_VERSION), &mix),
            &mix
        ));
        let current_tts_version = core_tts::TTS_ALIGNMENT_POLICY_VERSION;
        assert!(!tts_alignment_cache_version_matches(
            &current_tts_version.saturating_sub(1).to_string()
        ));
        assert!(tts_alignment_cache_version_matches(&format!(
            "{current_tts_version}\n"
        )));
        assert!(!tts_alignment_cache_version_matches("invalid"));
    }
}
