//! VisionSub Studio Desktop App: Local Axum Web Server + CLI pipeline runner.

use axum::{
    Json, Router,
    extract::State,
    http::{StatusCode, Uri, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use core_demux::{MixConfig, build_dub_mix};
use core_ingestion::{
    chunk_cues_into_scenes_with_limit, detect_scene_cuts, extract_audio_16khz_mono,
    extract_keyframe, probe_duration_ms,
};
use core_muxing::{mux_to_mkv, resolve_mkvmerge, stretch_video_if_needed};
use core_ontology::{DirectedRelationshipGraph, GenreProfile};
use core_perception::{
    enrich_cues_with_audio_dsp,
    ocr::{
        NormalizedRoi, OcrRoiConfig, export_raw_vtt, extract_ocr_separated, merge_ocr_and_asr_cues,
    },
    transcribe_wav_with_whisper,
};
use core_qa::export_vi_vtt;
use core_tts::synthesize_aligned_dub;
use core_types::{DirectedPronounEdge, FinalSubtitleCue, RawSubtitleCue};
use core_vlm::{
    GeminiVlmBackend, GlossaryFallbackBackend, OllamaVlmBackend, OpenAiCompatibleBackend,
    VlmBackend, translate_scene_with_qa, vram_manager::VramOrchestrator,
};
use rust_embed::Embed;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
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
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();

    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--cli") {
        return run_cli_mode(&args[1..]).await;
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

impl Default for PipelineOptions {
    fn default() -> Self {
        Self {
            backend: BackendKind::Auto,
            model: None,
            api_base: None,
            rate_limit_ms: 4500,
            roi_cfg: OcrRoiConfig::default(),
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

async fn run_cli_mode(args: &[String]) -> anyhow::Result<()> {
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
    let graph = DirectedRelationshipGraph::new();
    for video in videos {
        let (out_path, cues) =
            process_video_pipeline(&video, &output_dir, &genre, &graph, &opts).await?;
        tracing::info!(
            "Processed {} -> {} cues | Output: {}",
            video.display(),
            cues.len(),
            out_path.display()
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
                .unwrap_or_else(|| "gemini-2.5-flash-lite".to_string());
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

    let duration_ms = probe_duration_ms(video_path)?;
    tracing::info!("Video '{}' duration: {} ms", stem, duration_ms);

    let wav_path = asr_dir.join(format!("{}.16k.wav", stem));
    if !wav_path.exists() {
        extract_audio_16khz_mono(video_path, &wav_path)?;
    }
    let scene_cuts = detect_scene_cuts(video_path, 0.35).unwrap_or_default();

    let (backend, vlm_model_name, is_cloud) = build_vlm_backend(opts, genre)?;
    let models_dir = Path::new("models");
    let whisper_model = models_dir.join("ASR").join("ggml-small.bin");
    let ocr_model_dir = models_dir.join("OCR");
    let orchestrator = VramOrchestrator::new(false);

    let asr_cache = asr_dir.join("asr_cues.json");
    let ocr_cache = ocr_dir.join("ocr_cues.json");
    let merged_cache = tmp_dir.join("merged_cues.json");

    let raw_cues: Vec<RawSubtitleCue> = if merged_cache.exists()
        && !opts.force_ocr
        && !opts.force_asr
    {
        let txt = std::fs::read_to_string(&merged_cache)?;
        serde_json::from_str(&txt)?
    } else {
        let ocr_cues = if ocr_cache.exists() && !opts.force_ocr {
            let txt = std::fs::read_to_string(&ocr_cache)?;
            serde_json::from_str(&txt)?
        } else {
            let separated = orchestrator.run_phase1(&ocr_model_dir, |_| {
                tracing::info!(
                    "Running native PaddleOCR ONNX ({}, sub={}fps, cap={}fps) on '{}'",
                    ocr_model_dir.display(),
                    opts.roi_cfg.subtitle_fps,
                    opts.roi_cfg.caption_fps,
                    video_path.display()
                );
                extract_ocr_separated(video_path, &ocr_model_dir, &opts.roi_cfg, Some(duration_ms))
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
            cues
        };

        let asr_cues = if asr_cache.exists() && !opts.force_asr {
            let txt = std::fs::read_to_string(&asr_cache)?;
            serde_json::from_str(&txt)?
        } else {
            let mut cues = orchestrator.run_phase1(models_dir, |_| {
                tracing::info!(
                    "Running native Whisper ASR ({}) on '{}'",
                    whisper_model.display(),
                    wav_path.display()
                );
                transcribe_wav_with_whisper(&wav_path, &whisper_model, "zh")
            })?;
            enrich_cues_with_audio_dsp(&wav_path, &mut cues)?;
            std::fs::write(asr_dir.join("asr.zh.vtt"), export_raw_vtt(&cues))?;
            std::fs::write(&asr_cache, serde_json::to_string_pretty(&cues)?)?;
            cues
        };

        let merged = merge_ocr_and_asr_cues(ocr_cues, asr_cues);
        std::fs::write(&merged_cache, serde_json::to_string_pretty(&merged)?)?;
        merged
    };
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

    for scene in &scenes {
        let ckpt_path = vlm_dir.join(format!("scene_{:03}.json", scene.scene_index));
        if ckpt_path.exists()
            && !opts.force_vlm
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
        all_final.extend(translated);
    }

    let tmp_vi_vtt = tmp_dir.join(format!("{}.vi.vtt", stem));
    let tmp_zh_vtt = tmp_dir.join(format!("{}.zh.vtt", stem));
    let mut final_cues = all_final;
    let mut final_zh_cues = raw_cues.clone();

    let tts_dir = tmp_dir.join("TTS");
    let mut align_aac_opt: Option<PathBuf> = None;
    let mut freezes = Vec::new();

    if opts.tts_enabled {
        let tts_model_dir = models_dir.join("TTS");
        let align_aac = tts_dir.join("align.aac");
        let freezes_cache = tts_dir.join("freezes.json");
        if align_aac.exists() && freezes_cache.exists() && !opts.force_tts {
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
        } else {
            let dub_out = synthesize_aligned_dub(
                &final_cues,
                &final_zh_cues,
                &tts_model_dir,
                &tts_dir,
                &opts.tts_voice,
                opts.tts_threads,
                duration_ms,
            )?;
            std::fs::write(
                &freezes_cache,
                serde_json::to_string_pretty(&dub_out.freeze_segments)?,
            )?;
            freezes = dub_out.freeze_segments;
            final_cues = dub_out.shifted_vi_cues;
            final_zh_cues = dub_out.shifted_zh_cues;
            align_aac_opt = Some(dub_out.align_aac_path);
        }
    }

    std::fs::write(&tmp_vi_vtt, export_vi_vtt(&final_cues, 42))?;
    std::fs::write(&tmp_zh_vtt, export_raw_vtt(&final_zh_cues))?;

    if opts.mux_enabled {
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
        return Ok((output_mkv, final_cues));
    }

    let vtt_out = output_dir.join(format!("{}.vi.vtt", stem));
    std::fs::copy(&tmp_vi_vtt, &vtt_out)?;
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
    let out = build_dub_mix(
        video_path,
        tmp_dir,
        Some(aac),
        freezes,
        None,
        opts.tts_threads,
        &opts.mix,
        false,
        duration_ms,
    )?;
    Ok(Some(out.mix_aac))
}

/// Remember the `[mix]` settings a `.mkv` was muxed with, so later runs can tell when the
/// cached output no longer matches `config.toml`.
const MUX_STAMP_VERSION: u32 = 2;

/// Write the inputs that affect the MKV track layout as well as the mix settings.
///
/// The version forces one rebuild after changing muxing semantics, which prevents an
/// older MKV (possibly containing the original audio track) from being reused forever.
fn write_mux_stamp(path: &Path, mix: &MixConfig, keep_original_audio: bool) -> anyhow::Result<()> {
    let stamp = serde_json::json!({
        "version": MUX_STAMP_VERSION,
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

/// True when the cached mix was rendered with the same `[mix]` settings as the current run.
fn mix_cache_matches(stats_path: &Path, mix: &MixConfig) -> bool {
    let Ok(text) = std::fs::read_to_string(stats_path) else {
        return false;
    };
    let Ok(stats) = serde_json::from_str::<serde_json::Value>(&text) else {
        return false;
    };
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

    let graph = state.graph.lock().unwrap().clone();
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
