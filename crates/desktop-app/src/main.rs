//! VisionSub Studio Desktop App: Local Axum Web Server + CLI pipeline runner.

use axum::{
    Json, Router,
    extract::State,
    http::{StatusCode, Uri, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use core_ingestion::{
    chunk_cues_into_scenes_with_limit, detect_scene_cuts, extract_audio_16khz_mono,
    extract_keyframe, probe_duration_ms,
};
use core_ontology::{DirectedRelationshipGraph, GenreProfile};
use core_perception::{
    enrich_cues_with_audio_dsp,
    ocr::{
        NormalizedRoi, OcrRoiConfig, export_raw_vtt, extract_ocr_separated, merge_ocr_and_asr_cues,
    },
    transcribe_wav_with_whisper,
};
use core_qa::export_vi_vtt;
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

#[derive(Clone)]
struct PipelineOptions {
    backend: BackendKind,
    model: Option<String>,
    api_base: Option<String>,
    rate_limit_ms: u64,
    roi_cfg: OcrRoiConfig,
}

fn load_dotenv_map() -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Ok(content) = std::fs::read_to_string(".env") else {
        return map;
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
    map
}

fn get_secret(dotenv: &HashMap<String, String>, key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| dotenv.get(key).cloned())
}

async fn run_cli_mode(args: &[String]) -> anyhow::Result<()> {
    let mut input_path: Option<PathBuf> = None;
    let mut output_dir: PathBuf = PathBuf::from("output");
    let mut genre_id = String::from("xianxia_tutien");
    let mut backend = BackendKind::Auto;
    let mut model: Option<String> = None;
    let mut api_base: Option<String> = None;
    let mut rate_limit_ms: u64 = 4500;
    let mut roi_cfg = OcrRoiConfig::default();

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
                backend = match args[i + 1].to_ascii_lowercase().as_str() {
                    "gemini" => BackendKind::Gemini,
                    "openai" => BackendKind::OpenAi,
                    "ollama" => BackendKind::Ollama,
                    "fallback" => BackendKind::Fallback,
                    _ => BackendKind::Auto,
                };
                i += 2;
            }
            "--model" | "--ollama-model" if i + 1 < args.len() => {
                model = Some(args[i + 1].clone());
                i += 2;
            }
            "--api-base" if i + 1 < args.len() => {
                api_base = Some(args[i + 1].clone());
                i += 2;
            }
            "--rate-limit-ms" if i + 1 < args.len() => {
                if let Ok(ms) = args[i + 1].parse::<u64>() {
                    rate_limit_ms = ms;
                }
                i += 2;
            }
            "--subtitle-roi" if i + 1 < args.len() => {
                roi_cfg.subtitle_roi = NormalizedRoi::parse(&args[i + 1]).ok_or_else(|| {
                    anyhow::anyhow!("Invalid --subtitle-roi (expected y_min,y_max,x_min,x_max)")
                })?;
                i += 2;
            }
            "--caption-roi" if i + 1 < args.len() => {
                roi_cfg.caption_roi = NormalizedRoi::parse(&args[i + 1]).ok_or_else(|| {
                    anyhow::anyhow!("Invalid --caption-roi (expected y_min,y_max,x_min,x_max)")
                })?;
                i += 2;
            }
            "--fallback" => {
                backend = BackendKind::Fallback;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let input = input_path.ok_or_else(|| anyhow::anyhow!("Missing --input <video_or_dir>"))?;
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
    let opts = PipelineOptions {
        backend,
        model,
        api_base,
        rate_limit_ms,
        roi_cfg,
    };
    for video in videos {
        let (vtt_path, cues) =
            process_video_pipeline(&video, &output_dir, &genre, &graph, &opts).await?;
        tracing::info!(
            "Processed {} -> {} cues | VTT: {}",
            video.display(),
            cues.len(),
            vtt_path.display()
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
    let gemini_key = get_secret(&dotenv, "GEMINI_API_KEY");
    let openai_key = get_secret(&dotenv, "OPENAI_API_KEY");

    let resolved = match opts.backend {
        BackendKind::Auto => {
            if gemini_key.is_some() {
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
            let key = gemini_key.ok_or_else(|| {
                anyhow::anyhow!("GEMINI_API_KEY not found in environment or .env")
            })?;
            let model = opts
                .model
                .clone()
                .or_else(|| get_secret(&dotenv, "GEMINI_MODEL"))
                .unwrap_or_else(|| "gemini-2.5-flash".to_string());
            Ok((
                Box::new(GeminiVlmBackend::new(
                    key,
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

    let raw_cues: Vec<RawSubtitleCue> = if merged_cache.exists() {
        let txt = std::fs::read_to_string(&merged_cache)?;
        serde_json::from_str(&txt)?
    } else {
        let ocr_cues = if ocr_cache.exists() {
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

        let asr_cues = if asr_cache.exists() {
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

    let vtt_out = output_dir.join(format!("{}.vi.vtt", stem));
    std::fs::write(&vtt_out, export_vi_vtt(&all_final, 42))?;

    Ok((vtt_out, all_final))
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
        backend: BackendKind::Auto,
        model: payload.ollama_model.clone(),
        api_base: None,
        rate_limit_ms: 4500,
        roi_cfg: OcrRoiConfig::default(),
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
