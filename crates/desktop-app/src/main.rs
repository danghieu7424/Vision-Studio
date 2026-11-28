//! VisionSub Studio Desktop App: Local Axum Web Server + CLI pipeline runner.

use axum::{
    Json, Router,
    extract::State,
    http::{StatusCode, Uri, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use core_ingestion::{
    chunk_cues_into_scenes, detect_scene_cuts, extract_audio_16khz_mono, extract_keyframe,
    probe_duration_ms,
};
use core_ontology::{DirectedRelationshipGraph, GenreProfile};
use core_perception::{enrich_cues_with_audio_dsp, transcribe_wav_with_whisper};
use core_qa::{export_srt, export_vi_vtt};
use core_types::{DirectedPronounEdge, FinalSubtitleCue, RawSubtitleCue};
use core_vlm::{
    GlossaryFallbackBackend, OllamaVlmBackend, VlmBackend, translate_scene_with_qa,
    vram_manager::VramOrchestrator,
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

async fn run_cli_mode(args: &[String]) -> anyhow::Result<()> {
    let mut input_path: Option<PathBuf> = None;
    let mut output_dir: PathBuf = PathBuf::from("output");
    let mut genre_id = String::from("xianxia_tutien");
    let mut ollama_model: String = String::from("qwen2.5vl:3b");
    let mut use_fallback = false;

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
            "--ollama-model" if i + 1 < args.len() => {
                ollama_model = args[i + 1].clone();
                i += 2;
            }
            "--fallback" => {
                use_fallback = true;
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
    let model_opt = if use_fallback {
        None
    } else {
        Some(ollama_model.as_str())
    };
    for video in videos {
        let (vtt_path, srt_path, cues) =
            process_video_pipeline(&video, &output_dir, &genre, &graph, model_opt).await?;
        tracing::info!(
            "Processed {} -> {} cues | VTT: {} | SRT: {}",
            video.display(),
            cues.len(),
            vtt_path.display(),
            srt_path.display()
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

async fn process_video_pipeline(
    video_path: &Path,
    output_dir: &Path,
    genre: &GenreProfile,
    graph: &DirectedRelationshipGraph,
    ollama_model: Option<&str>,
) -> anyhow::Result<(PathBuf, PathBuf, Vec<FinalSubtitleCue>)> {
    std::fs::create_dir_all(output_dir)?;
    let stem = video_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("video");
    let work_dir = output_dir.join(format!(".work_{}", stem));
    std::fs::create_dir_all(&work_dir)?;

    let duration_ms = probe_duration_ms(video_path)?;
    tracing::info!("Video '{}' duration: {} ms", stem, duration_ms);

    let wav_path = work_dir.join(format!("{}.16k.wav", stem));
    if !wav_path.exists() {
        extract_audio_16khz_mono(video_path, &wav_path)?;
    }
    let scene_cuts = detect_scene_cuts(video_path, 0.35).unwrap_or_default();

    let models_dir = Path::new("models");
    let whisper_model = models_dir.join("ggml-small.bin");
    let orchestrator = VramOrchestrator::new(false);

    let mut raw_cues: Vec<RawSubtitleCue> = orchestrator.run_phase1(models_dir, |_| {
        tracing::info!(
            "Running native Whisper ASR ({}) on '{}'",
            whisper_model.display(),
            wav_path.display()
        );
        transcribe_wav_with_whisper(&wav_path, &whisper_model, "zh")
    })?;

    tracing::info!("Whisper extracted {} spoken cues", raw_cues.len());
    enrich_cues_with_audio_dsp(&wav_path, &mut raw_cues)?;

    let mut scenes = chunk_cues_into_scenes(&raw_cues, &scene_cuts, 45_000);
    for scene in &mut scenes {
        let mid_ms = (scene.start_ms + scene.end_ms) / 2;
        if let Ok(frame) = extract_keyframe(video_path, mid_ms) {
            scene.keyframes.push(frame);
        }
    }

    let backend: Box<dyn VlmBackend> = match ollama_model {
        Some(model) => Box::new(OllamaVlmBackend::new("http://127.0.0.1:11434", model)),
        None => Box::new(GlossaryFallbackBackend::new(genre.clone())),
    };

    let mut all_final = Vec::new();
    let vlm_model_name = ollama_model.unwrap_or("glossary-fallback");
    orchestrator.run_phase2(vlm_model_name, |_| Ok(()))?;

    for scene in &scenes {
        tracing::info!(
            "Translating scene {} ({} cues, {} keyframes) via {}",
            scene.scene_index,
            scene.cues.len(),
            scene.keyframes.len(),
            backend.name()
        );
        let translated = translate_scene_with_qa(backend.as_ref(), scene, genre, graph, 2).await?;
        all_final.extend(translated);
    }

    let vtt_out = output_dir.join(format!("{}.vi.vtt", stem));
    let srt_out = output_dir.join(format!("{}.vi.srt", stem));
    std::fs::write(&vtt_out, export_vi_vtt(&all_final, 42))?;
    std::fs::write(&srt_out, export_srt(&all_final, 42))?;

    Ok((vtt_out, srt_out, all_final))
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
    let model = payload.ollama_model.as_deref().or(Some("qwen2.5vl:3b"));
    match process_video_pipeline(
        Path::new(&payload.video_path),
        &out_dir,
        &genre,
        &graph,
        model,
    )
    .await
    {
        Ok((vtt, srt, cues)) => {
            let count = cues.len();
            *state.last_cues.lock().unwrap() = cues;
            (
                StatusCode::OK,
                Json(TranslateJobResponse {
                    status: "completed",
                    message: "Translation completed".into(),
                    cues_count: count,
                    vtt_path: Some(vtt.display().to_string()),
                    srt_path: Some(srt.display().to_string()),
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
