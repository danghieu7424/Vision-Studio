//! Multimodal VLM orchestrator with index-locked structured output and QA-retry loop.

pub mod vram_manager;

use anyhow::{Context, Result};
use core_ontology::{DirectedRelationshipGraph, GenreProfile};
use core_qa::{PronounLinter, calculate_cps};
use core_types::{FinalSubtitleCue, SceneChunk, SpeechMode, TranslatedCue};
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::pin::Pin;
use std::time::Duration;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Trait abstracting local/cloud VLM backends (Ollama, OpenAI-compatible, or fallback).
pub trait VlmBackend: Send + Sync {
    fn name(&self) -> &str;
    fn translate_json(&self, prompt: String) -> BoxFuture<'_, Result<String>>;
}

/// Local Ollama HTTP backend (e.g. `qwen2.5vl:3b` at `http://127.0.0.1:11434`).
pub struct OllamaVlmBackend {
    client: reqwest::Client,
    endpoint: String,
    model: String,
}

impl OllamaVlmBackend {
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(120))
            .build()
            .unwrap_or_default();
        Self {
            client,
            endpoint: endpoint.into(),
            model: model.into(),
        }
    }
}

#[derive(Serialize)]
struct OllamaChatReq<'a> {
    model: &'a str,
    stream: bool,
    format: &'a str,
    messages: Vec<OllamaMsg<'a>>,
}

#[derive(Serialize)]
struct OllamaMsg<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Deserialize)]
struct OllamaChatResp {
    message: OllamaRespMsg,
}

#[derive(Deserialize)]
struct OllamaRespMsg {
    content: String,
}

impl VlmBackend for OllamaVlmBackend {
    fn name(&self) -> &str {
        "ollama"
    }

    fn translate_json(&self, prompt: String) -> BoxFuture<'_, Result<String>> {
        Box::pin(async move {
            let url = format!("{}/api/chat", self.endpoint.trim_end_matches('/'));
            let body = OllamaChatReq {
                model: &self.model,
                stream: false,
                format: "json",
                messages: vec![OllamaMsg {
                    role: "user",
                    content: &prompt,
                }],
            };
            let resp = self
                .client
                .post(&url)
                .json(&body)
                .send()
                .await
                .context("Failed to reach Ollama API")?;
            if !resp.status().is_success() {
                anyhow::bail!("Ollama returned HTTP {}", resp.status());
            }
            let parsed: OllamaChatResp = resp.json().await?;
            Ok(parsed.message.content)
        })
    }
}

/// Deterministic offline fallback backend using the genre glossary & directed pronoun rules
/// when no local/cloud VLM server is running.
pub struct GlossaryFallbackBackend {
    genre: GenreProfile,
}

impl GlossaryFallbackBackend {
    pub fn new(genre: GenreProfile) -> Self {
        Self { genre }
    }
}

impl VlmBackend for GlossaryFallbackBackend {
    fn name(&self) -> &str {
        "glossary-fallback"
    }

    fn translate_json(&self, prompt: String) -> BoxFuture<'_, Result<String>> {
        Box::pin(async move {
            let mut results = Vec::new();
            for line in prompt.lines() {
                if let Some(rest) = line.strip_prefix("CUE[")
                    && let Some((id_str, payload)) = rest.split_once("]:")
                    && let Ok(id) = id_str.trim().parse::<usize>()
                {
                    let (speaker, text) = if let Some((meta, body)) = payload.split_once("| text=")
                    {
                        let sp = meta
                            .split("speaker=")
                            .nth(1)
                            .and_then(|s| s.split_whitespace().next())
                            .unwrap_or("UNKNOWN")
                            .to_string();
                        (sp, body.trim())
                    } else {
                        ("UNKNOWN".to_string(), payload.trim())
                    };

                    let mut translated = text.to_string();
                    for (zh, vi) in &self.genre.glossary {
                        translated = translated.replace(zh, vi);
                    }
                    results.push(TranslatedCue {
                        id,
                        speaker_id: speaker,
                        listener_id: "LISTENER".to_string(),
                        corrected_origin: text.to_string(),
                        vi_text: translated,
                    });
                }
            }
            Ok(serde_json::to_string(&SceneTranslationWrapper {
                cues: results,
            })?)
        })
    }
}

#[derive(Serialize, Deserialize)]
struct SceneTranslationWrapper {
    cues: Vec<TranslatedCue>,
}

/// Build an index-locked scene prompt injecting ONLY one-way `DirectedPronounEdge` rules.
pub fn build_scene_prompt(
    scene: &SceneChunk,
    genre: &GenreProfile,
    graph: &DirectedRelationshipGraph,
    linter_feedback: Option<&str>,
) -> String {
    let mut prompt = String::new();
    prompt.push_str(&format!(
        "Bạn là biên dịch viên phụ đề chuyên nghiệp thể loại '{}'.\n{}\n\n",
        genre.meta.display_name, genre.meta.style_guide
    ));

    if scene.is_flashback {
        prompt
            .push_str("CHÚ Ý: Đây là cảnh HỒI ỨC (Flashback), lùi cấp bậc xưng hô về quá khứ.\n\n");
    }

    if !genre.glossary.is_empty() {
        prompt.push_str("TỪ ĐIỂN THUẬT NGỮ:\n");
        for (k, v) in &genre.glossary {
            prompt.push_str(&format!("- {} => {}\n", k, v));
        }
        prompt.push('\n');
    }

    let edges = graph.edges();
    if !edges.is_empty() {
        prompt.push_str("QUY TẮC XƯNG HÔ MỘT CHIỀU (Speaker -> Listener):\n");
        for e in edges {
            prompt.push_str(&format!(
                "- {} -> {}: tự xưng {:?}, gọi đối phương {:?}, CẤM dùng {:?}\n",
                e.from_id, e.to_id, e.self_pronouns, e.target_pronouns, e.forbidden_words
            ));
        }
        prompt.push('\n');
    }

    if let Some(feedback) = linter_feedback {
        prompt.push_str(&format!(
            "SỬA LỖI TỪ BỘ KIỂM DUYỆT (BẮT BUỘC TUÂN THỦ):\n{}\n\n",
            feedback
        ));
    }

    prompt.push_str(
        "Trả về JSON hợp lệ dạng {\"cues\": [{\"id\": 1, \"speaker_id\": \"...\", \"listener_id\": \"...\", \"corrected_origin\": \"...\", \"vi_text\": \"...\"}]}.\n\
        BẮT BUỘC giữ nguyên số lượng và thứ tự `id` của từng CUE bên dưới:\n",
    );

    for cue in &scene.cues {
        let mode_tag = match cue.speech_mode {
            SpeechMode::InnerMonologue => " [ĐỘC_THOẠI_NỘI_TÂM]",
            SpeechMode::CrowdChorus => " [ĐÁM_ĐÔNG_ĐỒNG_THANH]",
            SpeechMode::OffScreen => " [NGOÀI_KHUNG_HÌNH]",
            SpeechMode::Telepathy => " [TRUYỀN_ÂM]",
            SpeechMode::NarratorSystem => " [DẪN_CHUYỆN/HỆ_THỐNG]",
            SpeechMode::DirectDialogue => "",
        };
        let speaker_hint = cue.active_face_id.as_deref().unwrap_or("UNKNOWN");
        prompt.push_str(&format!(
            "CUE[{}]: speaker={}{} | text={}\n",
            cue.id, speaker_hint, mode_tag, cue.raw_text
        ));
    }

    prompt
}

/// Translate a `SceneChunk` using `backend`, validate with `PronounLinter`, and retry on pronoun errors.
pub async fn translate_scene_with_qa(
    backend: &dyn VlmBackend,
    scene: &SceneChunk,
    genre: &GenreProfile,
    graph: &DirectedRelationshipGraph,
    max_retries: usize,
) -> Result<Vec<FinalSubtitleCue>> {
    let mut feedback: Option<String> = None;
    let mut last_translated: Vec<TranslatedCue> = Vec::new();

    for attempt in 0..=max_retries {
        let prompt = build_scene_prompt(scene, genre, graph, feedback.as_deref());
        let raw_json = backend.translate_json(prompt).await?;
        let parsed: SceneTranslationWrapper = serde_json::from_str(&raw_json)
            .or_else(|_| {
                serde_json::from_str::<Vec<TranslatedCue>>(&raw_json)
                    .map(|cues| SceneTranslationWrapper { cues })
            })
            .with_context(|| format!("VLM returned invalid JSON on attempt {}", attempt + 1))?;

        let mut errors = Vec::new();
        for (raw, tr) in scene.cues.iter().zip(parsed.cues.iter()) {
            if let Err(err) = PronounLinter::validate_cue(graph, raw, tr) {
                errors.push(err.to_string());
            }
        }
        if parsed.cues.len() != scene.cues.len() {
            errors.push(format!(
                "Số lượng cue không khớp: cần {}, nhận được {}",
                scene.cues.len(),
                parsed.cues.len()
            ));
        }

        last_translated = parsed.cues;
        if errors.is_empty() {
            break;
        }
        feedback = Some(errors.join("\n"));
    }

    let final_cues = scene
        .cues
        .iter()
        .zip(last_translated)
        .map(|(raw, tr)| {
            let vi_text = PronounLinter::format_monologue_italics(&tr.vi_text, raw.is_monologue);
            let cps = calculate_cps(&vi_text, raw.start_ms, raw.end_ms);
            FinalSubtitleCue {
                id: raw.id,
                start_ms: raw.start_ms,
                end_ms: raw.end_ms,
                speaker_id: tr.speaker_id,
                listener_id: tr.listener_id,
                origin_text: tr.corrected_origin,
                vi_text,
                vtt_settings: raw.vtt_settings.clone(),
                cps,
            }
        })
        .collect();

    Ok(final_cues)
}
