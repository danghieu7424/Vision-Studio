//! Multimodal VLM orchestrator with index-locked structured output, keyframe vision, and QA-retry loop.

pub mod vram_manager;

use anyhow::{Context, Result};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use core_ontology::{DirectedRelationshipGraph, GenreProfile};
use core_qa::{PronounLinter, calculate_cps};
use core_types::{FinalSubtitleCue, SceneChunk, SharedFrame, SpeechMode, TranslatedCue};
use serde::{Deserialize, Serialize};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Trait abstracting local/cloud VLM backends (Ollama, OpenAI-compatible, or fallback).
pub trait VlmBackend: Send + Sync {
    fn name(&self) -> &str;
    fn translate_json(
        &self,
        prompt: String,
        keyframes: Vec<SharedFrame>,
    ) -> BoxFuture<'_, Result<String>>;
}

/// Local Ollama HTTP multimodal backend (e.g. `qwen2.5vl:3b` at `http://127.0.0.1:11434`).
pub struct OllamaVlmBackend {
    client: reqwest::Client,
    endpoint: String,
    model: String,
}

impl OllamaVlmBackend {
    pub fn new(endpoint: impl Into<String>, model: impl Into<String>) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(900))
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    images: Vec<String>,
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

    fn translate_json(
        &self,
        prompt: String,
        keyframes: Vec<SharedFrame>,
    ) -> BoxFuture<'_, Result<String>> {
        Box::pin(async move {
            let url = format!("{}/api/chat", self.endpoint.trim_end_matches('/'));
            let images: Vec<String> = keyframes
                .iter()
                .take(1)
                .map(|f| BASE64_STANDARD.encode(&f.jpeg_bytes))
                .collect();

            let body = OllamaChatReq {
                model: &self.model,
                stream: false,
                format: "json",
                messages: vec![OllamaMsg {
                    role: "user",
                    content: &prompt,
                    images,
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
                let status = resp.status();
                let err_body = resp.text().await.unwrap_or_default();
                anyhow::bail!("Ollama returned HTTP {}: {}", status, err_body);
            }
            let parsed: OllamaChatResp = resp.json().await?;
            Ok(parsed.message.content)
        })
    }
}

/// Google Gemini API multimodal backend (for example, `gemini-3.5-flash-lite`).
/// with multi-key rotation, rate-limit pacing, and automatic 429 backoff retries.
pub struct GeminiVlmBackend {
    client: reqwest::Client,
    api_keys: Vec<String>,
    key_index: AtomicUsize,
    model: String,
    rate_limit_ms: u64,
}

impl GeminiVlmBackend {
    pub fn new(api_key: impl Into<String>, model: impl Into<String>, rate_limit_ms: u64) -> Self {
        Self::new_with_keys(vec![api_key.into()], model, rate_limit_ms)
    }

    pub fn new_with_keys(
        api_keys: Vec<String>,
        model: impl Into<String>,
        rate_limit_ms: u64,
    ) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(180))
            .build()
            .unwrap_or_default();
        Self {
            client,
            api_keys,
            key_index: AtomicUsize::new(0),
            model: model.into(),
            rate_limit_ms,
        }
    }
}

#[derive(Serialize)]
struct GeminiReq<'a> {
    contents: Vec<GeminiContent<'a>>,
    #[serde(rename = "generationConfig")]
    generation_config: GeminiGenConfig<'a>,
    #[serde(rename = "safetySettings")]
    safety_settings: Vec<GeminiSafetySetting<'a>>,
}

#[derive(Serialize)]
struct GeminiSafetySetting<'a> {
    category: &'a str,
    threshold: &'a str,
}

#[derive(Serialize)]
struct GeminiContent<'a> {
    parts: Vec<GeminiPart<'a>>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum GeminiPart<'a> {
    Text {
        text: &'a str,
    },
    InlineData {
        #[serde(rename = "inlineData")]
        inline_data: GeminiInlineData,
    },
}

#[derive(Serialize)]
struct GeminiInlineData {
    #[serde(rename = "mimeType")]
    mime_type: &'static str,
    data: String,
}

#[derive(Serialize)]
struct GeminiGenConfig<'a> {
    #[serde(rename = "responseMimeType")]
    response_mime_type: &'a str,
    temperature: f32,
}

#[derive(Deserialize)]
struct GeminiResp {
    candidates: Option<Vec<GeminiCandidate>>,
}

#[derive(Deserialize)]
struct GeminiCandidate {
    content: GeminiRespContent,
}

#[derive(Deserialize)]
struct GeminiRespContent {
    parts: Vec<GeminiRespPart>,
}

#[derive(Deserialize)]
struct GeminiRespPart {
    text: Option<String>,
}

impl VlmBackend for GeminiVlmBackend {
    fn name(&self) -> &str {
        "gemini"
    }

    fn translate_json(
        &self,
        prompt: String,
        keyframes: Vec<SharedFrame>,
    ) -> BoxFuture<'_, Result<String>> {
        Box::pin(async move {
            let url = format!(
                "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
                self.model
            );

            let image_limits = [keyframes.len().min(20), keyframes.len().min(1), 0usize];
            for &img_limit in &image_limits {
                let mut parts: Vec<GeminiPart<'_>> = vec![GeminiPart::Text { text: &prompt }];
                for frame in keyframes.iter().take(img_limit) {
                    parts.push(GeminiPart::InlineData {
                        inline_data: GeminiInlineData {
                            mime_type: "image/jpeg",
                            data: BASE64_STANDARD.encode(&frame.jpeg_bytes),
                        },
                    });
                }

                let body = GeminiReq {
                    contents: vec![GeminiContent { parts }],
                    generation_config: GeminiGenConfig {
                        response_mime_type: "text/plain",
                        temperature: 0.1,
                    },
                    safety_settings: vec![
                        GeminiSafetySetting {
                            category: "HARM_CATEGORY_HARASSMENT",
                            threshold: "BLOCK_NONE",
                        },
                        GeminiSafetySetting {
                            category: "HARM_CATEGORY_HATE_SPEECH",
                            threshold: "BLOCK_NONE",
                        },
                        GeminiSafetySetting {
                            category: "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                            threshold: "BLOCK_NONE",
                        },
                        GeminiSafetySetting {
                            category: "HARM_CATEGORY_DANGEROUS_CONTENT",
                            threshold: "BLOCK_NONE",
                        },
                    ],
                };

                let max_attempts = self.api_keys.len().max(1) + 3;
                let mut blocked_with_images = false;
                for attempt in 0..max_attempts {
                    if self.rate_limit_ms > 0 {
                        tokio::time::sleep(Duration::from_millis(self.rate_limit_ms)).await;
                    }
                    let cur_idx =
                        self.key_index.load(Ordering::Relaxed) % self.api_keys.len().max(1);
                    let active_key = &self.api_keys[cur_idx];
                    let resp = self
                        .client
                        .post(&url)
                        .header("x-goog-api-key", active_key)
                        .json(&body)
                        .send()
                        .await
                        .context("Failed to reach Gemini API")?;

                    let status = resp.status();
                    if status.as_u16() == 429 && attempt + 1 < max_attempts {
                        if self.api_keys.len() > 1 {
                            let next_idx = (cur_idx + 1) % self.api_keys.len();
                            self.key_index.store(next_idx, Ordering::Relaxed);
                            tracing::warn!(
                                "Gemini key #{} hit HTTP 429; rotating to key #{}/{}",
                                cur_idx + 1,
                                next_idx + 1,
                                self.api_keys.len()
                            );
                            tokio::time::sleep(Duration::from_secs(1)).await;
                        } else {
                            let wait = 15u64 * (1u64 << attempt.min(2));
                            tracing::warn!(
                                "Gemini API returned HTTP 429, waiting {}s before retry...",
                                wait
                            );
                            tokio::time::sleep(Duration::from_secs(wait)).await;
                        }
                        continue;
                    }
                    if status.as_u16() == 503 && attempt + 1 < max_attempts {
                        let wait = 15u64 * (1u64 << attempt.min(2));
                        tracing::warn!(
                            "Gemini API returned HTTP 503, waiting {}s before retry...",
                            wait
                        );
                        tokio::time::sleep(Duration::from_secs(wait)).await;
                        continue;
                    }

                    if !status.is_success() {
                        let err_body = resp.text().await.unwrap_or_default();
                        anyhow::bail!("Gemini API returned HTTP {}: {}", status, err_body);
                    }

                    let raw_resp = resp.text().await?;
                    let parsed: GeminiResp = serde_json::from_str(&raw_resp)
                        .with_context(|| format!("Failed to parse Gemini JSON: {}", raw_resp))?;
                    if let Some(text) = parsed
                        .candidates
                        .and_then(|mut c| c.pop())
                        .and_then(|c| c.content.parts.into_iter().find_map(|p| p.text))
                    {
                        return Ok(text);
                    }

                    if img_limit > 0 {
                        tracing::warn!(
                            "Gemini returned empty/blocked candidates with {} images; retrying with fewer images",
                            img_limit
                        );
                        blocked_with_images = true;
                        break;
                    }
                    anyhow::bail!("Gemini API returned empty candidates: {}", raw_resp);
                }

                if !blocked_with_images {
                    break;
                }
            }

            anyhow::bail!("Gemini API exhausted retries")
        })
    }
}

/// OpenAI-compatible multimodal/text backend (Groq, OpenRouter, DeepSeek, etc.).
pub struct OpenAiCompatibleBackend {
    client: reqwest::Client,
    endpoint: String,
    api_key: String,
    model: String,
    rate_limit_ms: u64,
}

impl OpenAiCompatibleBackend {
    pub fn new(
        endpoint: impl Into<String>,
        api_key: impl Into<String>,
        model: impl Into<String>,
        rate_limit_ms: u64,
    ) -> Self {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(180))
            .build()
            .unwrap_or_default();
        Self {
            client,
            endpoint: endpoint.into(),
            api_key: api_key.into(),
            model: model.into(),
            rate_limit_ms,
        }
    }
}

impl VlmBackend for OpenAiCompatibleBackend {
    fn name(&self) -> &str {
        "openai-compatible"
    }

    fn translate_json(
        &self,
        prompt: String,
        keyframes: Vec<SharedFrame>,
    ) -> BoxFuture<'_, Result<String>> {
        Box::pin(async move {
            let url = format!("{}/chat/completions", self.endpoint.trim_end_matches('/'));
            let mut content_parts = vec![serde_json::json!({ "type": "text", "text": prompt })];
            for frame in keyframes.iter().take(8) {
                let b64 = BASE64_STANDARD.encode(&frame.jpeg_bytes);
                content_parts.push(serde_json::json!({
                    "type": "image_url",
                    "image_url": { "url": format!("data:image/jpeg;base64,{}", b64) }
                }));
            }
            let body = serde_json::json!({
                "model": self.model,
                "temperature": 0.1,
                "response_format": { "type": "json_object" },
                "messages": [{ "role": "user", "content": content_parts }]
            });

            if self.rate_limit_ms > 0 {
                tokio::time::sleep(Duration::from_millis(self.rate_limit_ms)).await;
            }
            let resp = self
                .client
                .post(&url)
                .bearer_auth(&self.api_key)
                .json(&body)
                .send()
                .await
                .context("Failed to reach OpenAI-compatible API")?;
            if !resp.status().is_success() {
                let status = resp.status();
                let err_body = resp.text().await.unwrap_or_default();
                anyhow::bail!(
                    "OpenAI-compatible API returned HTTP {}: {}",
                    status,
                    err_body
                );
            }
            let val: serde_json::Value = resp.json().await?;
            let text = val["choices"][0]["message"]["content"]
                .as_str()
                .context("OpenAI-compatible API returned empty content")?;
            Ok(text.to_string())
        })
    }
}

/// Deterministic offline fallback backend using the genre glossary when no VLM server is available.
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

    fn translate_json(
        &self,
        prompt: String,
        _keyframes: Vec<SharedFrame>,
    ) -> BoxFuture<'_, Result<String>> {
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
        "Bạn là biên dịch viên phụ đề phim Trung -> Việt chuyên nghiệp thể loại '{}'.\n{}\n\
        QUAN TRỌNG VỀ ẢNH ĐÍNH KÈM:\n\
        - Ảnh đầu tiên là khung hình toàn cảnh để nhận diện người nói/người nghe và bối cảnh.\n\
        - Các ảnh tiếp theo (nếu có) là dải phụ đề cứng cắt ở đáy màn hình tương ứng với từng CUE theo đúng thứ tự.\n\
        - Hãy ĐỌC TRỰC TIẾP chữ Hán trong các ảnh phụ đề đó để sửa triệt để lỗi đồng âm ASR vào `corrected_origin`, sau đó dịch sang tiếng Việt tự nhiên, sát nghĩa, đúng xưng hô.\n\n",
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

    if !genre.asr_homophone_traps.is_empty() {
        prompt.push_str("BẪY ĐỒNG ÂM ASR CẦN CHÚ Ý:\n");
        for (k, v) in &genre.asr_homophone_traps {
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
        "ASR Whisper/Sherpa nếu có chỉ là chứng cứ đối chiếu: giữ OCR làm văn bản nguồn, không thay lời OCR bằng ASR khi không được OCR hoặc ngữ cảnh hình ảnh ủng hộ.\n\
        Trả về DUY NHẤT định dạng TOON (KHÔNG giải thích, KHÔNG markdown, KHÔNG JSON), mỗi dòng 5 cột cách nhau bởi dấu `|`:\n\
        cues[N]{id,spk,lst,ori,vi}:\n\
        1|CHAR_A|CHAR_B|你在干什么|Ngươi đang làm gì vậy?\n\
        QUY TẮC BẮT BUỘC:\n\
        1. Giữ nguyên chính xác số lượng và `id` của TẤT CẢ các CUE bên dưới.\n\
        2. Cột `vi` (cột thứ 5) BẮT BUỘC phải là tiếng Việt hoàn chỉnh, TUYỆT ĐỐI KHÔNG để nguyên chữ Hán.\n\
        3. Không dùng ký tự `|` bên trong nội dung thoại.\n\
        4. Nếu là caption thẻ tên [DẪN_CHUYỆN/HỆ_THỐNG] dạng 〈...〉, dịch sang tiếng Việt và giữ nguyên ngoặc 〈...〉. Nếu có nhiều thẻ cách nhau bởi ` // ` thì giữ nguyên ` // ` giữa các thẻ (ví dụ: 〈Tuyết Thiên Phi〉 // 〈Lục Thanh An – Trạng thái thể xác yêu ma〉).\n\n",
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
        let single_line_text = cue.raw_text.replace('\n', " // ");
        prompt.push_str(&format!(
            "CUE[{}]: speaker={}{} | text={}\n",
            cue.id, speaker_hint, mode_tag, single_line_text
        ));
        if let Some(evidence) = &cue.asr_evidence {
            if !evidence.whisper.is_empty() {
                prompt.push_str(&format!(
                    "  ASR Whisper corroboration (not replacement): {:?}\n",
                    evidence.whisper
                ));
            }
            if !evidence.sherpa.is_empty() {
                prompt.push_str(&format!(
                    "  ASR Sherpa corroboration (not replacement): {:?}\n",
                    evidence.sherpa
                ));
            }
        }
    }

    prompt
}

fn parse_vlm_json_response(raw: &str) -> Result<SceneTranslationWrapper> {
    let trimmed = raw
        .trim()
        .trim_start_matches("```toon")
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();

    // 1. Try TOON format (`id|speaker|listener|origin|vi_text`)
    let mut toon_cues = Vec::new();
    for line in trimmed.lines() {
        let l = line.trim();
        if l.is_empty() || (l.starts_with("cues[") && l.ends_with(':')) {
            continue;
        }
        let (id, payload) = if let Some(rest) = l.strip_prefix("CUE[") {
            let Some((id, rest)) = rest.split_once(']') else {
                anyhow::bail!("Malformed CUE id in TOON row: {l}");
            };
            let id = id
                .trim()
                .parse::<usize>()
                .with_context(|| format!("Invalid CUE id in TOON row: {l}"))?;
            let payload = rest
                .strip_prefix('|')
                .or_else(|| rest.strip_prefix(':'))
                .with_context(|| format!("Missing fields after CUE id in TOON row: {l}"))?;
            (id, payload)
        } else if let Some((id, payload)) = l.split_once('|') {
            let Ok(id) = id.trim().parse::<usize>() else {
                continue;
            };
            (id, payload)
        } else {
            continue;
        };

        let parts: Vec<&str> = payload.split('|').map(str::trim).collect();
        let (speaker_id, listener_id, corrected_origin, vi_text) = match parts.as_slice() {
            [speaker, listener, origin, vietnamese] => (*speaker, *listener, *origin, *vietnamese),
            [speaker, listener, mode, origin, vietnamese] if is_speech_mode_marker(mode) => {
                (*speaker, *listener, *origin, *vietnamese)
            }
            _ => anyhow::bail!("Unexpected number of TOON columns in row: {l}"),
        };
        toon_cues.push(TranslatedCue {
            id,
            speaker_id: speaker_id.to_string(),
            listener_id: listener_id.to_string(),
            corrected_origin: corrected_origin.to_string(),
            vi_text: vi_text.to_string(),
        });
    }
    if !toon_cues.is_empty() {
        return Ok(SceneTranslationWrapper { cues: toon_cues });
    }

    // 2. Fallback to JSON
    if let Ok(wrapper) = serde_json::from_str::<SceneTranslationWrapper>(trimmed) {
        return Ok(wrapper);
    }
    if let Ok(cues) = serde_json::from_str::<Vec<TranslatedCue>>(trimmed) {
        return Ok(SceneTranslationWrapper { cues });
    }
    anyhow::bail!("Invalid TOON/JSON from VLM: {}", trimmed)
}

fn is_speech_mode_marker(field: &str) -> bool {
    [
        "DẪN_CHUYỆN",
        "HỆ_THỐNG",
        "NGOÀI_KHUNG_HÌNH",
        "ĐỘC_THOẠI_NỘI_TÂM",
        "ĐÁM_ĐÔNG_ĐỒNG_THANH",
        "TRUYỀN_ÂM",
    ]
    .iter()
    .any(|marker| field.contains(marker))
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
        let raw_json = backend
            .translate_json(prompt, scene.keyframes.clone())
            .await?;
        let parsed = match parse_vlm_json_response(&raw_json) {
            Ok(parsed) => parsed,
            Err(error) if attempt < max_retries => {
                tracing::warn!(
                    "Scene {} returned invalid structured output on attempt {}: {}",
                    scene.scene_index,
                    attempt + 1,
                    error
                );
                feedback = Some(
                    "Định dạng đầu ra lần trước không hợp lệ. Hãy trả đúng TOON, mỗi dòng `id|speaker|listener|origin|vi`; không thêm cột. Nếu có nhãn speech mode, bỏ nhãn đó khỏi dòng kết quả.".to_string(),
                );
                continue;
            }
            Err(error) => {
                return Err(error).with_context(|| {
                    format!(
                        "VLM returned invalid structured output on attempt {}",
                        attempt + 1
                    )
                });
            }
        };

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
        tracing::warn!(
            "Scene {} QA attempt {} failed ({} errors), retrying...",
            scene.scene_index,
            attempt + 1,
            errors.len()
        );
        feedback = Some(errors.join("\n"));
    }

    let final_cues = scene
        .cues
        .iter()
        .map(|raw| {
            let tr = last_translated.iter().find(|t| t.id == raw.id);
            let (speaker_id, listener_id, origin_text, raw_vi) = match tr {
                Some(t) => (
                    t.speaker_id.clone(),
                    t.listener_id.clone(),
                    t.corrected_origin.clone(),
                    t.vi_text.as_str(),
                ),
                None => (
                    "UNKNOWN".to_string(),
                    "LISTENER".to_string(),
                    raw.raw_text.clone(),
                    raw.raw_text.as_str(),
                ),
            };
            let restored_vi = raw_vi.replace(" // ", "\n");
            let vi_text = PronounLinter::format_monologue_italics(&restored_vi, raw.is_monologue);
            let cps = calculate_cps(&vi_text, raw.start_ms, raw.end_ms);
            FinalSubtitleCue {
                id: raw.id,
                start_ms: raw.start_ms,
                end_ms: raw.end_ms,
                speaker_id,
                listener_id,
                origin_text,
                vi_text,
                vtt_settings: raw.vtt_settings.clone(),
                cps,
                speech_mode: Some(format!("{:?}", raw.speech_mode).to_lowercase()),
            }
        })
        .collect();

    Ok(final_cues)
}

#[cfg(test)]
mod tests {
    use super::parse_vlm_json_response;

    #[test]
    fn parses_cue_prefixed_toon_and_optional_speech_mode_column() {
        let response = "cues[2]{id,spk,lst,ori,vi}:\n\
            CUE[49]|UNKNOWN|UNKNOWN|<DẪN_CHUYỆN/HỆ_THỐNG>|〈原创@大虎动画〉|〈Nguyên tác @ Đại Hổ Động Họa〉\n\
            CUE[50]|UNKNOWN|UNKNOWN|画 画|Vẽ tranh";

        let parsed = parse_vlm_json_response(response).expect("CUE-prefixed TOON should parse");
        assert_eq!(parsed.cues.len(), 2);
        assert_eq!(parsed.cues[0].id, 49);
        assert_eq!(parsed.cues[0].corrected_origin, "〈原创@大虎动画〉");
        assert_eq!(parsed.cues[0].vi_text, "〈Nguyên tác @ Đại Hổ Động Họa〉");
        assert_eq!(parsed.cues[1].id, 50);
        assert_eq!(parsed.cues[1].corrected_origin, "画 画");
    }

    #[test]
    fn still_parses_numeric_id_toon_rows() {
        let parsed = parse_vlm_json_response("1|A|B|你好|Xin chào")
            .expect("numeric-id TOON should keep working");
        assert_eq!(parsed.cues.len(), 1);
        assert_eq!(parsed.cues[0].id, 1);
        assert_eq!(parsed.cues[0].vi_text, "Xin chào");
    }
}
