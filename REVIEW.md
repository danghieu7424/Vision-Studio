# Repository Review — VisionSub Studio

- **Version:** `0.4.0`
- **Format (`cargo fmt --all -- --check`):** Pass
- **Lint (`cargo clippy --workspace --all-targets -- -D warnings`):** Pass (0 warnings)
- **Tests (`cargo test --workspace`):** 10/10 unit & property-based tests passing (`core-ingestion`: 1, `core-ontology`: 2, `core-perception`: 4, `core-qa`: 3)
- **Security Audit (`cargo audit`):** Pass (0 vulnerabilities across 423 crate dependencies)
- **Frontend Build (`frontend/dist`):** Built via `esbuild` + `sass` (Hybrid FSD + Atomic SCSS Glassmorphism)

## Architecture & Pipeline Notes

- **Models Layout:** `models/ASR/ggml-small.bin` (Whisper) và `models/OCR/{det.onnx,rec.onnx,keys.txt}` (PaddleOCR ONNX).
- **Temp & Checkpoint Layout:** `<input_dir>/.tmp_<base_name>/{ASR,OCR,VLM}` + `merged_cues.json`.
- **Layer 1 (`core-ingestion`):** FFmpeg 16kHz mono WAV extraction, scene-cut detection, and `426x240` keyframe extraction.
- **Layer 2 (`core-perception`):** Modular `ocr/{shared, subtitles, captions, mod}.rs` (`pure-onnx-ocr` / `tract-onnx` 10fps subtitle with `vote_character_consensus`, gap-bridging, ±50ms padding + 5fps caption with >40% watermark filter & vertical column clustering), merged with native `whisper-rs` (`0.16`) ASR + DSP reverb monologue detection (`merge_ocr_and_asr_cues`), exporting `subtitles.zh.vtt`, `captions.zh.vtt`, and `asr.zh.vtt`.
- **Layer 3 (`core-ontology`):** TOML Genre Cartridges (`xianxia_tutien`, `historical_drama`, `modern_youth`) and one-way `DirectedRelationshipGraph` (`petgraph`).
- **Layer 4 (`core-vlm`):** Compact **TOON** (`id|spk|lst|ori|vi`) prompt & parser (with JSON fallback) across `GeminiVlmBackend`, `OpenAiCompatibleBackend`, `OllamaVlmBackend`, and `GlossaryFallbackBackend`, with rate-limit pacing, `429/503` backoff, and scene checkpointing.
- **Layer 5 (`core-qa`):** `PronounLinter` (role-swap guard + `UntranslatedChinese` Hanzi detector), CPS calculation, two-line wrapping, and `.vi.vtt` export.

## End-to-End Verification (`input/S02E001.mp4`)

- **Duration:** `138971 ms` (`~2m19s`).
- **Perception:** Modular 10fps subtitle + 5fps caption PaddleOCR ONNX (`1390` frames with progress logging) + Whisper ASR merged into `57` cues (matching millisecond boundaries like `00:00:00.450 --> 00:00:01.250` and multi-card `line:20%` captions).
- **Translation (`gemini-2.5-flash-lite` + `gemini-3-flash-preview` resume via checkpoint, TOON format):** All `5` scenes (`57/57` cues) translated cleanly to `output/S02E001.vi.vtt`.
