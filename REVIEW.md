# Repository Review — VisionSub Studio

- **Version:** `0.2.0`
- **Format (`cargo fmt --all -- --check`):** Pass
- **Lint (`cargo clippy --workspace --all-targets -- -D warnings`):** Pass (0 warnings)
- **Tests (`cargo test --workspace`):** 8/8 unit & property-based tests passing (`core-ingestion`: 1, `core-ontology`: 2, `core-perception`: 2, `core-qa`: 3)
- **Security Audit (`cargo audit`):** Pass (0 vulnerabilities across 271 crate dependencies)
- **Frontend Build (`frontend/dist`):** Built via `esbuild` + `sass` (Hybrid FSD + Atomic SCSS Glassmorphism)

## Architecture & Pipeline Notes

- **Layer 1 (`core-ingestion`):** FFmpeg 16kHz mono WAV extraction, scene-cut detection, `426x240` keyframe extraction, and bottom-22% subtitle strip extraction (`extract_subtitle_strip`) for VLM OCR correction.
- **Layer 2 (`core-perception`):** Native `whisper-rs` (`0.16`, CPU `ggml-small.bin`) with energy VAD (`0.018` threshold, `240ms` hangover) + token-level timestamps (`set_token_timestamps(true)`), DSP reverb detection, and speech-mode classification. No runtime dependency on `reference/`.
- **Layer 3 (`core-ontology`):** TOML Genre Cartridges (`xianxia_tutien`, `historical_drama`, `modern_youth`) and one-way `DirectedRelationshipGraph` (`petgraph`).
- **Layer 4 (`core-vlm`):** `GeminiVlmBackend` (default when `GEMINI_API_KEY` is set in `.env`), `OpenAiCompatibleBackend`, `OllamaVlmBackend` (`qwen2.5vl:3b`), and `GlossaryFallbackBackend` with rate-limit pacing, `429/503` backoff, and scene-level JSON checkpoint/resume.
- **Layer 5 (`core-qa`):** `PronounLinter` (role-swap guard + `UntranslatedChinese` Hanzi detector), CPS calculation, two-line wrapping, and `.vi.vtt` export.
- **Layer 6 (`desktop-app`):** Single binary serving Local Axum Web UI + CLI mode (`--cli`), outputting `.vi.vtt`.

## End-to-End Verification (`input/S02E001.mp4`)

- **Duration:** `138971 ms` (`~2m19s`).
- **Backend:** `gemini-2.5-flash` with Whisper ASR + bottom subtitle strips.
- **Result:** `65/65` cues translated cleanly into Vietnamese in `output/S02E001.vi.vtt` (~3.5 minutes end-to-end, with ASR homophones corrected from the cropped subtitle strips).
