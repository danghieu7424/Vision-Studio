# Repository Review — VisionSub Studio

- **Version:** `0.8.0`
- **Format:** The changed OCR module passes `rustfmt --check --edition 2024`; the workspace check is blocked by existing formatting differences in `core-qa` and `core-types`.
- **Lint:** `core-perception` passes Clippy with the existing `core-types` `type_complexity` warning allowed. The strict command is blocked by that warning in unchanged `core-types`.
- **Release build (`cargo build --release -p desktop-app`):** Pass; Sherpa shared DLLs load at startup.
- **Tests:** `cargo test -p core-perception -j 1` passes 14/14 with default ASR features. The no-default-features run passed 7/7 in the prior verification. The full workspace suite was not run.
- **Security Audit (`cargo audit`):** 6 advisories for build-time `zip 2.6.1` (introduced by `sherpa-onnx-sys`) plus 3 unmaintained-crate warnings (`number_prefix`, `paste`, `ttf-parser`); audit is not clean.
- **Frontend Build (`frontend/dist`):** Built via `esbuild` + `sass` (Hybrid FSD + Atomic SCSS Glassmorphism)
- **Latest verification log:** `docs/reviews/2026-12-04-session-log.md` (OCR API and editor integration; no end-to-end video run performed).
- **Known env limitation:** `cargo test` cho crate link `ort` (`core-tts`, `core-demux`) hỏng ở môi trường Windows hiện tại (`LNK2038` MSVCRT mismatch, `LNK2005` duplicate symbols); release build đã qua ở lần xác minh trước, nhưng strict Clippy hiện bị chặn bởi lint có sẵn trong `core-types`. Unit test `core-demux` (DSP/limiter/freeze) đã viết nhưng chưa chạy được ở đây.

## Architecture & Pipeline Notes

- **Models Layout:** `models/ASR/ggml-small.bin` (Whisper) và `models/OCR/{det.onnx,rec.onnx,keys.txt}` (PaddleOCR ONNX).
- **Temp & Checkpoint Layout:** `<input_dir>/.tmp_<base_name>/{ASR,OCR,VLM}` + `merged_cues.json`.
- **Layer 1 (`core-ingestion`):** FFmpeg 16kHz mono WAV extraction, scene-cut detection, and `426x240` keyframe extraction.
- **Layer 2 (`core-perception`):** PaddleOCR 10fps subtitle + 5fps caption; Sherpa SenseVoice processes DeepFilterNet-cleaned vocals, while Whisper is opt-in (`[asr].whisper_enabled`, default `false`) to keep OCR timestamps authoritative and avoid long CPU transcription. Sherpa is retained as corroborating evidence, never merged as new subtitle cues. Recurrent OCR text is grouped across changing screen regions, then VLM-classified; only high-confidence overlay lines are removed, with original OCR and a JSON audit report retained.
- **Layer 3 (`core-ontology`):** TOML Genre Cartridges (`xianxia_tutien`, `historical_drama`, `modern_youth`) and one-way `DirectedRelationshipGraph` (`petgraph`).
- **Layer 4 (`core-vlm`):** Compact **TOON** (`id|spk|lst|ori|vi`) prompt & parser (with JSON fallback) across `GeminiVlmBackend`, `OpenAiCompatibleBackend`, `OllamaVlmBackend`, and `GlossaryFallbackBackend`, with rate-limit pacing, `429/503` backoff, and scene checkpointing.
- **Layer 5 (`core-qa`):** `PronounLinter` (role-swap guard + `UntranslatedChinese` Hanzi detector), CPS calculation, two-line wrapping, and `.vi.vtt` export.

- **Layer 6 (`core-tts` & `core-muxing` & `desktop-app`):** In-RAM VieNeu-TTS v3-Turbo (`Trúc Ly`, FFmpeg `atempo` max `1.3x` + `VideoFreezeSegment`, using available gaps before compression), FFmpeg freeze-frame stretch, `mkvmerge.exe` single-MKV muxing with default freeze-aligned mixed audio plus optional non-default freeze-aligned original audio, `config.toml` runner, and 9-key Gemini rotation (`.key.env`).
- **Layer 2b (`core-demux`, binary `demux` + `pipeline::build_dub_mix`):** FFmpeg demux (`ori/{audio_ori.wav,video_ori.mp4}`, optional `frames/`), in-process UVR MDX-Net 2-stem separation (`Kim_Vocal_2.onnx`, `ort` + `rustfft`, STFT 7680/1024/3072 bins, 256-frame chunks, `compensate 1.009`) cached as `.tmp_<stem>/Audio/{vocals.wav,background.wav}`, then a 3-stream mix (`1.1 / 0.15 / 1.2`) with tanh soft limiter, background ducking (`0.85`) and crossfaded background bridging over every freeze point; writes `output/<stem>.demux.mp4` + `Audio/mix_stats.json`. `vision-sub-studio --cli` calls `build_dub_mix` (reusing cached stems), keeps source audio as an optional track and muxes `Audio/mix.aac` as the default audio track. Evaluation: `docs/reviews/2026-11-29-demux-evaluate.md`.

## End-to-End Verification (`input/S02E001.mp4`)

- **Duration:** `138971 ms` (`~2m19s`).
- **Perception & Translation:** `57` cues (`line:20%` captions + `line:90%` dialogue) via modular 10fps/5fps OCR + Whisper ASR + Gemini TOON.
- **TTS & Muxing (`config.toml`):** Synthesized `52` dialogue cues in RAM (`Trúc Ly`), stretched video at `13` freeze points, muxed via `mkvmerge.exe` into `output/S02E001.mkv` (plus `.tmp_S02E001/TTS/{Batch/, align.aac, tts_align.log}`).
