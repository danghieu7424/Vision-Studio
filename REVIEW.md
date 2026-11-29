# Repository Review — VisionSub Studio

- **Version:** `0.6.0`
- **Format (`cargo fmt --all -- --check`):** Pass
- **Lint (`cargo clippy --workspace --all-targets -- -D warnings`):** Pass (0 warnings)
- **Tests (`cargo test --workspace`):** 26/26 unit & property-based tests passing (`core-ingestion`: 1, `core-ontology`: 2, `core-perception`: 4, `core-qa`: 3, `core-tts`: 16)
- **Security Audit (`cargo audit`):** Pass (0 vulnerabilities across 542 crate dependencies)
- **Frontend Build (`frontend/dist`):** Built via `esbuild` + `sass` (Hybrid FSD + Atomic SCSS Glassmorphism)
- **Known env limitation:** `cargo test` cho crate link `ort` (`core-tts`, `core-demux`) hỏng ở môi trường Windows hiện tại (`LNK2005` MSVCPRT/LIBCMT); clippy `-D warnings` và build `--release` đều pass, unit test `core-demux` (DSP/limiter/freeze) đã viết nhưng chưa chạy được ở đây.

## Architecture & Pipeline Notes

- **Models Layout:** `models/ASR/ggml-small.bin` (Whisper) và `models/OCR/{det.onnx,rec.onnx,keys.txt}` (PaddleOCR ONNX).
- **Temp & Checkpoint Layout:** `<input_dir>/.tmp_<base_name>/{ASR,OCR,VLM}` + `merged_cues.json`.
- **Layer 1 (`core-ingestion`):** FFmpeg 16kHz mono WAV extraction, scene-cut detection, and `426x240` keyframe extraction.
- **Layer 2 (`core-perception`):** Modular `ocr/{shared, subtitles, captions, mod}.rs` (`pure-onnx-ocr` / `tract-onnx` 10fps subtitle with `vote_character_consensus`, gap-bridging, ±50ms padding + 5fps caption with >40% watermark filter & vertical column clustering), merged with native `whisper-rs` (`0.16`) ASR + DSP reverb monologue detection (`merge_ocr_and_asr_cues`), exporting `subtitles.zh.vtt`, `captions.zh.vtt`, and `asr.zh.vtt`.
- **Layer 3 (`core-ontology`):** TOML Genre Cartridges (`xianxia_tutien`, `historical_drama`, `modern_youth`) and one-way `DirectedRelationshipGraph` (`petgraph`).
- **Layer 4 (`core-vlm`):** Compact **TOON** (`id|spk|lst|ori|vi`) prompt & parser (with JSON fallback) across `GeminiVlmBackend`, `OpenAiCompatibleBackend`, `OllamaVlmBackend`, and `GlossaryFallbackBackend`, with rate-limit pacing, `429/503` backoff, and scene checkpointing.
- **Layer 5 (`core-qa`):** `PronounLinter` (role-swap guard + `UntranslatedChinese` Hanzi detector), CPS calculation, two-line wrapping, and `.vi.vtt` export.

- **Layer 6 (`core-tts` & `core-muxing` & `desktop-app`):** In-RAM VieNeu-TTS v3-Turbo (`Trúc Ly`, WSOLA max `1.3x` + `VideoFreezeSegment`), FFmpeg freeze-frame stretch, `mkvmerge.exe` single-MKV muxing, `config.toml` runner, and 9-key Gemini rotation (`.key.env`).
- **Layer 2b (`core-demux`, binary `demux` + `pipeline::build_dub_mix`):** FFmpeg demux (`ori/{audio_ori.wav,video_ori.mp4}`, optional `frames/`), in-process UVR MDX-Net 2-stem separation (`Kim_Vocal_2.onnx`, `ort` + `rustfft`, STFT 7680/1024/3072 bins, 256-frame chunks, `compensate 1.009`) cached as `.tmp_<stem>/Audio/{vocals.wav,background.wav}`, then a 3-stream mix (`1.1 / 0.15 / 1.2`) with tanh soft limiter, background ducking (`0.85`) and crossfaded background bridging over every freeze point; writes `output/<stem>.demux.mp4` + `Audio/mix_stats.json`. `vision-sub-studio --cli` now calls `build_dub_mix` (reusing cached stems) and muxes `Audio/mix.aac` as the `Thuyết minh` track, so the MKV dub is stereo 48 kHz with background music instead of the dry mono `align.aac`. Evaluation: `docs/reviews/2026-11-29-demux-evaluate.md`.

## End-to-End Verification (`input/S02E001.mp4`)

- **Duration:** `138971 ms` (`~2m19s`).
- **Perception & Translation:** `57` cues (`line:20%` captions + `line:90%` dialogue) via modular 10fps/5fps OCR + Whisper ASR + Gemini TOON.
- **TTS & Muxing (`config.toml`):** Synthesized `52` dialogue cues in RAM (`Trúc Ly`), stretched video at `13` freeze points, muxed via `mkvmerge.exe` into `output/S02E001.mkv` (plus `.tmp_S02E001/TTS/{Batch/, align.aac, tts_align.log}`).
