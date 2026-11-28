# Changelog

Tài liệu này ghi lại mọi thay đổi quan trọng của dự án **VisionSub Studio** theo chuẩn [Keep a Changelog 1.1.0](https://keepachangelog.com/vi/1.1.0/).

## [0.1.0] — 2026-11-28

### Thêm
- Khởi tạo Cargo Workspace gồm 7 crates: `core-types`, `core-ingestion`, `core-perception`, `core-ontology`, `core-vlm`, `core-qa`, và `desktop-app`.
- Thêm hệ thống **Genre Cartridges** động (`genres/xianxia_tutien.toml`, `genres/historical_drama.toml`, `genres/modern_youth.toml`).
- Thêm `DirectedRelationshipGraph` (`petgraph`), `SeriesStateStack`, và `ScenePresenceStack` trong `core-ontology` để khóa chiều xưng hô một chiều (`Speaker -> Listener`).
- Thêm `PronounLinter`, `calculate_cps`, `wrap_two_lines`, `export_vi_vtt`, `export_srt`, và `parse_vtt_cues` kèm property-based tests (`proptest`) trong `core-qa`.
- Thêm `compute_reverb_score` (DSP autocorrelation), `classify_speech_mode`, và bộ gọi `reference/OCR/ocr-cli/ocr-cli.exe` trong `core-perception`.
- Thêm `VramOrchestrator` (RAII `Drop`), `OllamaVlmBackend`, `GlossaryFallbackBackend`, và `translate_scene_with_qa` trong `core-vlm`.
- Thêm Local Axum Server + CLI runner (`vision-sub-studio --cli`) nhúng giao diện Hybrid FSD + Atomic SCSS Glassmorphism (`frontend/dist`) qua `rust-embed`.
