# Changelog

Tài liệu này ghi lại mọi thay đổi quan trọng của dự án **VisionSub Studio** theo chuẩn [Keep a Changelog 1.1.0](https://keepachangelog.com/vi/1.1.0/).

## [0.2.0] — 2026-11-29

### Thêm
- Tích hợp **Native Whisper ASR** (`whisper-rs = "0.16"`) trong `core-perception` kèm phân đoạn VAD năng lượng (`threshold = 0.018`, `hangover = 240ms`) và **token-level timestamps** (`set_token_timestamps(true)`, `set_split_on_word(true)`) để bắt mốc thời gian chính xác tới mili-giây.
- Thêm `extract_subtitle_strip` trong `core-ingestion` cắt dải phụ đề cứng đáy màn hình (`crop=iw:ih*0.22:0:ih*0.78`) gửi kèm ảnh toàn cảnh cho VLM sửa lỗi đồng âm ASR.
- Thêm `GeminiVlmBackend` (`gemini-2.5-flash` / `gemini-3-flash-preview`, `safetySettings: BLOCK_NONE`, tự động giãn cách request, backoff `429/503`, fallback số ảnh khi gặp `blockReason`) và `OpenAiCompatibleBackend` trong `core-vlm`.
- Thêm cơ chế **Scene Checkpoint & Resume** (`output/.work_<stem>/raw_cues.json`, `scene_XXX.json`) và nạp biến môi trường an toàn từ `.env` (`.gitignore` đã loại trừ `.env`).
- Thêm kiểm tra `QaLintError::UntranslatedChinese` trong `PronounLinter` (`core-qa`) để chặn hoàn toàn chữ Hán còn sót trong `vi_text`.

### Thay đổi
- Loại bỏ phụ thuộc gọi `reference/OCR/ocr-cli/ocr-cli.exe` khỏi pipeline chạy thật; thư mục `reference/` chỉ dùng để tham khảo kiến trúc.
- Chế độ mặc định chỉ xuất file `.vi.vtt` (kèm `line:90%` cho thoại) thay vì xuất thêm `.vi.srt`.
- Tối ưu kích thước keyframe `426x240` và timeout `900s` cho `OllamaVlmBackend`.

## [0.1.0] — 2026-11-28

### Thêm
- Khởi tạo Cargo Workspace gồm 7 crates: `core-types`, `core-ingestion`, `core-perception`, `core-ontology`, `core-vlm`, `core-qa`, và `desktop-app`.
- Thêm hệ thống **Genre Cartridges** động (`genres/xianxia_tutien.toml`, `genres/historical_drama.toml`, `genres/modern_youth.toml`).
- Thêm `DirectedRelationshipGraph` (`petgraph`), `SeriesStateStack`, và `ScenePresenceStack` trong `core-ontology` để khóa chiều xưng hô một chiều (`Speaker -> Listener`).
- Thêm `PronounLinter`, `calculate_cps`, `wrap_two_lines`, `export_vi_vtt`, `export_srt`, và `parse_vtt_cues` kèm property-based tests (`proptest`) trong `core-qa`.
- Thêm `compute_reverb_score` (DSP autocorrelation), `classify_speech_mode`, và bộ gọi `reference/OCR/ocr-cli/ocr-cli.exe` trong `core-perception`.
- Thêm `VramOrchestrator` (RAII `Drop`), `OllamaVlmBackend`, `GlossaryFallbackBackend`, và `translate_scene_with_qa` trong `core-vlm`.
- Thêm Local Axum Server + CLI runner (`vision-sub-studio --cli`) nhúng giao diện Hybrid FSD + Atomic SCSS Glassmorphism (`frontend/dist`) qua `rust-embed`.
