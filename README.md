# VisionSub Studio

Ứng dụng dịch phụ đề video đa phương thức đóng gói Local-First bằng Rust; TUI là giao diện mặc định, Web UI Axum có thể mở bằng `--web`.

## Cấu trúc Workspace

| Crate / Thư mục | Chức năng |
| --- | --- |
| `crates/core-types` | Kiểu dữ liệu dùng chung (`RawSubtitleCue`, `SceneChunk`, `DirectedPronounEdge`, `TranslatedCue`, `FinalSubtitleCue`) |
| `crates/core-ingestion` | `ffmpeg`/`ffprobe`: đo thời lượng, tách audio 16kHz mono, phát hiện chuyển cảnh, gom `SceneChunk` |
| `crates/core-perception` | PaddleOCR ONNX và API OCR-only; feature `asr` mặc định bật Whisper/Sherpa SenseVoice VAD cùng OCR-window trên stem vocals đã khử nhiễu; phân tích độ vang DSP; nhóm recurrence watermark không gộp cue |
| `crates/core-ontology` | Đồ thị quan hệ có hướng (`petgraph`), nạp `genres/*.toml`, `SeriesStateStack` (hồi ức), `ScenePresenceStack` |
| `crates/core-vlm` | `VramOrchestrator` (RAII giải phóng VRAM tuần tự), `OllamaVlmBackend`, `GlossaryFallbackBackend`, vòng lặp QA-retry |
| `crates/core-qa` | `PronounLinter` chống đảo vai xưng hô, tính CPS, ngắt 2 dòng, xuất `.vi.vtt` & `.vi.srt` |
| `crates/core-demux` | Demux FFmpeg (`ori/audio_ori.wav`, `ori/video_ori.mp4`, frames), tách 2 stem UVR MDX-Net (`ort` + `rustfft`), mix 3 luồng + soft limiter + ducking + nối nền qua freeze-frame; `build_dub_mix` được pipeline `--cli` dùng để xuất track Thuyết minh stereo |
| `crates/tui` | `tui`: widgets TUI dùng chung, live logs, sticky follow, scrollbar, progress, màu và icon |
| `crates/desktop-app` | Binary `vss` (TUI mặc định, Web UI với `--web`, chế độ headless với `--cli`) |
| `frontend/` | Giao diện Web Hybrid FSD + Atomic Design + SCSS Glassmorphism (`esbuild` + `sass`) |
| `genres/` | Gói cấu hình thể loại động `.toml` |

## Yêu cầu môi trường (Windows)

- Rust toolchain (`rustc` / `cargo` edition 2024)
- `ffmpeg` và `ffprobe` trong `PATH`
- Node.js + npm (chỉ cần để biên dịch `frontend/dist` cho giao diện Web UI `--web`)
- Tùy chọn: `reference/OCR/ocr-cli/ocr-cli.exe` (OCR hardsub) và Ollama (`qwen2.5vl:3b`) cho suy luận VLM cục bộ
- Tùy chọn: `models/Demux/Kim_Vocal_2.onnx` (hoặc trỏ `--model`) cho bước tách stem; fallback `reference/models/Kim_Vocal_2.onnx`
- `reference/models/deepfilter/deep-filter.exe` (hoặc `DEEP_FILTER_BIN`) để khử nhiễu `Audio/vocals.wav` trước ASR; Whisper mặc định tắt (`[asr].whisper_enabled = false`) để giữ OCR làm mốc thời gian và tránh bước CPU dài, chỉ bật khi cần Whisper căn/bổ sung thoại. Sherpa được cấu hình riêng bằng `[asr].sherpa_enabled`.
- Sherpa SenseVoice tải `model.int8.onnx` và `tokens.txt` lần đầu vào `models/ASR/sherpa-sensevoice/`; cần truy cập Hugging Face khi tải lần đầu. Ngôn ngữ mặc định tự nhận diện, có thể cấu hình `[asr].sherpa_language`.

## Lệnh kiểm tra & chạy

```powershell
# Biên dịch Frontend
Push-Location frontend; npm install; npm run build; Pop-Location

# Kiểm tra format, test, lint và bảo mật
cargo fmt --all -- --check
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo audit

# Bước Demux + tách stem + mix nghe thử -> output/<stem>.demux.mp4
cargo run -p core-demux --release --bin demux -- --input input/S02E001.mp4 --output output

# Chạy CLI test trên thư mục input -> output
# (track Thuyết minh trong .mkv = mix 3 luồng stereo từ core-demux, dùng cache stem trong .tmp_<stem>/Audio/)
cargo run --package desktop-app -- --cli --input input/S02E001.mp4 --output output --genre xianxia_tutien

# Chạy TUI theo cấu hình trong config.toml (mặc định khi mở ứng dụng)
cargo run --release --package desktop-app

# Cài binary ngắn `vss` vào Cargo bin để gọi từ PATH
cargo install --path crates/desktop-app --bin vss
```

## Chạy chỉ tạo phụ đề dịch.

```powershell
.\target\release\vss.exe --cli `
  --input "input\橙橙小爱" `
  --output "input\橙橙小爱" `
  --no-tts `
  --no-mux
```

## Sơ đồ xử lý

Xem [sơ đồ đối chiếu OCR–ASR và pipeline tổng thể](./docs/pipeline-overview.md), bao gồm vai trò của Sherpa/Whisper và các file trung gian cần kiểm tra.

## TTS và timeline

TTS có thể tăng tốc đến `1.5x`, nhưng video và cue vẫn bám timeline gốc ở tốc độ `1x`; hệ thống không chèn freeze ở giữa video chỉ để vừa một câu thoại. Nếu câu vẫn dài hơn slot sau khi chạm trần, `TTS/tts_align.log` ghi rõ phần overrun và các câu được trộn trên cùng timeline bằng float rồi soft-limit. Nếu TTS cuối tập vượt thời lượng video, mix giữ nguyên phần audio đó; track audio có thể dài hơn track video.

## Giới hạn hiện tại

- Bộ lọc watermark chỉ xét OCR ở track caption `line:20%`; track subtitle thoại `line:90%` không được đưa vào danh sách để xóa. VLM chỉ xóa dòng caption được phân loại overlay với độ tin cậy cao; cue gốc, cue một ký tự và các dòng còn lại trong cùng cue được giữ nguyên. Kết quả kèm `OCR/caption_filter_report.json`.
- Blind inference v0.5 trên EP06 là đầu ra của mô hình đa phương thức, không phải lần chạy OCR: `UTT` là thoại và `TXT` là text màn hình. Dùng `OCR/subtitles.zh.vtt`, `OCR/captions.zh.vtt` cùng `OCR/caption_filter_report.json` để xác nhận một dòng là subtitle hay watermark; không suy luận nhãn OCR từ artifact train/inference.
- Sherpa/Whisper là các nguồn chứng cứ; Whisper không được gộp thành cue cuối, còn Whisper có thể bổ sung cue thoại chưa có OCR. Whisper mặc định không chạy; bật bằng `[asr].whisper_enabled = true` khi cần. ASR vẫn có thể nhầm từ đồng âm, nên kết quả phải được đối chiếu OCR/ngữ cảnh.
- Đối chiếu Sherpa theo cửa sổ thời gian subtitle OCR đang ở chế độ thử nghiệm và mặc định tắt; bật `[asr].ocr_window_sherpa_enabled = true` hoặc `--ocr-window-sherpa`. Kết quả được lưu trong `.tmp_<video>/ASR/sherpa_ocr_windows.json` và trường `sherpa_ocr_window` của cross-check; nó không tự sửa cue và không được dùng để lọc caption/watermark.
- Windows `cargo test --workspace` hiện có thể thất bại khi linker trộn runtime MSVC tĩnh/động từ các phụ thuộc native `core-tts`/`ort`; `cargo check` và strict Clippy là cổng kiểm tra riêng, không thay thế việc chạy thử bản release.
