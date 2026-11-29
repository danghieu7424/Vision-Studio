# VisionSub Studio

Ứng dụng dịch phụ đề video đa phương thức đóng gói Local-First bằng Rust + Axum + Hybrid FSD/Atomic SCSS Glassmorphism.

## Cấu trúc Workspace

| Crate / Thư mục | Chức năng |
| --- | --- |
| `crates/core-types` | Kiểu dữ liệu dùng chung (`RawSubtitleCue`, `SceneChunk`, `DirectedPronounEdge`, `TranslatedCue`, `FinalSubtitleCue`) |
| `crates/core-ingestion` | `ffmpeg`/`ffprobe`: đo thời lượng, tách audio 16kHz mono, phát hiện chuyển cảnh, gom `SceneChunk` |
| `crates/core-perception` | Phân tích độ vang DSP (`compute_reverb_score`), phân loại thoại (`InnerMonologue`, `CrowdChorus`, `OffScreen`, `NarratorSystem`), gọi `ocr-cli.exe` |
| `crates/core-ontology` | Đồ thị quan hệ có hướng (`petgraph`), nạp `genres/*.toml`, `SeriesStateStack` (hồi ức), `ScenePresenceStack` |
| `crates/core-vlm` | `VramOrchestrator` (RAII giải phóng VRAM tuần tự), `OllamaVlmBackend`, `GlossaryFallbackBackend`, vòng lặp QA-retry |
| `crates/core-qa` | `PronounLinter` chống đảo vai xưng hô, tính CPS, ngắt 2 dòng, xuất `.vi.vtt` & `.vi.srt` |
| `crates/core-demux` | Demux FFmpeg (`ori/audio_ori.wav`, `ori/video_ori.mp4`, frames), tách 2 stem UVR MDX-Net (`ort` + `rustfft`), mix 3 luồng + soft limiter + ducking + nối nền qua freeze-frame; `build_dub_mix` được pipeline `--cli` dùng để xuất track Thuyết minh stereo |
| `crates/desktop-app` | Binary `vision-sub-studio` (Axum Web-UI + `rust-embed` + chế độ `--cli`) |
| `frontend/` | Giao diện Web Hybrid FSD + Atomic Design + SCSS Glassmorphism (`esbuild` + `sass`) |
| `genres/` | Gói cấu hình thể loại động `.toml` |

## Yêu cầu môi trường (Windows)

- Rust toolchain (`rustc` / `cargo` edition 2024)
- `ffmpeg` và `ffprobe` trong `PATH`
- Node.js + npm (để biên dịch `frontend/dist`)
- Tùy chọn: `reference/OCR/ocr-cli/ocr-cli.exe` (OCR hardsub) và Ollama (`qwen2.5vl:3b`) cho suy luận VLM cục bộ
- Tùy chọn: `models/Demux/Kim_Vocal_2.onnx` (hoặc trỏ `--model`) cho bước tách stem; fallback `reference/models/Kim_Vocal_2.onnx`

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
```

## Giới hạn hiện tại

- `core-vlm` sử dụng `OllamaVlmBackend` (HTTP) hoặc `GlossaryFallbackBackend` (khi không có VLM server); tích hợp `llama-cpp-2` / `whisper-rs` trực tiếp chưa bật trong bản build mặc định để tránh phụ thuộc `libclang`/CUDA SDK khi biên dịch.
- `core-perception` sử dụng DSP autocorrelation + `reference/OCR/ocr-cli/ocr-cli.exe` cho hardsub; chưa nhúng trực tiếp trọng số TalkNet/SCRFD ONNX vào binary.
