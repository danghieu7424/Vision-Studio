# Kiểm tra Sherpa và lọc caption — 2026-11-29

## Phạm vi

Tích hợp Sherpa SenseVoice làm chứng cứ ASR độc lập trên `Audio/vocals.wav` sau DeepFilterNet; giữ Whisper và OCR cue riêng, không gộp cue Sherpa vào phụ đề cuối. Bổ sung nhóm OCR lặp bất kể vị trí, VLM phân loại overlay, lọc theo từng dòng và lưu báo cáo JSON.

Không chạy end-to-end trên video hoặc gọi VLM/API trong phiên kiểm tra này. Không sửa dữ liệu đầu vào/reference và không tạo thư mục scratch.

## Kiểm tra đã chạy

| Lệnh | Kết quả |
| --- | --- |
| `cargo fmt --all -- --check` | Pass |
| `cargo check -p core-perception -p desktop-app` | Pass |
| `cargo build --release -p desktop-app` | Pass; tạo binary và hai DLL Sherpa shared |
| Release startup smoke test (`--cli --input __verification_missing__.mp4`) | Config/DLL nạp được; dừng đúng tại `ffprobe` vì file probe không tồn tại |
| `cargo clippy --workspace --all-targets -- -D warnings` | Pass, 0 warning |
| `cargo test -p core-perception --lib` | Pass, 9/9 |
| `cargo test --workspace` | Fail ở bước link test `core-tts`; MSVC báo trùng symbol/runtime tĩnh-động từ phụ thuộc native |
| `cargo audit` | Fail: 6 advisory cho `zip 2.6.1` (Sherpa build dependency), thêm 3 cảnh báo crate không được duy trì |
| `graphify update .` | Pass; cập nhật graph (sau cùng: 693 node / 1446 edge) |

Test perception xác nhận nhóm text lặp qua các vùng OCR, không đưa cue một ký tự vào candidate và giữ cue khi lọc theo dòng. Chưa có kết quả độ chính xác trên video thực; báo cáo này không đưa ra tuyên bố benchmark.

## Giới hạn còn lại

- Cần chạy thử trên video mục tiêu để đánh giá phân loại overlay và kiểm tra nội dung của `caption_filter_report.json`, `asr_ocr_crosscheck.json`.
- Môi trường build bị chặn bởi lỗi linker test native hiện có; audit mới phát hiện advisory cho dependency build của Sherpa. Không bỏ qua advisory.
