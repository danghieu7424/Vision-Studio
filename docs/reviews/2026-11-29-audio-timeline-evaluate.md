# 2026-11-29 — Đánh giá đồng bộ timeline audio/MKV

## Phạm vi và nguồn

- Input: `input/S02E001.mp4`, thời lượng pipeline `138 971 ms`.
- Freeze manifest: `input/.tmp_S02E001/TTS/freezes.json`.
- Các freeze: `78 050 ms + 100 ms`, `78 750 ms + 231 ms`, `79 850 ms + 124 ms`; tổng `455 ms`.
- Cấu hình mix tại lần chạy: dub `1.2`, original vocal `0.1`, background `0.8`, ducking tắt.
- Pipeline dùng stem `Audio/vocals.wav` và `Audio/background.wav`; original vocal nằm trong mix với gain `0.1`, phần nền được nối qua freeze, dub đã có cumulative freeze trên timeline.

## Kết quả xác minh

| Hạng mục | Kết quả | Đánh giá |
| --- | --- | --- |
| Audio track trước sửa | 2 track: `Âm thanh gốc` + `Thuyết minh` | Track nguồn riêng còn nguyên gain; có thể phát chồng với mix |
| Audio track sau sửa | 1 AAC track: `Thuyết minh` | Đạt yêu cầu một audio mix duy nhất |
| `Audio/mix.wav` duration | `139.455986 s` (`mix_stats`: `139 455 ms`) | AAC dub đã decode có độ dài nhỉnh hơn timeline lý thuyết `138.971 + 0.455 = 139.426 s` do AAC frame granularity |
| `Audio/mix.aac` decoded | `ffmpeg` báo `00:02:19.45` khi giải mã tới EOF | Phù hợp với mix WAV; raw AAC `ffprobe` duration được ước tính từ bitrate và không đáng tin để so |
| Video-only file sau stretch (`ffprobe`) | `139.454331 s` | Chênh khoảng `1.7 ms` so với container duration |
| MKV container (`ffprobe`) | `139.456 s` | Audio/video/subtitle nằm trong cùng container; container duration khớp mix WAV trong khoảng `0.02 ms` |
| Phụ đề trong MKV | Việt + Trung; cue Việt sau freeze có timestamp dịch cộng dồn | Có trong output |
| Build | `cargo build --release -p desktop-app` | Pass |
| Format / lint | `cargo fmt --all -- --check`; `cargo clippy --workspace --all-targets -- -D warnings` | Pass |
| Workspace tests | `cargo test --workspace` | Không link được test binaries dùng `ort`: MSVC `LNK2038` runtime mismatch và `LNK2005` duplicate symbols; focused `core-muxing` + `desktop-app` test targets pass, 0 tests defined |

**Total:** MKV sau sửa có đúng một audio track; mix AAC, video freeze-stretched và hai phụ đề cùng được mux. Mix WAV dài `139.455986 s`, video freeze-stretched `139.454331 s`, MKV container `139.456 s`; sai khác tối đa khoảng `1.7 ms` giữa video/container.

## Lệnh xác minh

```powershell
.\target\release\vision-sub-studio.exe --cli
ffprobe -v error -show_entries format=duration -show_entries stream=index,codec_type,codec_name,duration:stream_tags=language,title -of json output/S02E001.mkv
ffprobe -v error -show_entries stream=duration,duration_ts,time_base,sample_rate,channels -of json input/.tmp_S02E001/Audio/mix.wav
ffmpeg -hide_banner -i input/.tmp_S02E001/Audio/mix.aac -f null NUL
cargo fmt --all -- --check
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo audit
```

`ffprobe` xác nhận stream audio duy nhất có language `vie`, title `Thuyết minh`; stream còn lại là video và hai subtitle. `ffprobe` trên AAC ADTS trần ước tính duration theo bitrate nên có thể báo dài sai; duration decoded ở trên lấy từ FFmpeg decode-to-EOF. Không có bản hash trước lần chạy để đối chiếu byte-identical input; pipeline chỉ đọc video nguồn và ghi artifacts vào `.tmp_S02E001/` cùng `output/S02E001.mkv`. Không tạo scratch directory riêng.

## Giới hạn đánh giá

- Chưa có nghe kiểm thử chủ quan; đánh giá này dựa trên stream inventory, freeze manifest, thời lượng và timestamp artifacts.
- AAC đóng gói theo frame nên mix WAV/AAC có thể dài hơn target timeline một phần của frame AAC; MKV mux timestamp cho thấy container/video lệch dưới 2 ms trong lần đánh giá này.
