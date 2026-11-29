# 2026-11-29 — Đánh giá bước Demux + tách stem (core-demux 0.6.0)

## Phạm vi
- Input: `input/S02E001.mp4` (HEVC 44.1 kHz AAC stereo, 138 971 ms).
- Model: `reference/models/Kim_Vocal_2.onnx` (UVR MDX-Net, n_fft 7680 / hop 1024 /
  dim_f 3072 / dim_t 256 / compensate 1.009).
- Dub: `input/.tmp_S02E001/TTS/align.aac` (52 cue, đã cộng 455 ms freeze).
- Freeze: `input/.tmp_S02E001/TTS/freezes.json` (3 điểm, tổng 455 ms).
- Tham số mix: dub 1.1 / giọng gốc 0.15 / nhạc nền 1.2, ducking 0.85, limiter knee 0.9.

## Lệnh chạy
```bash
PATH="$PWD/models/TTS:$PATH" ./target/release/demux.exe \
  --input input/S02E001.mp4 --output output --force-separate
```

## Thời gian (CPU, 4 luồng ONNX)
| Bước | Thời gian |
| --- | --- |
| Demux (audio + strip video, cache miss) | ~0.3 s |
| Resample 44.1 kHz stereo | ~0.2 s |
| Tách stem MDX-Net (139 s audio, 25 chunk) | 92.8 s |
| Mix 3 luồng + limiter (13.9 M mẫu) | ~0.5 s |
| Stretch video (đã cache) + mux preview | ~2 s |
| **Tổng (không tính mux)** | **~97 s** |

## Kết quả tách stem (volumedetect, mean_volume)
| Cửa sổ | Nội dung | `vocals.wav` | `background.wav` |
| --- | --- | --- | --- |
| 35.0 s +7 s | không thoại (nhạc/SFX) | −27.9 dB | −9.0 dB |
| 47.4 s +4 s | không thoại (nhạc/SFX) | −33.5 dB | −10.3 dB |
| 62.5 s +3.8 s | có thoại | −14.8 dB | −23.1 dB |

→ Giọng thoại tập trung ở `vocals`, nhạc/SFX giữ nguyên ở `background`; rò rỉ giọng sang
background đo được thấp (chênh 13–23 dB giữa hai cửa sổ).

## Kết quả mix (`Audio/mix_stats.json`)
| Chỉ số | Giá trị |
| --- | --- |
| `duration_ms` | 139 455 (= 138 971 + 455 freeze) |
| `peak_before_limiter` | 1.204 |
| `peak_after_limiter` | 0.9995 |
| `samples_over_0dbfs` | 12 860 / ~12.3 M mẫu kênh |
| `rms_dub` / `rms_original_vocals` / `rms_background` / `rms_mix` | 0.052 / 0.160 / 0.176 / 0.214 |
| `duck_active_ratio` | 53.5 % |

## Kết quả file
| File | Thông số |
| --- | --- |
| `output/S02E001.demux.mp4` | h264 copy + AAC 48 kHz, video 139.433 s / audio 139.413 s |
| `.tmp_S02E001/Audio/vocals.wav`, `background.wav`, `mix.wav` | 44.1 kHz stereo f32 |

## Hạn chế của lần đo
- Không có thiết bị/đầu ra âm thanh để nghe trực tiếp; đánh giá chất lượng dựa trên năng lượng
  từng cửa sổ, đỉnh/RMS và độ dài timeline (không phải kiểm thử cảm thụ).
- Chưa so khớp mẫu (SNR/cosine) với UVR gốc vì máy không có Python/onnxruntime tham chiếu.
- `cargo test` cho crate dùng `ort` không link được trong môi trường này (`LNK2005` MSVCPRT/LIBCMT,
  lỗi có sẵn ở `core-tts`); unit test đã được viết và clippy duyệt nhưng chưa chạy được.
