# Tổng quan pipeline và đối chiếu OCR–ASR

## OCR đối chiếu với Sherpa/Whisper như thế nào?

```mermaid
flowchart LR
    V["Video"] --> OCR["PaddleOCR ONNX"]
    OCR --> SUB["Subtitle thoại<br/>line:90%"]
    OCR --> CAP["Caption chữ trên màn hình<br/>line:20%"]

    V --> AUDIO["Tách audio / vocals"]
    AUDIO --> CLEAN["Khử nhiễu<br/>mono 16 kHz"]
    CLEAN --> SH["Sherpa SenseVoice<br/>tùy chọn"]
    CLEAN --> WH["Whisper<br/>tắt mặc định"]
    SUB --> OCRWIN["Sherpa theo cửa sổ OCR<br/>opt-in: ocr_window_sherpa_enabled"]
    CLEAN --> OCRWIN
    SUB --> CHECK["Đối chiếu theo thời gian"]
    OCRWIN --> CHECK
    CAP --> CHECK
    SH --> CHECK
    WH --> CHECK
    CHECK --> REPORT["ASR/asr_ocr_crosscheck.json"]

    CAP --> FILTER["Xét watermark lặp<br/>chỉ trên line:20%"]
    SH --> EVIDENCE["Gắn ASR làm chứng cứ<br/>vào cue OCR trùng thời gian"]
    WH --> EVIDENCE
    FILTER --> EVIDENCE
    EVIDENCE --> MERGE["Ghép OCR với Whisper<br/>Sherpa không tự thêm cue"]
    WH --> MERGE
    MERGE --> TRANSLATE["Chia cảnh và dịch"]
```

- OCR là nguồn chữ và mốc thời gian chính cho subtitle in sẵn. `line:90%` là track thoại; `line:20%` là track caption/overlay.
- Sherpa VAD và Whisper nghe trên vocal đã khử nhiễu, sau đó được so với từng cue OCR theo phần thời gian giao nhau. Báo cáo lưu cue ASR có overlap thời gian lớn nhất, số mili-giây overlap và `text_overlap_ratio` xấp xỉ.
- Lượt Sherpa theo cửa sổ OCR là opt-in và chỉ xử lý cue thoại `line:90%`; chunk có padding được gộp nếu chồng lấn, timestamp kết quả quy về timeline vocal. Bật bằng `[asr].ocr_window_sherpa_enabled = true` hoặc `--ocr-window-sherpa`; điều chỉnh khoảng đệm bằng `[asr].ocr_window_padding_ms` hoặc `--ocr-window-padding-ms`.
- Kết quả OCR-window được lưu trong `ASR/sherpa_ocr_windows.json`, VTT để kiểm tra trong `ASR/sherpa_ocr_windowed.vtt`, và cross-check tại trường `sherpa_ocr_window`. Kết quả này không tự sửa OCR, không được trộn vào cue phụ đề cuối và không tham gia lọc `line:20%` caption/watermark.
- `text_overlap_ratio` chỉ là chỉ báo ký tự đơn giản, không phải CER, căn chỉnh từ, hay kết quả bỏ phiếu giữa các mô hình. Báo cáo đối chiếu không tự sửa OCR.
- ASR được gắn vào cue OCR làm chứng cứ cho bước phân loại/dịch. Sherpa không được đưa thành cue phụ đề cuối. Khi bật Whisper, Whisper có thể bổ sung cue tiếng Trung không có OCR trùng thời gian; cue OCR vẫn giữ văn bản và thời gian gốc.
- Bộ lọc watermark chỉ xét các ứng viên lặp ở track caption `line:20%`; track thoại `line:90%` không nằm trong tập ứng viên để xóa.
- Sherpa và Whisper có thể tắt/mở độc lập trong `[asr]`. Whisper mặc định tắt; bật Sherpa bằng `sherpa_enabled = true`.

## Pipeline tổng thể

```mermaid
flowchart TD
    INPUT["Video đầu vào + cấu hình thể loại"]
    PROBE["Đọc thời lượng và phát hiện cảnh"]
    OCR["OCR riêng 2 track<br/>subtitles.zh.vtt / captions.zh.vtt"]
    ASR["ASR tùy chọn<br/>tách vocal → khử nhiễu → Sherpa/Whisper"]
    VERIFY["Lập cross-check OCR–ASR<br/>và lọc watermark caption"]
    MERGE["Giữ OCR làm nguồn chính<br/>Whisper có thể bổ sung thoại thiếu"]
    CHUNK["Chia cue theo cảnh / giới hạn kích thước<br/>lấy keyframe"]
    VLM["VLM dịch theo scene<br/>có genre, quan hệ nhân vật, ASR evidence"]
    QA["QA: đối chiếu cue ID, độ đầy đủ,<br/>ngôn ngữ và xưng hô; retry khi lỗi"]
    VTT["Xuất phụ đề .vi.vtt và .zh.vtt"]
    TTS{"Bật TTS?"}
    DUB["TTS tối đa 1.5x trên timeline gốc<br/>giữ audio tail nếu dài hơn video"]
    MUX{"Bật mux?"}
    MKV["Đóng gói MKV<br/>video + audio mix + phụ đề"]
    VIOUT["Xuất .vi.vtt"]

    INPUT --> PROBE
    PROBE --> OCR
    PROBE --> ASR
    OCR --> VERIFY
    ASR --> VERIFY
    VERIFY --> MERGE
    MERGE --> CHUNK
    CHUNK --> VLM
    VLM --> QA
    QA --> VTT
    VTT --> TTS
    TTS -- "Có" --> DUB
    TTS -- "Không" --> MUX
    DUB --> MUX
    MUX -- "Có" --> MKV
    MUX -- "Không" --> VIOUT
```

### File trung gian hữu ích

Các file nằm trong `.tmp_<tên-video>/`:

| File | Nội dung |
| --- | --- |
| `OCR/subtitles.zh.vtt` | Kết quả OCR track thoại `line:90%` |
| `OCR/captions.zh.vtt` | Kết quả OCR track caption `line:20%` |
| `ASR/sherpa.vocal-clean.vtt` | Cue nhận dạng của Sherpa nếu được bật |
| `ASR/sherpa_ocr_windowed.vtt` | Cue Sherpa nhận dạng trong các cửa sổ thoại OCR khi bật lượt thử nghiệm |
| `ASR/sherpa_ocr_windows.json` | Kết quả OCR-window cùng cue ID và khoảng thời gian cửa sổ |
| `ASR/whisper.vocal-clean.zh.vtt` | Cue nhận dạng của Whisper nếu được bật |
| `ASR/asr_ocr_crosscheck.json` | Đối chiếu từng cue OCR với Whisper/Sherpa theo thời gian và ký tự |
| `OCR/caption_filter_report.json` | Ứng viên caption được xem xét và kết quả lọc watermark |
| `VLM/scene_*.json` | Checkpoint bản dịch theo từng scene để có thể tiếp tục từ cache |

Nếu chỉ cần kiểm tra pipeline OCR/ASR, hãy xem các file trong `OCR/` và `ASR/` trước; không cần bật TTS hoặc mux. Pipeline không tự khẳng định ASR đúng hơn OCR: khi chúng bất đồng, hãy nghe đoạn audio và xem khung hình tại thời điểm cue.

## Trạng thái đối chiếu hai lượt

Lượt Sherpa theo cửa sổ timestamp OCR đã được triển khai ở chế độ opt-in, sau đó đối chiếu với lượt Sherpa trên các đoạn VAD toàn vocal. Tính năng chưa được benchmark trên đoạn watermark mục tiêu và không tự xóa watermark hay ghi đè subtitle. Xem [kế hoạch đối chiếu subtitle OCR–Sherpa hai lượt](./roadmaps/2026-12-01-two-pass-asr-ocr-subtitle-verification.md).
