# Định hướng LLM phân tích video cho VisionSub Studio

Tài liệu này tổng hợp và chuyển hóa [modules_llm_plan.md](../modules_llm_plan.md) thành hướng triển khai phù hợp với workspace hiện tại. Mục tiêu giai đoạn này là xây dựng một mô hình phân tích ngữ cảnh đa phương thức, chưa gộp bước dịch vào cùng mô hình.

## 1. Kết luận ngắn

VisionSub Studio nên đi theo kiến trúc **pipeline mô-đun, do Rust điều phối**, thay vì cố train một mô hình duy nhất xử lý toàn bộ video dài trong một lần.

- Python/PyTorch/Hugging Face: chuẩn bị dữ liệu, fine-tune và đánh giá.
- Rust: ingest video, cắt scene, chạy inference, duy trì state nhân vật, kiểm tra output và xuất VTT.
- ONNX Runtime (ort): runtime chung ưu tiên cho OCR, ASR, vision/audio encoder và model chuyên biệt.
- Mô hình nền: dùng **Thinker của Omni-LLM có sẵn**, chỉ fine-tune LoRA/QLoRA cho nhiệm vụ phân tích và xuất cấu trúc.
- Không đưa Talker/text-to-speech vào model phân tích.
- Không đưa HY-MT2 vào giai đoạn đầu; dịch là bước sau, nhận dữ liệu phân tích đã được kiểm tra.

Đây vẫn là “một mô hình phân tích” ở cấp sản phẩm, nhưng các bộ mã hóa và bước tiền xử lý được giữ độc lập để có timestamp, OCR và speaker evidence đáng tin cậy.

## 2. Liên hệ với kiến trúc hiện tại

Workspace đã có phần lớn nền móng cần thiết:

| Thành phần hiện tại | Vai trò trong hướng mới | Việc cần làm |
| --- | --- | --- |
| core-ingestion | ffmpeg/ffprobe, audio 16 kHz, scene chunks | Chuẩn hóa scene chunk và thêm adaptive chunking |
| core-perception | OCR, ASR, VAD, denoise, DSP | Bổ sung output evidence có schema ổn định; giữ đây là nguồn timestamp chính |
| core-demux | Tách stem vocal và xử lý media | Tái sử dụng cho voice isolation trước ASR |
| core-ontology | Character/series state và quan hệ nhân vật | Dùng làm prev_state giữa các cửa sổ |
| core-vlm | Backend VLM hiện tại và QA retry | Thêm backend local ONNX khi model đã benchmark đạt yêu cầu |
| core-qa | Linter, CPS, xuất VTT/SRT | Nhận output phân tích rồi kiểm tra trước khi xuất .lang_ori.vtt |
| desktop-app | CLI/UI điều phối | Thêm pipeline mode mới theo từng phase |

Hướng này bảo toàn các module hiện có và cho phép dùng backend Ollama hiện tại làm baseline trước khi thay bằng model ONNX fine-tuned.

## 3. Kiến trúc mục tiêu

    Video
      │
      ├─ Ingestion: probe, demux, audio 16 kHz, visual scene cuts
      │
      ├─ Adaptive chunks: scene-first, giới hạn khoảng 35 giây,
      │                  nếu dài thì cắt gần VAD silence
      │
      ├─ Evidence extraction (ONNX/chuyên biệt)
      │    ├─ ASR + token timestamps + VAD
      │    ├─ vocal denoise/separation
      │    ├─ speaker embedding/diarization
      │    ├─ OCR và phân loại subtitle/caption/watermark
      │    └─ frame sampling + active-speaker evidence (phase sau)
      │
      ├─ Context analyzer (Omni Thinker + LoRA)
      │    ├─ nhận video/audio window và prev_state
      │    └─ xuất pipe records có grammar cố định
      │
      ├─ Rust validation + ontology state + QA
      │
      └─ .lang_ori.vtt
           └─ bước dịch HY-MT2 sau này ──> .lang_translate.vtt

## 4. Quyết định kỹ thuật nên chốt

### 4.1 Một mô hình phân tích, không một file model duy nhất

Dùng Omni-LLM có sẵn làm nền và fine-tune Thinker để học quan hệ giữa hình ảnh, âm thanh, state nhân vật và output schema. Không train from scratch ở giai đoạn này.

Các model chuyên biệt vẫn được giữ lại vì chúng làm tốt những việc LLM sinh tự do thường làm không ổn định:

- VAD/ASR giữ mốc bắt đầu-kết thúc.
- Speaker embedding giữ identity xuyên nhiều chunk.
- OCR giữ nội dung chữ nhỏ.
- Rust là lớp quyết định cuối cùng cho timestamp, schema và VTT.

LLM chịu trách nhiệm tổng hợp ngữ cảnh, phân loại và gắn nhãn; không nên là nguồn duy nhất của timestamp.

### 4.2 Cửa sổ xử lý

Dùng **scene-first + silence cap**:

1. Phát hiện scene cut.
2. Giữ nguyên scene nếu không vượt MAX_CHUNK_SEC = 35.
3. Scene dài hơn thì cắt gần mốc 30–35 giây tại khoảng lặng VAD, với giới hạn tìm kiếm khoảng 5 giây.
4. Gắn chunk.start_sec vào metadata và dùng timestamp tương đối trong output model.
5. Rust cộng offset để tạo timestamp tuyệt đối.

Không đưa cả tập phim hoặc scene dài vài phút vào một context. Có thể dùng overlap nhỏ khi benchmark cho các câu nằm sát biên, nhưng phải có bước deduplicate cue.

### 4.3 Output chuẩn a|b|c

Output model là text line-oriented, dễ constrained decoding và dễ parse trong Rust. Trường text luôn ở cuối; parser dùng splitn, không dùng split toàn bộ.

    SPK|S1|nam áo xanh góc trái|trầm ấm
    UTT|00.40|01.10|S1|oral|low|À... thì ra là ngươi.
    TXT|00.40|01.10|sub|啊……原来是你。

Schema tối thiểu:

- SPK|id|visual_description|vocal_description
- UTT|t0|t1|speaker_id|speech_mode|voice_tone|text
- TXT|t0|t1|kind|text

Enum nên được chuẩn hóa trước khi train:

- speech_mode: oral, monologue, telepathy, unknown
- kind: sub, cap, ignore
- voice_tone: dùng vocabulary giới hạn; không để model tự phát minh quá nhiều nhãn.

Model chỉ xuất records. Rust chịu trách nhiệm bỏ ignore, merge/split cue, cộng offset, kiểm tra overlap và tạo .lang_ori.vtt.

## 5. Lộ trình triển khai

### Phase 0 — Baseline và contract

- Giữ pipeline hiện tại chạy được.
- Viết schema Rust cho SpeakerInfo, UtteranceRecord, ScreenTextRecord và parser pipe.
- Thêm golden fixtures cho ký tự |, cue rất ngắn, câu sát biên chunk và timestamp không hợp lệ.
- Ghi benchmark baseline của OCR, ASR, scene cut và VLM hiện tại.

**Điều kiện hoàn thành:** có thể tạo .lang_ori.vtt ổn định từ evidence hiện tại, chưa cần model mới.

### Phase 1 — Evidence pipeline

- Chuẩn hóa output của core-perception thành evidence theo chunk.
- Dùng vocal stem trước ASR khi có thể.
- Giữ token timestamps của ASR làm mốc; không lấy timestamp do LLM đoán làm nguồn chính.
- Thêm speaker embedding/diarization khi đã có model ONNX phù hợp.
- Gắn OCR candidate với loại sub, cap, watermark, unknown và confidence.

**Điều kiện hoàn thành:** cùng một input cho ra evidence có thể tái lập và có confidence.

### Phase 2 — Dataset và fine-tune Python

Mỗi sample nên chứa:

- video/audio chunk dài 15–35 giây;
- scene offset và metadata nguồn;
- prev_state của speaker/character từ chunk trước;
- target pipe output đã được con người kiểm tra;
- mẫu khó: filler ngắn (a, à, ừ), BGM/SFX, reverb, giọng giống nhau, chữ nhỏ, watermark và caption trong khung.

Huấn luyện theo ba bước:

1. Chỉ train projector nếu cần căn chỉnh modality.
2. QLoRA/LoRA trên Thinker để học phân tích và schema.
3. Đánh giá constrained decoding và lỗi parse trước khi merge adapter.

Không nên mở khóa toàn bộ audio tower ngay. Chỉ cân nhắc LoRA trên lớp cuối khi benchmark cho thấy lỗi audio dưới nhiễu vẫn cao và dữ liệu đủ lớn.

### Phase 3 — Export và Rust inference

Ưu tiên export từng graph, không ép thành một ONNX khổng lồ:

- vision_encoder.onnx
- audio_encoder.onnx
- thinker_llm.onnx kèm KV-cache nếu exporter/runtime hỗ trợ ổn định

Export Omni Thinker và KV-cache là rủi ro kỹ thuật lớn. Phải làm spike độc lập trên một chunk nhỏ trước khi sửa pipeline production. Nếu export chưa ổn định, tiếp tục dùng backend Python/Ollama làm fallback và chỉ thay từng model chuyên biệt sang ONNX.

### Phase 4 — QA, profiling và dịch

- So sánh model mới với baseline trên bộ video cố định.
- Đo WER/segment recall cho ASR, OCR precision/recall, speaker consistency, mode classification, timestamp error và schema validity.
- Chỉ sau khi .lang_ori.vtt đạt ngưỡng mới nối HY-MT2 để tạo .lang_translate.vtt.
- HY-MT2 nhận records đã chuẩn hóa và state nhân vật; không gộp training với context analyzer trong phase đầu.

## 6. Lượng tử hóa và runtime

Không chọn “4-bit cho mọi thứ”. Mức khởi đầu nên là:

| Khối | Bản đầu tiên | Lý do |
| --- | --- | --- |
| Vision/OCR encoder | FP16 hoặc INT8 | Giữ chữ nhỏ và phân loại sub/cap |
| Audio encoder/ASR | FP16 hoặc INT8 | Giữ filler ngắn, F0 và reverb |
| Thinker LLM | INT4 nếu backend hỗ trợ tốt; INT8 khi ưu tiên chất lượng | Khối ngôn ngữ thường chịu quantization tốt hơn |

Trong workspace, ort đã có DirectML. Vì vậy phải benchmark trên phần cứng mục tiêu; không mặc định rằng AWQ/GPTQ hay một kernel INT4 cụ thể sẽ chạy tốt trên CPU/AMD/DirectML. “ONNX 4 hoặc 8” nên được hiểu là hai artifact benchmark riêng, không phải quyết định lý thuyết cố định.

## 7. Hợp đồng dữ liệu giữa Python và Rust

Python quản lý model/dataset/export. Rust quản lý runtime và tính đúng đắn sản phẩm.

    ChunkInput {
      media_path,
      start_sec,
      end_sec,
      prev_state,
      frames,
      audio_16k,
      asr_evidence,
      ocr_evidence
    }

    AnalyzerOutput = lines of SPK/UTT/TXT

Các invariant bắt buộc ở Rust:

- t1 > t0, không NaN, không vượt độ dài chunk;
- speaker_id phải tồn tại hoặc được đưa vào unknown;
- kind, speech_mode thuộc enum cho phép;
- text cuối dòng được giữ nguyên kể cả chứa |;
- output lỗi phải được lưu để retry/debug, không âm thầm biến thành VTT rỗng;
- mọi timestamp output cuối cùng đều được cộng chunk.start_sec đúng một lần.

## 8. Những điều chưa nên làm

- Không train from scratch một Omni-LLM cho bài toán này ở giai đoạn hiện tại.
- Không đưa toàn bộ video dài vào một context.
- Không giao timestamp chính xác hoàn toàn cho LLM.
- Không nén vision/audio xuống INT4 trước khi có benchmark chất lượng.
- Không gộp HY-MT2 vào model phân tích trước khi có output .lang_ori.vtt đáng tin cậy.
- Không xóa pipeline Ollama hiện tại cho tới khi ONNX backend vượt baseline.

## 9. Việc nên làm tiếp theo trong repository

1. Tạo module schema/parser pipe trong core-types hoặc module dùng chung gần core-vlm.
2. Thêm test fixtures và parser tests cho SPK, UTT, TXT.
3. Chuẩn hóa SceneChunk thành adaptive chunks có offset tương đối rõ ràng.
4. Xuất một file evidence trung gian cho mỗi chunk để debug và tạo dataset.
5. Viết script Python tạo dataset mẫu và kiểm tra format trước khi train.
6. Chạy export spike trên một Omni Thinker checkpoint nhỏ/đã chọn; kiểm tra input-output, dynamic axes và KV-cache.
7. Chỉ sau các bước trên mới quyết định artifact production là INT4 hay INT8.

## 10. Tiêu chí chốt chuyển sang model ONNX production

Chỉ thay backend hiện tại khi tất cả điều kiện sau đạt:

- output schema hợp lệ ổn định;
- không làm giảm đáng kể chất lượng OCR/ASR so với baseline;
- speaker state không bị đổi ID vô lý giữa các chunk;
- timestamp có sai số chấp nhận được sau khi Rust cộng offset;
- tốc độ và RAM/VRAM đạt phần cứng mục tiêu;
- có fallback và log đủ để xử lý chunk lỗi;
- pipeline test và golden fixtures chạy được trên Windows hiện tại.

### Kết luận

Đường đi phù hợp nhất cho VisionSub Studio là: **giữ pipeline Rust hiện tại, chuẩn hóa evidence và output trước, fine-tune Omni Thinker bằng LoRA trong Python, sau đó thử export ONNX theo từng khối và benchmark thực tế**. “Một mô hình phân tích” được đạt ở tầng nghiệp vụ; còn ở tầng kỹ thuật, các model chuyên biệt và lớp QA vẫn cần tồn tại để hệ thống chính xác, ổn định và có thể bảo trì.

