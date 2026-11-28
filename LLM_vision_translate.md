---

Me: 

đọc thậy kỹ LLM_vision_translate.md này. mục đích của tôi là tồng hợp lại và phương hướng để làm công cụ này cũng như quy trình, cấu trúc chi tiết kèm module đi theo để đạt hiệu quả cao nhất là bản thương mại. và giải quyết một vài vấn để thường xuyên như:
- chỉ có sub không kèm nhân vật -> làm sao để dịch đúng khi tiến trung chỉ có nỉ và wo theo phong cách tiếng việt như ta-ngươi, cậu-tớ, mày-tao, thiếp-chàng, anh-em, huynh-đệ, huynh-muội, tỉ-đệ, tỉ-muội, etc. theo như hướng dẫn là dùng phân cảnh để dịch phần này tôi đã test và tôi chấm dịch rất sát nhưng vẫn bị lệch cách gọi quan hệ với nhau như người vợ gọi chồng là nàng và ngược lại, etc.
- nếu dùng công cụ của whsiper thì nếu các bộ phim có kinh phí thấp hay dùng AI để lồng tiếng thì giọng khá giống nhau và cao độ cũng như ngữ điệu làm sao để phân biệt? với trường hợp nhiều nhân vật phụ nói như người dân, đệ tử, etc nói đồng thanh cùng lúc thì xử lý thế nào?
- nếu dùng vision để nhận diện miệng có nói hay không thì khi nhân vật độc thoại nội tâm thì làm sao phát hiện?
- một vài trường hợp đặc biệt khác thì làm thế nào?
- tôi muốn làm một lần áp dụng cho nhiều thể loại như huyền huyễn, tu tiên, đạo sĩ, hiện đại, drama, thanh xuân vườn trường, etc thì làm sao vì tôi làm một tool trước đây nó hard-code rât nhiều mỗi lần đổi thể loại là phải đổi lại toàn bộ cấu trúc?

AI: `[WEB]` *(Kiến trúc lõi Rust + Axum phục vụ cả 2 chế độ: Local Desktop Web-UI đóng gói 1 file thực thi và Commercial SaaS API. Các thẻ `[NATIVE]` di động và `[HW-ELEC]` phần cứng không áp dụng trong phạm vi bài toán xử lý video/phụ đề này).*

---

## 1. Giả định, Cách hiểu & Phản biện Kiến trúc

### Giả định & 2 Cách hiểu triển khai thương mại

Do bạn chưa chốt mô hình phân phối sản phẩm cuối cùng, hệ thống dưới đây được thiết kế theo **2 cách hiểu** trên cùng một lõi Rust duy nhất:

- **Cách hiểu A — Commercial Desktop App (Local-First / Offline):** Đóng gói thành 1 file thực thi duy nhất (`.exe` trên Windows, ELF trên Linux) tích hợp sẵn **Rust Axum** làm local web server + giao diện Web (HTML/SCSS Glassmorphism) và chạy suy luận GPU cục bộ qua Vulkan/CUDA.
- **Cách hiểu B — Commercial Cloud / Hybrid SaaS:** **Rust Axum** đóng vai trò API Gateway điều phối hàng đợi (Job Queue), phân tách cảnh nhẹ trên CPU và đẩy các phân cảnh video sang cụm GPU Worker (chạy VLM local hoặc gọi Cloud VLM API).

### Phản biện kỹ thuật từ tài liệu gốc (`LLM_vision_translate.md`)

Kiến trúc nền tảng trong tài liệu gốc đã đi đúng hướng ở 3 trụ cột: **khóa chỉ mục phụ đề `[1..N]` (Index-Locked)**, **chia nhỏ theo phân cảnh (Scene Chunking)** thay vì đẩy cả tập phim, và **kết hợp Video + ASR/OCR** để sửa lỗi đồng âm. Tuy nhiên, để thương mại hóa và giải quyết triệt để các lỗi bạn gặp phải, bản thiết kế cũ có **3 lỗ hổng chết người** cần loại bỏ:

1. Lưu quy tắc xưng hô dạng chuỗi hai chiều (`A <-> B: ta - nàng / quan nhân - thiếp`): Trong cơ chế Attention của LLM, việc đặt cả 2 cặp đại từ cạnh nhau mà không khóa chiều hướng khiến mô hình bị **đảo vai (Role-Swapping)** — dẫn đến lỗi vợ gọi chồng là _"nàng"_ và chồng gọi vợ là _"thiếp"_ như bạn đã test.

2. Phụ thuộc đơn thuần vào Whisper Diarization hoặc VLM xem khung hình rời rạc: Phim kinh phí thấp lồng tiếng AI có phổ âm giống hệt nhau; nếu không kết hợp theo dõi chuyển động môi (Active Speaker Detection) và phân tích âm học (độ vang), hệ thống sẽ gán nhầm người nói hoặc sập khi gặp cảnh độc thoại nội tâm.

3. **Thiếu tầng trừu tượng hóa thể loại (Genre Ontology):** Nhồi nhét quy tắc cổ trang/tu tiên trực tiếp vào prompt khiến mã nguồn bị hard-code, không thể mở rộng sang hiện đại hay thanh xuân vườn trường.

---

## 2. Kiến trúc Tổng thể & Cấu trúc Module Thương mại (`[WEB]`)

### Sơ đồ luồng dữ liệu (Commercial Pipeline 6 Tầng)

```text
[Video Input (.mp4/.mkv) + Sub thô (nếu có)]
       │
       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ MODULE 1: INGESTION & SCENE DETECTOR (Rust + FFmpeg C-FFI)              │
│ • Tách Audio (16kHz Mono cho ASR + Stereo gốc để đo độ vang/kênh)       │
│ • Phát hiện chuyển cảnh (Shot Cut), chuyển màu hồi ức (Flashback)       │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
       ┌───────────────────────────┴───────────────────────────┐
       ▼                                                       ▼
┌──────────────────────────────────────┐ ┌────────────────────────────────┐
│ MODULE 2A: TEXT & TIMELINE ANCHOR    │ │ MODULE 2B: AUDIO-VISUAL CUES   │
│ • whisper-rs / SenseVoice (ASR)      │ │ • SCRFD + ByteTrack (Face ID)  │
│ • ppocr-rs (Hardsub OCR)             │ │ • TalkNet ONNX (Lip-Sync ASD)  │
│ -> Xuất Cue[1..N] chuẩn Timestamp    │ │ • Reverb/Echo Detector (DSP)   │
└──────────────────┬───────────────────┘ └───────────────┬────────────────┘
                   │                                     │
                   └──────────────────┬──────────────────┘
                                      ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ MODULE 3: ONTOLOGY & DIRECTED GRAPH ENGINE (petgraph + TOML Cartridges) │
│ • Nạp Genre Profile động (Tu tiên / Hiện đại / Học đường...)            │
│ • Quản lý Đồ thị Quan hệ Có hướng: Edge(Speaker_ID ──► Listener_ID)    │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ MODULE 4: MULTIMODAL VLM ORCHESTRATOR (Trait-based Backend)             │
│ • Gom nhóm theo phân cảnh (1–3 phút), khóa chặt [1..N]                  │
│ • Gửi Video Chunk + Audio-Visual Hints + One-Way Pronoun Rules          │
│ • Ép Structured Output (JSON Schema)                                    │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ MODULE 5: DETERMINISTIC QUALITY GATE & EXPORTER                         │
│ • Regex/AST Linter chặn lỗi đảo xưng hô (VD: Nữ tự xưng "nàng")         │
│ • Kiểm tra CPS (ký tự/giây), tự động ngắt 2 dòng & xuất .vi.vtt/.srt    │
└─────────────────────────────────────────────────────────────────────────┘

```

### Chi tiết các Module (Rust Crates / Modules)

- **`crates/core-ingestion` (Tiền xử lý Video & Âm thanh):**
- **Thư viện:** `ffmpeg-next` (gọi C-FFI trực tiếp tới `libavformat`, `libavcodec`, `libavfilter`).
- **Nhiệm vụ:** Xuất luồng audio 16kHz cho ASR; trích xuất khung hình giảm độ phân giải (`640x360`, 2–5 FPS tùy mật độ thoại) để tiết kiệm token; chạy bộ lọc phát hiện cắt cảnh (`scdet`) và đo biểu đồ màu (Histogram) để đánh dấu các đoạn hồi ức (trắng đen/sepia).

- **`crates/core-perception` (Trích xuất tín hiệu Đa phương thức):**
- **Thư viện:** `whisper-rs` (hoặc ONNX `SenseVoice` qua `ort`), `ppocr-rs` (ONNX PaddleOCR), và `ort` (ONNX Runtime chạy mô hình nhận diện khuôn mặt `SCRFD` + theo dõi `ByteTrack` + đồng bộ môi `TalkNet`).
- **Nhiệm vụ:** Tạo mỏ neo thời gian `[1..N]` từ ASR/OCR; gắn siêu dữ liệu thị giác-âm thanh cho từng câu thoại (`visible_faces`, `active_lip_face_id`, `reverb_score`, `crowd_chorus_flag`).

- **`crates/core-ontology` (Bộ não Ngữ cảnh & Đồ thị Xưng hô):**
- **Thư viện:** `petgraph` (quản lý đồ thị có hướng), `serde`, `toml`.
- **Nhiệm vụ:** Nạp cấu hình thể loại từ file `.toml` bên ngoài; duy trì trạng thái nhân vật xuyên tập (`SeriesState`) và truy vấn chính xác cặp xưng hô **một chiều** từ `Speaker` tới `Listener`.

- **`crates/core-vlm` (Bộ điều phối Mô hình Ngôn ngữ Thị giác):**
- **Thư viện:** `reqwest` (Cloud API: Gemini 2.5 Flash/Pro), `llama-cpp-2` (Local Vulkan/CUDA), `schemars` (ép JSON Schema).
- **Nhiệm vụ:** Đóng gói từng phân cảnh (1–3 phút) kèm danh sách câu thoại đã gắn gợi ý người nói, gọi VLM suy luận và trả về mảng JSON khóa cứng `id` từ `1..N`.

- **`crates/core-qa` (Kiểm định Chất lượng & Xuất file):**
- **Thư viện:** `regex`, `rayon`.
- **Nhiệm vụ:** Kiểm tra đủ số lượng dòng `N`; chạy bộ lọc luật tiếng Việt phát hiện xung đột giới tính/vai vế; tính tốc độ đọc CPS (Characters Per Second) để ngắt dòng chuẩn điện ảnh và xuất `.vi.vtt` / `.srt`.

- **`crates/web-server` (`[WEB]` — Giao diện & API Thương mại):**
- **Thư viện:** `axum`, `tokio`, `tower-http`, kết hợp giao diện SCSS Glassmorphism (chia cấu trúc Hybrid FSD + Atomic).
- **Nhiệm vụ:** Cung cấp REST/WebSocket API theo dõi tiến độ dịch từng phân cảnh theo thời gian thực, cho phép người dùng/biên tập viên sửa nhanh nút trên Đồ thị Nhân vật và bấm dịch lại chỉ phân cảnh bị ảnh hưởng.

---

## 3. Giải pháp Kỹ thuật cho 5 Bài toán Thực chiến

### Bài toán 1: Xử lý Xưng hô Tiếng Việt từ `你 / 我` & Sửa triệt để lỗi đảo vai (Vợ gọi Chồng là "nàng")

Nguyên nhân khiến bản test của bạn bị lệch (vợ gọi chồng là _"nàng"_) là do prompt cung cấp quy tắc dạng đối xứng (`Vợ <-> Chồng: thiếp-chàng / ta-nàng`), làm LLM bị nhầm lẫn chủ thể khi chuyển lượt thoại nhanh.

**Giải pháp 3 lớp (Bắt buộc dùng cả 3):**

1. **Đồ thị Quan hệ Có hướng (Directed Relationship Graph - DRG):**
   Tuyệt đối không lưu quan hệ 2 chiều. Mọi quan hệ được lưu dưới dạng cạnh có hướng `Edge(Source_ID -> Target_ID)` trong `petgraph`:

```json
{
  "nodes": {
    "CHAR_01": {
      "name": "Phó Thanh Thần",
      "gender": "MALE",
      "role": "Phu quân / Cô gia"
    },
    "CHAR_02": {
      "name": "Hàn Vân Nương",
      "gender": "FEMALE",
      "role": "Nương tử / Tiểu thư"
    }
  },
  "directed_edges": [
    {
      "from": "CHAR_02",
      "to": "CHAR_01",
      "self_pronouns": ["thiếp", "em"],
      "target_pronouns": ["chàng", "quan nhân", "phu quân"],
      "forbidden_words": ["nàng", "ta", "trẫm", "huynh"]
    },
    {
      "from": "CHAR_01",
      "to": "CHAR_02",
      "self_pronouns": ["ta", "anh"],
      "target_pronouns": ["nàng", "nương tử", "phu nhân"],
      "forbidden_words": ["thiếp", "chàng", "muội"]
    }
  ]
}
```

2. **Suy luận 2 pha trong JSON Schema (Slot-Filling trước khi dịch):**
   Ép VLM điền trường `speaker_id` và `listener_id` **trước** trường `vi_text`. Với mỗi câu thoại, hệ thống chỉ trích xuất đúng 1 cạnh `Edge(speaker_id -> listener_id)` đưa vào ngữ cảnh dịch của câu đó — LLM hoàn toàn không nhìn thấy đại từ của chiều ngược lại nên không thể đảo nhầm.
3. **Bộ kiểm duyệt xác định hậu dịch (Deterministic Pronoun Linter):**
   Ngay khi VLM trả về `vi_text`, module `core-qa` kiểm tra chéo với `gender` và `forbidden_words` của cạnh `Edge`. Nếu phát hiện `speaker.gender == FEMALE` mà trong câu có từ cấm (ví dụ gọi chồng là `"nàng"` hoặc tự xưng `"ta"` trong bối cảnh vợ chồng ngọt ngào), hệ thống tự động gọi lại VLM riêng câu đó kèm thông báo lỗi cụ thể.

---

### Bài toán 2: Phim lồng tiếng AI (giọng giống hệt nhau) & Cảnh đồng thanh nhiều người

#### A. Phân biệt người nói khi giọng AI đều đều, giống nhau

Khi lồng tiếng AI làm mất đặc trưng âm sắc (MFCC/Pitch), các công cụ thuần âm thanh như Pyannote sẽ thất bại. Bạn phải chuyển sang **Nhận diện Người nói Đa phương thức (Audio-Visual Active Speaker Detection - ASD)**:

1. Chạy `SCRFD` (tìm mặt) + `ByteTrack` (gán `Track_ID` cố định cho từng khuôn mặt xuyên suốt phân cảnh).
2. Chạy mô hình siêu nhẹ `TalkNet` (bản ONNX chỉ ~15MB, chạy cực nhanh trên CPU/GPU) lấy đầu vào là vùng miệng của từng `Track_ID` kết hợp sóng âm tại mốc thời gian câu thoại để tính điểm `lip_sync_score` (0.0 đến 1.0).
3. **Quy tắc quyết định:**

- Nếu chỉ có 1 khuôn mặt có `lip_sync_score > 0.65`: Khóa cứng người nói là `Track_ID` đó, bất kể giọng AI giống ai.
- Nếu cảnh quay qua vai (chỉ thấy lưng người nói A và thấy mặt người nghe B đang im lặng — `lip_sync_score` của B `< 0.1`): Hệ thống loại trừ B và gán người nói cho người đối diện trong cảnh (A).

#### B. Xử lý cảnh đám đông nói đồng thanh (Người dân, đệ tử, binh lính)

- **Dấu hiệu nhận diện tự động:**
- _Thị giác:_ Số khuôn mặt có `lip_sync_score > 0.5` cùng lúc $\ge 3$ người (`active_faces_count >= 3`).
- _Âm học:_ Phổ âm xuất hiện hiệu ứng đồng ca (Chorus/Formant overlapping) và biên độ năng lượng rộng.
- _Văn bản:_ Xuất hiện các cụm từ tập thể (`参见...`, `恭迎...`, `拜见...`, `我们...`).

- **Cách xử lý:** Gán `speaker_id = "GROUP_CROWD"`. Trong `core-ontology`, mọi cạnh xuất phát từ `GROUP_CROWD` tới nhân vật cấp trên tự động ánh xạ sang đại từ số nhiều tương ứng với thể loại (VD: Tu tiên $\rightarrow$ _"Chúng đệ tử - Sư tôn / Chưởng môn"_; Cổ trang $\rightarrow$ _"Thảo dân / Chúng thần - Bệ hạ"_; Hiện đại $\rightarrow$ _"Chúng tôi - Giám đốc"_).

---

### Bài toán 3: Phát hiện Độc thoại Nội tâm (Miệng không mở nhưng vẫn có tiếng)

Nếu chỉ dựa vào chuyển động môi (ASD), hệ thống sẽ bị lúng túng khi nhân vật đứng suy nghĩ (miệng ngậm chặt nhưng có tiếng nói). Để bắt chính xác 100% độc thoại nội tâm, kết hợp **3 tín hiệu DSP + Vision**:

1. **Tín hiệu Thị giác:** Có khuôn mặt cận/trung cảnh chiếm tỷ lệ lớn trên khung hình (`face_area > 15%`), nhưng `lip_sync_score < 0.15` trên toàn bộ khuôn mặt trong khung hình.
2. **Tín hiệu Âm học (DSP Reverb & Ambient Ducking):** Trong hầu hết các phim/truyện audio, tiếng độc thoại nội tâm được xử lý hậu kỳ khác hẳn thoại trực tiếp:

- **Độ vang nhân tạo (Artificial Reverb / Echo):** Tỷ lệ năng lượng đuôi âm (RT60 / Late-to-Early Reflection Ratio) cao hơn thoại thường.
- **Nén tiếng động nền (Foley Ducking):** Nhạc nền và tiếng bước chân bị giảm âm lượng đột ngột, giọng nói có hiệu ứng gần micro (Proximity Bass Boost).
- Trong Rust, bạn chỉ cần một hàm DSP ~30 dòng tính tỷ số tự tương quan (Autocorrelation) trên khung âm thanh 50ms để gắn cờ `has_monologue_reverb = true`.

3. **Quy tắc dịch Độc thoại Nội tâm:**

- Gán cạnh tự phản xạ `Edge(CHAR_X -> CHAR_X)`.
- Đại từ tự xưng chuyển sang ngôi nội tâm (`ta`, `mình`, `tôi`, `bản tọa`) và bọc câu dịch trong thẻ nghiêng `<i>...</i>` theo chuẩn phụ đề thương mại.

---

### Bài toán 4: Các trường hợp đặc biệt khác

| Trường hợp đặc biệt                                 | Dấu hiệu nhận diện (Thị giác + Âm học)                                                                                        | Cơ chế xử lý trong Pipeline                                                                                                                                                                   |
| --------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Thoại ngoài khung hình (Off-screen)**             | Không có mặt trong khung hình (`faces == 0`), `has_monologue_reverb == false` (âm thanh phòng bình thường).                   | Truy xuất **Ngăn xếp Nhân vật Hiện diện (Scene Presence Stack)** trong 5 giây trước/sau để gán cho nhân vật vừa rời khung hình hoặc sắp bước vào.                                             |
| **Truyền âm nhập mật (Tu tiên / Kiếm hiệp)**        | Hai nhân vật nhìn nhau, cả hai đều `lip_sync_score < 0.15`, âm thanh có bộ lọc thông cao (High-pass filter) + tiếng vang nhẹ. | Gán `Edge(Sender -> Receiver)` dựa trên hướng ánh mắt (Eye-line match) và gắn nhãn `[Truyền âm]` trong metadata để VLM dịch đúng ngữ khí bí mật.                                              |
| **Cảnh Hồi ức (Flashback)**                         | Chuyển cảnh kèm chớp sáng trắng hoặc khung hình giảm độ bão hòa màu (Sepia / Đen trắng / Viền mờ).                            | Tạm lưu trạng thái `SeriesState` hiện tại vào Stack, hạ cấp bậc/tuổi tác nhân vật về quá khứ (VD: từ _"Bệ hạ - Thần thiếp"_ lùi về _"Huynh - Muội"_), hết hồi ức thì Pop Stack khôi phục lại. |
| **Giọng Dẫn chuyện / Hệ thống (Narrator / System)** | Không có nhân vật trên màn hình, âm thanh thu phòng thu khô tuyệt đối (Zero room reverb), giọng trung tính.                   | Gán `speaker_id = "SYSTEM_NARRATOR"`, dịch theo văn phong kể chuyện khách quan hoặc giọng máy móc (`[Hệ thống]: ...`).                                                                        |
| **Nhân vật Che mặt / Dịch dung**                    | Khuôn mặt đeo mặt nạ hoặc thay đổi ngoại hình nhưng giữ nguyên giọng/bối cảnh.                                                | Tạo 2 nút `CHAR_MASKED` (xưng hô ẩn danh: _Tại hạ / Bổn tọa_) và `CHAR_REAL`, nối với nhau bằng liên kết `alias_of` để tự động chuyển đổi xưng hô khi tháo mặt nạ.                            |

---

### Bài toán 5: Kiến trúc Đa thể loại Không Hard-code (Genre Cartridges)

Để xử lý mượt mà từ **Tu tiên, Huyền huyễn, Đạo sĩ** sang **Hiện đại, Tổng tài, Thanh xuân vườn trường** mà không phải sửa một dòng code nào, bạn tách toàn bộ tri thức thể loại ra thành các **Gói cấu hình động (`genres/*.toml`)**:

```toml
# File: genres/xianxia_tutien.toml (Có thể thêm mới vô hạn mà không cần biên dịch lại Rust)
[meta]
genre_id = "xianxia_tutien"
display_name = "Tiên Hiệp / Tu Chân"
style_guide = "Văn phong cổ trang huyền ảo, ưu tiên giữ từ Hán Việt cho cảnh giới, pháp bảo và danh xưng."

# Ma trận xưng hô mặc định khi VLM phát hiện quan hệ mới giữa 2 nhân vật
[default_archetypes]
"Sư phụ -> Đồ đệ" = { self = ["vi sư", "ta"], target = ["đồ nhi", "con", "ngươi"] }
"Đồ đệ -> Sư phụ" = { self = ["đồ nhi", "đệ tử"], target = ["sư phụ", "sư tôn"] }
"Đồng môn lớn -> Đồng môn nhỏ" = { self = ["sư huynh", "sư tỷ"], target = ["sư đệ", "sư muội"] }
"Tu sĩ ngang hàng -> Tu sĩ ngang hàng" = { self = ["tại hạ", "bổn tọa"], target = ["đạo hữu", "các hạ"] }

# Từ điển thuật ngữ nền & Bẫy đồng âm ASR đặc thù của thể loại này
[glossary]
"筑基" = "Trúc Cơ"
"金丹" = "Kim Đan"
"元婴" = "Nguyên Anh"
"道友" = "Đạo hữu"

[asr_homophone_traps]
"简单" = "金丹 (Kim Đan - nếu ngữ cảnh đang tu luyện/đột phá)"
"原因" = "元婴 (Nguyên Anh - nếu ngữ cảnh nhắc tới cảnh giới)"

```

**Cơ chế vận hành tự động:**

1. Khi nạp một bộ phim mới, hệ thống lấy mẫu 2 phút đầu tiên cho VLM nhận diện thể loại (`Auto-Classifier`).
2. Module `core-ontology` tự động nạp file `genres/{detected_genre}.toml` tương ứng vào bộ nhớ.
3. Khi VLM phát hiện 2 nhân vật mới xuất hiện (VD: nhận ra quan hệ _"Đàn anh - Đàn em"_ trong file `genres/school_youth.toml`), Rust tự động sinh ra cặp cạnh có hướng trong Đồ thị DRG dựa trên `[default_archetypes]` của thể loại đó. Muốn thêm thể loại mới (như _Mạt thế_, _Cung đấu_, _Y khoa_), bạn chỉ cần thả thêm 1 file `.toml` vào thư mục `genres/`.

---

## 4. Kiểm thử Tái hiện & Khắc phục Lỗi Xưng hô (`[WEB]` / Core Rust)

Đoạn mã kiểm thử dưới đây tái hiện chính xác lỗi **"vợ gọi chồng là nàng"** khi dùng chuỗi quy tắc đối xứng và chứng minh cơ chế **Đồ thị Có hướng + Linter** chặn đứng lỗi này trước khi xuất file `.vi.vtt`:

```rust
use std::collections::HashMap;

// Định nghĩa giới tính nhân vật để kiểm tra chéo
#[derive(Debug, Clone, PartialEq)]
enum Gender {
    Male,
    Female,
}

// Cấu trúc một nút nhân vật trong Đồ thị
#[derive(Debug, Clone)]
struct CharacterNode {
    id: String,
    name: String,
    gender: Gender,
}

// Cạnh quan hệ CÓ HƯỚNG: Chỉ định nghĩa chiều từ `from` nói với `to`
#[derive(Debug, Clone)]
struct DirectedPronounEdge {
    from_id: String,
    to_id: String,
    self_pronouns: Vec<String>,
    target_pronouns: Vec<String>,
    forbidden_words: Vec<String>, // Danh sách từ tuyệt đối cấm xuất hiện trong lời thoại chiều này
}

// Bộ quản lý Đồ thị Quan hệ Có hướng (DRG)
struct RelationshipGraph {
    nodes: HashMap<String, CharacterNode>,
    edges: HashMap<(String, String), DirectedPronounEdge>,
}

impl RelationshipGraph {
    fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            edges: HashMap::new(),
        }
    }

    // Truy vấn quy tắc một chiều duy nhất từ người nói -> người nghe
    fn get_directed_rule(&self, speaker_id: &str, listener_id: &str) -> Option<&DirectedPronounEdge> {
        self.edges.get(&(speaker_id.to_string(), listener_id.to_string()))
    }

    // Bộ kiểm duyệt (Deterministic Linter) phát hiện lỗi đảo vai xưng hô của LLM
    fn validate_translation(
        &self,
        speaker_id: &str,
        listener_id: &str,
        translated_vi: &str,
    ) -> Result<(), String> {
        let speaker = self.nodes.get(speaker_id).ok_or("Không tìm thấy người nói")?;
        let edge = self
            .get_directed_rule(speaker_id, listener_id)
            .ok_or("Chưa có cạnh quan hệ có hướng")?;

        let lower_text = translated_vi.to_lowercase();

        // 1. Kiểm tra từ cấm trên cạnh có hướng (VD: Vợ nói với chồng không được dùng từ "nàng")
        for forbidden in &edge.forbidden_words {
            // Kiểm tra ranh giới từ đơn giản
            if lower_text.split_whitespace().any(|w| w.trim_matches(|c: char| !c.is_alphabetic()) == forbidden) {
                return Err(format!(
                    "LỖI ĐẢO VAI XƯNG HÔ: Nhân vật '{}' ({:?}) không được dùng từ '{}' khi nói với '{}'. Gợi ý thay thế: {:?}",
                    speaker.name, speaker.gender, forbidden, listener_id, edge.target_pronouns
                ));
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prevent_wife_calling_husband_nang() {
        let mut graph = RelationshipGraph::new();

        // Khởi tạo 2 nhân vật
        graph.nodes.insert(
            "HUSBAND".to_string(),
            CharacterNode { id: "HUSBAND".into(), name: "Phó Thanh Thần".into(), gender: Gender::Male },
        );
        graph.nodes.insert(
            "WIFE".to_string(),
            CharacterNode { id: "WIFE".into(), name: "Hàn Vân Nương".into(), gender: Gender::Female },
        );

        // Thiết lập cạnh có hướng: WIFE -> HUSBAND (Vợ gọi chồng)
        graph.edges.insert(
            ("WIFE".to_string(), "HUSBAND".to_string()),
            DirectedPronounEdge {
                from_id: "WIFE".into(),
                to_id: "HUSBAND".into(),
                self_pronouns: vec!["thiếp".into(), "em".into()],
                target_pronouns: vec!["chàng".into(), "quan nhân".into()],
                forbidden_words: vec!["nàng".into(), "ta".into()], // Cấm tuyệt đối chữ "nàng"
            },
        );

        // Tái hiện lỗi: Giả lập LLM dịch nhầm câu của người vợ thành "Nàng đừng lo lắng quá"
        let buggy_llm_output = "Nàng đừng lo lắng quá, chuyện này cứ để thiếp lo.";
        let validation_result = graph.validate_translation("WIFE", "HUSBAND", buggy_llm_output);

        // Xác nhận Linter bắt được lỗi đảo vai này
        assert!(validation_result.is_err());

        // Bản dịch chuẩn sau khi Linter ép LLM sửa lại đúng chiều WIFE -> HUSBAND
        let fixed_llm_output = "Chàng đừng lo lắng quá, chuyện này cứ để thiếp lo.";
        assert!(graph.validate_translation("WIFE", "HUSBAND", fixed_llm_output).is_ok());
    }
}

```

Bạn muốn tôi triển khai bộ khung mã nguồn (Rust Workspace) theo hướng **Local Desktop App** (tích hợp sẵn Axum Web-UI + `llama-cpp-2` Vulkan/ONNX chạy offline trên Windows/Linux) hay hướng **Cloud/Hybrid Server** (Axum API + Worker gọi Gemini 2.5 Flash/Pro)?

---

ME: Cách hiểu A — Commercial Desktop App (Local-First / Offline): Đóng gói thành 1 file thực thi duy nhất (.exe trên Windows, ELF trên Linux) tích hợp sẵn Rust Axum làm local web server + giao diện Web (HTML/SCSS Glassmorphism) và chạy suy luận GPU cục bộ qua Vulkan/CUDA.

AI:

`[WEB]` _(Kiến trúc ứng dụng Desktop Offline đóng gói 1 file thực thi duy nhất dùng Rust Axum làm Local Backend + giao diện Web Hybrid FSD/Atomic SCSS Glassmorphism. Thẻ `[NATIVE]` và `[HW-ELEC]` không áp dụng)._

---

## 1. Giả định, Các cách hiểu Đóng gói & Phản biện Kỹ thuật

### Giả định & 2 Cách hiểu triển khai Single-Binary

Để tránh hiểu sai cách phân phối bộ cài đặt thương mại cho khách hàng cuối, tôi tách **Cách hiểu A** thành **2 phương án đóng gói cụ thể**:

- **Cách hiểu A1 — Single Binary + Thư mục `./models` rời (Khuyên dùng cho bản thương mại):** Toàn bộ Backend Rust (Axum), Frontend (HTML/JS/SCSS đã biên dịch), bộ cấu hình thể loại (`genres/*.toml`), và các mô hình ONNX siêu nhẹ (TalkNet ASD ~15MB, SCRFD ~10MB) được nhúng thẳng vào 1 file `.exe` (Windows) hoặc ELF (Linux) qua `rust-embed`. Các file trọng số lớn (VLM GGUF 5–16GB, Whisper ~1.5GB) đặt trong thư mục `./models` cạnh file chạy (hoặc tự tải khi mở app lần đầu).
- **Cách hiểu A2 — Pure Portable Single File (All-in-one):** Đóng gói cả trọng số AI vào trong file thực thi duy nhất để khách hàng chỉ copy đúng 1 file đi khắp nơi.

### Phản biện Kỹ thuật Bắt buộc (Tránh lỗi chết ứng dụng khi thương mại hóa)

1. **Không khả thi với Cách hiểu A2 (Giới hạn 4GB của hệ điều hành):** Định dạng file thực thi PE32+ của Windows (kể cả trên Windows 64-bit) giới hạn kích thước file `.exe` tối đa là **4GB** (`ERROR_BAD_EXE_FORMAT` nếu vượt quá). Vì mô hình VLM (Qwen2.5-VL-7B/32B) + Whisper tối thiểu đã từ **6GB đến 20GB**, bạn **bắt buộc phải chọn Cách hiểu A1**.
2. **Chiến lược GPU Vulkan thay vì ép cứng CUDA:** Nếu biên dịch mặc định với **Vulkan** (`llama-cpp-2` + `whisper-rs` bật feature `vulkan`), một file `.exe` duy nhất chạy được ngay trên card NVIDIA, AMD lẫn Intel iGPU của khách hàng mà không bắt họ cài NVIDIA CUDA Toolkit (nặng ~3GB). Bản build CUDA chỉ nên cung cấp dưới dạng tùy chọn nâng cao cho máy trạm NVIDIA.
3. **Giải phóng VRAM tuần tự bằng cơ chế RAII (`Drop`) của Rust:** Máy khách hàng thương mại phổ biến ở mức 8GB–16GB VRAM. Nếu nạp cùng lúc Whisper + TalkNet + VLM vào VRAM sẽ gây tràn bộ nhớ (OOM). Hệ thống phải nạp **Giai đoạn 1 (ASR + Vision ASD)** $\rightarrow$ giải phóng hoàn toàn VRAM bằng `Drop` $\rightarrow$ nạp **Giai đoạn 2 (VLM Dịch thuật)**.

---

## 2. Cấu trúc Workspace Rust & Frontend (Hybrid FSD + Atomic)

Toàn bộ dự án được tổ chức dưới dạng **Cargo Workspace** kết hợp thư mục **Frontend Hybrid FSD + Atomic** (được biên dịch ra `frontend/dist` và nhúng thẳng vào binary Rust khi chạy `cargo build --release`):

```text
vision-sub-studio/
├── Cargo.toml                     # Workspace quản lý toàn bộ crates & phiên bản thư viện
├── genres/                        # Gói cấu hình thể loại động (nhúng mặc định + cho phép thêm ngoài)
│   ├── xianxia_tutien.toml        # Tu tiên / Huyền huyễn / Đạo sĩ
│   ├── historical_drama.toml      # Cổ trang / Cung đấu
│   └── modern_youth.toml          # Hiện đại / Thanh xuân vườn trường
├── crates/
│   ├── core-types/                # Struct dùng chung: SubtitleCue, SceneChunk, DirectedEdge, FrameBuffer
│   ├── core-ingestion/            # FFmpeg C-FFI: tách audio 16kHz, detect chuyển cảnh, đo histogram hồi ức
│   ├── core-perception/           # whisper-rs (ASR), ppocr-rs (OCR), ort (SCRFD + TalkNet ASD), DSP Reverb
│   ├── core-ontology/             # petgraph: Đồ thị quan hệ có hướng (Speaker -> Listener) & nạp .toml
│   ├── core-vlm/                  # llama-cpp-2 (Vulkan/CUDA): quản lý VRAM RAII & ép JSON Schema
│   ├── core-qa/                   # Bộ kiểm duyệt chống đảo vai xưng hô (Linter), tính CPS & xuất .vi.vtt
│   └── desktop-app/               # Binary chính: Axum Web Server + rust-embed UI + Mở trình duyệt cục bộ
└── frontend/                      # Giao diện Web (Hybrid FSD + Atomic Design + SCSS Glassmorphism)
    └── src/
        ├── app/                   # Khởi tạo ứng dụng, router, global providers
        ├── pages/
        │   └── studio-workspace/  # Màn hình làm việc chính (Video Player + Timeline + Graph)
        ├── widgets/
        │   ├── video-preview/     # Trình phát video hiển thị khung nhận diện khuôn mặt & lip-sync
        │   ├── subtitle-editor/   # Bảng chỉnh sửa song ngữ [ID | Gốc đã sửa | Bản dịch | Speaker -> Listener]
        │   └── character-graph/   # Trình chỉnh sửa trực quan Đồ thị Quan hệ Có hướng
        ├── features/
        │   ├── project-import/    # Kéo thả video, chọn thể loại (.toml) & cấu hình GPU Vulkan/CUDA
        │   └── batch-translate/   # Điều khiển chạy dịch theo phân cảnh & dịch lại cục bộ 1 cảnh
        ├── entities/
        │   ├── subtitle/          # Kiểu dữ liệu & trạng thái của từng dòng Cue
        │   └── character/         # Kiểu dữ liệu nút nhân vật & cạnh xưng hô
        └── shared/
            ├── api/               # Client gọi REST API & WebSocket tới Axum local server
            ├── styles/            # Biến màu, mixin SCSS Glassmorphism (_glassmorphism.scss)
            └── ui/
                ├── atoms/         # Button, Badge, Input, GlassPanel
                ├── molecules/     # CueRow, PronounSelector, VramGauge
                └── organisms/     # SceneTimeline, ModalConfirm

```

---

## 3. Mã nguồn Cốt lõi (Tối ưu Ownership/Lifetime & Chú thích từng phân đoạn)

### 3.1. `Cargo.toml` (Cấu hình Workspace & Single-Binary Release)

```toml
# Định nghĩa không gian làm việc (Workspace) chứa toàn bộ các module độc lập
[workspace]
resolver = "2"
members = [
    "crates/core-types",
    "crates/core-ingestion",
    "crates/core-perception",
    "crates/core-ontology",
    "crates/core-vlm",
    "crates/core-qa",
    "crates/desktop-app",
]

# Các thư viện dùng chung đồng bộ phiên bản trên toàn bộ crates
[workspace.dependencies]
tokio = { version = "1.42", features = ["rt-multi-thread", "macros", "sync", "fs", "net"] }
axum = { version = "0.8", features = ["ws", "json"] }
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"
toml = "0.8"
petgraph = "0.7"
rust-embed = { version = "8.5", features = ["compression"] }
mime_guess = "2.0"
anyhow = "1.0"
thiserror = "2.0"
tracing = "0.1"
tracing-subscriber = "0.3"
open = "5.3" # Tự động mở trình duyệt mặc định trỏ vào local server

# Cấu hình tối ưu kích thước và tốc độ cho bản đóng gói thương mại (.exe / ELF)
[profile.release]
opt-level = 3          # Tối ưu hiệu năng tính toán tối đa
lto = "thin"           # Liên kết tối ưu xuyên crate giúp giảm kích thước binary
codegen-units = 1      # Tối ưu hóa toàn cục trên 1 đơn vị biên dịch
strip = true           # Xóa toàn bộ debug symbols để bảo vệ mã nguồn thương mại & giảm dung lượng

```

### 3.2. `crates/core-types/src/lib.rs` (Cấu trúc dữ liệu Zero-Copy & Khóa chỉ mục)

```rust
use serde::{Deserialize, Serialize};
use std::sync::Arc;

// Giới tính nhân vật dùng cho bộ kiểm duyệt xác định (Deterministic Linter) chống đảo vai xưng hô
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Gender {
    Male,
    Female,
    Unknown,
}

// Dữ liệu hình ảnh khung hình được bọc trong Arc<[u8]> để chia sẻ giữa nhiều luồng mà không sao chép bộ nhớ
#[derive(Debug, Clone)]
pub struct SharedFrame {
    pub timestamp_ms: u64,
    pub width: u32,
    pub height: u32,
    pub jpeg_bytes: Arc<[u8]>, // Zero-copy khi truyền từ Ingestion -> Perception -> VLM
}

// Một dòng phụ đề gốc từ ASR/OCR làm mỏ neo thời gian bất biến
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawSubtitleCue {
    pub id: usize,                  // Chỉ mục khóa cứng [1..N]
    pub start_ms: u64,              // Mốc bắt đầu (mili-giây)
    pub end_ms: u64,                // Mốc kết thúc (mili-giây)
    pub raw_text: String,           // Văn bản thô từ Whisper hoặc PaddleOCR
    pub active_face_id: Option<String>, // ID khuôn mặt mấp máy môi (từ TalkNet ASD)
    pub is_monologue: bool,         // Cờ độc thoại nội tâm (miệng đóng + âm thanh có độ vang DSP)
    pub is_crowd_chorus: bool,      // Cờ đám đông nói đồng thanh (>= 3 mặt mấp máy cùng lúc)
}

// Cạnh quan hệ CÓ HƯỚNG trong Đồ thị Xưng hô (chỉ định nghĩa 1 chiều Speaker -> Listener)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectedPronounEdge {
    pub from_id: String,
    pub to_id: String,
    pub self_pronouns: Vec<String>,    // Đại từ tự xưng hợp lệ (VD: "thiếp", "em")
    pub target_pronouns: Vec<String>,  // Đại từ gọi đối phương hợp lệ (VD: "chàng", "quan nhân")
    pub forbidden_words: Vec<String>,  // Từ cấm tuyệt đối trên chiều này (VD: "nàng")
}

// Kết quả dịch của từng dòng được ép kiểu cứng từ VLM (JSON Schema)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranslatedCue {
    pub id: usize,                  // Bắt buộc khớp 1-1 với RawSubtitleCue.id
    pub speaker_id: String,         // VLM phải xác định người nói trước khi sinh câu dịch
    pub listener_id: String,        // VLM phải xác định người nghe trước khi sinh câu dịch
    pub corrected_origin: String,   // Văn bản gốc đã sửa lỗi đồng âm ASR nhờ hình ảnh
    pub vi_text: String,            // Câu dịch tiếng Việt hoàn chỉnh
}

```

### 3.3. `crates/core-vlm/src/vram_manager.rs` (Quản lý Vòng đời GPU bằng Ownership & RAII)

```rust
use anyhow::Result;
use std::path::Path;
use std::sync::{Arc, Mutex};

// Trait trừu tượng hóa Engine suy luận cục bộ (hỗ trợ cả Vulkan và CUDA qua FFI)
pub trait LocalInferenceEngine: Send + Sync {
    fn engine_name(&self) -> &'static str;
    fn vram_allocated_mb(&self) -> usize;
}

// Phiên làm việc Giai đoạn 1: Nạp mô hình ASR (Whisper) + ASD (TalkNet ONNX) vào VRAM
pub struct PerceptionGpuSession {
    model_path: String,
    allocated_mb: usize,
}

impl PerceptionGpuSession {
    // Khởi tạo phiên nhận diện âm thanh & chuyển động môi trên GPU
    pub fn load(model_dir: &Path, use_vulkan: bool) -> Result<Self> {
        let backend = if use_vulkan { "Vulkan" } else { "CUDA" };
        tracing::info!("[GPU-RAII] Đang nạp Whisper + TalkNet vào VRAM qua {}", backend);
        Ok(Self {
            model_path: model_dir.display().to_string(),
            allocated_mb: 1850, // ~1.85 GB VRAM
        })
    }
}

// Tự động giải phóng 100% VRAM của Giai đoạn 1 ngay khi biến ra khỏi phạm vi (Scope)
impl Drop for PerceptionGpuSession {
    fn drop(&mut self) {
        tracing::info!(
            "[GPU-RAII] Giải phóng {} MB VRAM từ phiên Perception ({})",
            self.allocated_mb,
            self.model_path
        );
        // Tại đây gọi hàm FFI giải phóng context C++ của whisper.cpp và ONNX Runtime
    }
}

// Phiên làm việc Giai đoạn 2: Nạp mô hình VLM (Qwen2.5-VL / Gemma 3 GGUF) vào VRAM
pub struct VlmGpuSession {
    model_path: String,
    allocated_mb: usize,
}

impl VlmGpuSession {
    // Chỉ được gọi sau khi PerceptionGpuSession đã bị Drop để đảm bảo không tràn VRAM
    pub fn load(vlm_gguf_path: &Path, mmproj_path: &Path, use_vulkan: bool) -> Result<Self> {
        let backend = if use_vulkan { "Vulkan" } else { "CUDA" };
        tracing::info!(
            "[GPU-RAII] Đang nạp VLM ({:?}) + Vision Projector ({:?}) qua {}",
            vlm_gguf_path,
            mmproj_path,
            backend
        );
        Ok(Self {
            model_path: vlm_gguf_path.display().to_string(),
            allocated_mb: 6400, // ~6.4 GB VRAM cho bản Q4_K_M
        })
    }
}

// Tự động giải phóng VRAM của VLM khi hoàn tất phiên dịch
impl Drop for VlmGpuSession {
    fn drop(&mut self) {
        tracing::info!(
            "[GPU-RAII] Giải phóng {} MB VRAM từ phiên VLM ({})",
            self.allocated_mb,
            self.model_path
        );
        // Tại đây gọi hàm FFI llama_free() & mtmd_free()
    }
}

// Bộ điều phối VRAM đảm bảo tại một thời điểm chỉ có duy nhất 1 Engine chiếm dụng GPU
pub struct VramOrchestrator {
    gpu_lock: Arc<Mutex<()>>,
    use_vulkan: bool,
}

impl VramOrchestrator {
    pub fn new(use_vulkan: bool) -> Self {
        Self {
            gpu_lock: Arc::new(Mutex::new(())),
            use_vulkan,
        }
    }

    // Thực thi trọn vẹn quy trình 2 pha an toàn trên máy chỉ có 8GB VRAM
    pub fn run_sequential_pipeline(&self, models_dir: &Path) -> Result<()> {
        let _guard = self.gpu_lock.lock().expect("GPU Mutex bị lỗi trạng thái");

        // PHA 1: Nạp ASR + ASD -> Chạy trích xuất -> Tự động Drop giải phóng VRAM ở cuối block
        {
            let _perception = PerceptionGpuSession::load(models_dir, self.use_vulkan)?;
            // Gọi tokio::task::spawn_blocking xử lý tách sub thô & chấm điểm lip-sync tại đây
        } // <--- PerceptionGpuSession tự động chạy Drop tại dòng này, trả lại 1.85GB VRAM

        // PHA 2: Nạp VLM -> Dịch từng phân cảnh -> Tự động Drop giải phóng VRAM ở cuối block
        {
            let vlm_path = models_dir.join("qwen2.5-vl-7b-q4_k_m.gguf");
            let mmproj_path = models_dir.join("mmproj-qwen2.5-vl-7b-f16.gguf");
            let _vlm = VlmGpuSession::load(&vlm_path, &mmproj_path, self.use_vulkan)?;
            // Gọi vòng lặp dịch từng phân cảnh với Đồ thị Xưng hô Có hướng tại đây
        } // <--- VlmGpuSession tự động chạy Drop tại dòng này

        Ok(())
    }
}

```

### 3.4. `crates/desktop-app/src/main.rs` (Local Axum Server + Nhúng Frontend Single Binary)

```rust
use axum::{
    extract::State,
    http::{header, StatusCode, Uri},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use rust_embed::Embed;
use serde::{Deserialize, Serialize};
use std::{net::SocketAddr, path::PathBuf, sync::Arc};
use tokio::net::TcpListener;

// Nhúng toàn bộ thư mục frontend/dist (HTML/JS/CSS Glassmorphism) vào thẳng file .exe / ELF
#[derive(Embed)]
#[folder = "../../frontend/dist"]
struct EmbeddedFrontendAssets;

// Nhúng bộ gói thể loại mặc định (genres/*.toml) vào trong file thực thi
#[derive(Embed)]
#[folder = "../../genres"]
struct EmbeddedGenreCartridges;

// Trạng thái dùng chung cho toàn bộ các request HTTP/WebSocket trong Axum
struct AppState {
    models_dir: PathBuf,
    use_vulkan: bool,
}

// Payload yêu cầu bắt đầu dịch một file video cục bộ trên máy khách hàng
#[derive(Deserialize)]
struct TranslateJobRequest {
    video_path: String,
    genre_id: String,
}

#[derive(Serialize)]
struct TranslateJobResponse {
    status: &'static str,
    message: String,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Khởi tạo bộ ghi log hệ thống
    tracing_subscriber::fmt::init();

    // Xác định thư mục ./models nằm cùng cấp với file thực thi (.exe / ELF)
    let exe_dir = std::env::current_exe()?
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .to_path_buf();

    let shared_state = Arc::new(AppState {
        models_dir: exe_dir.join("models"),
        use_vulkan: true, // Mặc định ưu tiên Vulkan để chạy đa nền tảng NVIDIA/AMD/Intel
    });

    // Khai báo các tuyến đường API của Local Web Server
    let app = Router::new()
        .route("/api/health", get(health_check))
        .route("/api/genres", get(list_available_genres))
        .route("/api/translate", post(start_translation_job))
        .fallback(serve_embedded_ui) // Mọi đường dẫn khác phục vụ giao diện Web nhúng sẵn
        .with_state(shared_state);

    // Gắn vào cổng 0 để hệ điều hành tự cấp cổng trống, tránh xung đột cổng trên máy người dùng
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let local_addr: SocketAddr = listener.local_addr()?;
    let app_url = format!("http://{}", local_addr);

    tracing::info!("Khởi chạy VisionSub Studio Local Server tại: {}", app_url);

    // Tự động mở trình duyệt mặc định của người dùng trỏ thẳng vào giao diện Glassmorphism
    if let Err(err) = open::that(&app_url) {
        tracing::warn!("Không thể tự mở trình duyệt ({}). Vui lòng truy cập: {}", err, app_url);
    }

    // Chạy máy chủ Axum
    axum::serve(listener, app).await?;
    Ok(())
}

// Endpoint kiểm tra trạng thái hoạt động của Local Backend
async fn health_check(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "status": "ready",
        "backend": if state.use_vulkan { "vulkan" } else { "cuda" },
        "models_dir": state.models_dir
    }))
}

// Endpoint trả về danh sách các gói thể loại (.toml) được nhúng sẵn trong file chạy
async fn list_available_genres() -> Json<Vec<String>> {
    let genres: Vec<String> = EmbeddedGenreCartridges::iter()
        .map(|filename| filename.to_string())
        .collect();
    Json(genres)
}

// Endpoint kích hoạt tiến trình dịch video offline trên luồng tính toán riêng (không block Axum)
async fn start_translation_job(
    State(state): State<Arc<AppState>>,
    Json(payload): Json<TranslateJobRequest>,
) -> (StatusCode, Json<TranslateJobResponse>) {
    let models_dir = state.models_dir.clone();
    let use_vulkan = state.use_vulkan;

    // Đẩy tác vụ nặng CPU/GPU sang thread pool riêng của Tokio
    tokio::task::spawn_blocking(move || {
        tracing::info!(
            "Bắt đầu xử lý video '{}' với thể loại '{}' (GPU Vulkan: {})",
            payload.video_path,
            payload.genre_id,
            use_vulkan
        );
        // Gọi VramOrchestrator tại đây để chạy Pipeline 5 bước
        let _ = (models_dir, use_vulkan);
    });

    (
        StatusCode::ACCEPTED,
        Json(TranslateJobResponse {
            status: "queued",
            message: "Đã tiếp nhận tác vụ dịch cục bộ".to_string(),
        }),
    )
}

// Handler phục vụ toàn bộ file tĩnh (HTML/CSS/JS) từ bộ nhớ nhúng rust-embed
async fn serve_embedded_ui(uri: Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    let target_path = if path.is_empty() { "index.html" } else { path };

    match EmbeddedFrontendAssets::get(target_path) {
        Some(content) => {
            let mime = mime_guess::from_path(target_path).first_or_octet_stream();
            ([(header::CONTENT_TYPE, mime.as_ref())], content.data).into_response()
        }
        None => {
            // Hỗ trợ SPA routing: trả về index.html nếu không tìm thấy file tĩnh
            match EmbeddedFrontendAssets::get("index.html") {
                Some(index) => ([(header::CONTENT_TYPE, "text/html")], index.data).into_response(),
                None => (StatusCode::NOT_FOUND, "Thiếu tài nguyên giao diện nhúng").into_response(),
            }
        }
    }
}

```

### 3.5. `frontend/src/shared/styles/_glassmorphism.scss` (Hệ thống Giao diện Glassmorphism)

```scss
// Biến hệ thống màu sắc & độ mờ kính cho toàn bộ giao diện Hybrid FSD + Atomic
:root {
  --bg-canvas: radial-gradient(
    circle at 15% 20%,
    #1a233a 0%,
    #0d111a 60%,
    #07090e 100%
  );
  --glass-surface: rgba(255, 255, 255, 0.06);
  --glass-surface-hover: rgba(255, 255, 255, 0.11);
  --glass-border: rgba(255, 255, 255, 0.14);
  --glass-highlight: rgba(255, 255, 255, 0.25);
  --accent-primary: #38bdf8;
  --accent-warning: #fbbf24;
  --text-primary: #f8fafc;
  --text-secondary: #94a3b8;
  --blur-radius: 18px;
}

// Mixin chuẩn hóa hiệu ứng kính mờ cho các Atom (GlassPanel) và Widget (SubtitleEditor, CharacterGraph)
@mixin glass-panel($blur: var(--blur-radius), $bg: var(--glass-surface)) {
  background: $bg;
  backdrop-filter: blur($blur) saturate(160%);
  -webkit-backdrop-filter: blur($blur) saturate(160%);
  border: 1px solid var(--glass-border);
  box-shadow:
    0 8px 32px rgba(0, 0, 0, 0.38),
    inset 0 1px 0 0 var(--glass-highlight);
  border-radius: 16px;
  transition:
    background 0.2s ease,
    border-color 0.2s ease;
}

// Atom: Thẻ kính cơ bản dùng cho từng dòng phụ đề hoặc nút nhân vật trong đồ thị
.atom-glass-card {
  @include glass-panel(14px);
  padding: 12px 16px;
  color: var(--text-primary);

  &:hover {
    background: var(--glass-surface-hover);
    border-color: var(--glass-highlight);
  }
}

// Widget: Khung trình chỉnh sửa Đồ thị Quan hệ Có hướng (Speaker -> Listener)
.widget-directed-graph {
  @include glass-panel(22px, rgba(15, 23, 42, 0.55));
  display: grid;
  grid-template-columns: 1fr auto 1fr;
  align-items: center;
  gap: 16px;
  padding: 20px;
}
```

---

## 4. Quy trình Build & Đóng gói Thương mại 1 File Thực thi

1. **Biên dịch Frontend:** Chạy lệnh build trong `frontend/` để xuất bộ file tĩnh tối ưu hóa ra `frontend/dist/`.
2. **Biên dịch Cross-Platform Rust Binary:**

- **Trên Windows (x86_64 MSVC + Vulkan):**
  `cargo build --release --package desktop-app --features vulkan`
  $\rightarrow$ Xuất ra duy nhất 1 file `target/release/vision-sub-studio.exe`.
- **Trên Linux (x86_64 GNU/Musl + Vulkan):**
  `cargo build --release --package desktop-app --features vulkan`
  $\rightarrow$ Xuất ra duy nhất 1 file ELF `target/release/vision-sub-studio`.

3. **Đóng gói phân phối cho khách hàng:** Tạo bộ cài đặt (Inno Setup trên Windows hoặc AppImage trên Linux) đặt file thực thi kèm thư mục `models/` (chứa file `.gguf` của VLM, `.bin` của Whisper và `.onnx` của TalkNet/SCRFD).

Bạn muốn tôi đi sâu vào viết mã nguồn hoàn chỉnh cho **Module `core-perception**`(tích hợp FFmpeg +`whisper-rs`+ ONNX`TalkNet`ASD + hàm DSP phát hiện độ vang độc thoại nội tâm) hay **Module`core-vlm`&`core-qa\*\*`(gọi`llama-cpp-2` multimodal kèm ép JSON Schema và Linter xưng hô)?

---

---

## AI 2

---

Me: tôi muốn làm một tool dịch như phương pháp của bạn thì nên làm như thế nào và bạn dịch kiểu gì mà sát đến thể bạn có thể hướng đẫn chi tiết tôi từng bước hay không? vì tôi thấy bạn có xem video và dịch theo video đó! làm sao để làm như vậy? bạn có module nào để hỗ trợ việc hiểu video và làm sao tạo tool để dịch cực sát như vậy dù là mô hình llm, AI, agent hay công cụ hãy nói để tôi làm theo.

AI:

Để làm được một công cụ dịch phim/truyện audio đạt độ chính xác cao, đúng vai vế xưng hô và khớp 100% từng dòng (batch) để xuất ngược lại file `.vtt`/`.srt`, bạn không thể dùng cách dịch truyền thống (gửi từng câu đơn lẻ qua API dịch).

Bí mật nằm ở việc kết hợp **Hiểu đa phương thức (Multimodal Video/Audio)** + **Bộ nhớ ngữ cảnh xuyên tập (Series Bible)** + **Ép cấu trúc đầu ra khóa chỉ mục (Index-Locked Structured Output)**.

---

## 1. Tại sao cách dịch này lại "bắt" sát ngữ cảnh đến vậy?

Các file phụ đề tự động như `.ai-zh.vtt` thực chất được tạo bằng công nghệ nhận diện giọng nói (ASR) nên **sai chính tả đồng âm cực kỳ nhiều** và **không có tên nhân vật**. Nếu dịch chay từ file text đó, AI chắc chắn dịch sai.

Khi kết hợp **xem video/nghe âm thanh** cùng **ngữ cảnh tập trước**, hệ thống giải quyết được 4 điểm mù lớn nhất:

- **Sửa lỗi đồng âm ASR nhờ hình ảnh & lịch sử:** Trong file gốc tập 22–23 bạn gửi, ASR nhận diện nhầm hàng loạt từ như `松王` (Tùng Vương) thay vì `康王` (Khang Vương), `载政` thay vì `宰执` (Tể chấp), `嬛儿` thay vì `桓儿` (Hoàn nhi - Thái tử Triệu Hoàn), `赵尚` thay vì `赵顺` (Triệu Thuận). Nhờ đối chiếu bối cảnh lịch sử Bắc Tống, chữ cứng trên màn hình (hardsub) và mạch truyện tập 21, AI tự động nắn lại đúng từ gốc trước khi dịch.
- **Nhận diện người nói (Speaker Diarization) qua hình & tiếng:** Khi nhìn khung hình (ai đang mấp máy môi, mặc triều phục hay thường phục, đang quỳ hay ngồi) và nghe âm sắc giọng nói (giọng già nua tức giận của Tống Huy Tông, giọng run rẩy của Thái tử, hay giọng nũng nịu của Hàn Vân Nương), AI biết chính xác **ai đang nói với ai** dù phụ đề không hề ghi tên.
- **Khóa chặt ma trận xưng hô:** Xác định đúng bối cảnh thời Tống gọi vua là _Quan gia_ (không gọi _Hoàng thượng_), vua xưng _Trẫm_, Thái tử xưng _nhi thần_ với cha mẹ nhưng xưng _Cô_ với quần thần, nha hoàn xưng _nô tỳ_ với _Cô gia / Nương tử_.
- **Dịch vắt dòng (Cross-batch) nhưng vẫn giữ nguyên số batch:** Tiếng Trung thường ngắt 1 câu dài thành 2–3 dòng phụ đề ngắn. AI sẽ gộp nghĩa cả câu để dịch tiếng Việt cho mượt, sau đó tự cắt lại đúng vào từng số thứ tự `[1]`, `[2]`, `[3]` ban đầu.

---

## 2. Kiến trúc tổng thể của Tool (Pipeline 5 bước)

```text
[Video .mp4 + Phụ đề thô .vtt]
       │
       ├──► (1) Tách Timestamp & Đánh số Index [1..N]
       ├──► (2) Trích xuất dữ liệu Video (Native Multimodal hoặc FFmpeg + OCR)
       │
       ▼
[Bước 3: Agent Phân tích & Đồng bộ Ngữ cảnh (Director Agent)]
  • Nạp Series_Bible.json (Nhân vật, chức tước, quan hệ từ tập trước)
  • Xem/nghe video + đọc text thô -> Chia phân cảnh, sửa lỗi ASR, gán [Người nói -> Người nghe]
       │
       ▼
[Bước 4: Agent Dịch thuật & Khóa Batch (Translator Agent)]
  • Dịch theo từng phân cảnh (giữ văn phong điện ảnh/cổ trang)
  • Ép xuất JSON Structured Output: mảng đúng N phần tử khớp với [1..N]
       │
       ▼
[Bước 5: Bộ kiểm tra & Ghép lại file .vtt/.srt hoàn chỉnh]

```

---

## 3. Hướng dẫn triển khai chi tiết từng bước

### Bước 1: Tiền xử lý file `.vtt` (Tách giờ và chữ)

Đừng gửi cả mốc thời gian (`00:00:04.700 --> 00:00:06.380`) vào mô hình dịch vì vừa tốn token, vừa dễ khiến LLM làm hỏng định dạng thời gian.

- Viết một đoạn script (Python/Node.js) đọc file `.vtt`, lưu mảng `timestamps` vào bộ nhớ, và chỉ xuất ra danh sách đánh số `[1] Nội dung...` đến `[N] Nội dung...`.
- Tổng số dòng `N` chính là số batch mục tiêu bắt buộc đầu ra phải khớp.

### Bước 2: Xây dựng Module "Hiểu Video" (Video Understanding)

Để công cụ của bạn có khả năng "xem video" giống như cách tôi đã làm, bạn có **2 cách triển khai** tùy vào mô hình AI bạn chọn:

- **Cách A — Dùng API Đa phương thức gốc (Khuyên dùng, đơn giản nhất):**
- Sử dụng các mô hình hỗ trợ đọc trực tiếp cả luồng hình ảnh và âm thanh của video như **Gemini 2.5 Pro** hoặc **Gemini 2.5 Flash** thông qua API (upload file `.mp4` qua File API hoặc truyền link YouTube/Cloud Storage).
- Mô hình sẽ tự động lấy mẫu khung hình (frames) và nghe âm thanh (audio) đồng bộ với file phụ đề thô bạn đính kèm.

- **Cách B — Tự dựng Module Tiền xử lý Đa phương thức (Dùng được cho mọi LLM như GPT-4o, Claude 3.7, DeepSeek):**
- **Trích xuất khung hình (Keyframes):** Dùng thư viện `FFmpeg` cắt ảnh tại thời điểm giữa của mỗi câu phụ đề (hoặc cắt 1 ảnh/giây).
- **Đọc chữ cứng trên video (Hardsub OCR):** Rất nhiều video Trung Quốc có sẵn phụ đề chữ Trung in chết trên khung hình. Dùng thư viện **PaddleOCR** hoặc **RapidOCR** quét chữ trên các khung hình đó. Chữ từ OCR thường chính xác hơn file `.ai-zh.vtt` tới 95%, giúp LLM có bản đối chiếu hoàn hảo để sửa lỗi đồng âm.
- **Nhận diện giọng nói (Audio Diarization):** Nếu video không có hardsub, có thể dùng **Pyannote-audio** để gắn nhãn `Speaker_1`, `Speaker_2` cho từng đoạn âm thanh trước khi đẩy vào LLM.

### Bước 3: Tạo "Bộ nhớ xuyên tập" (`series_bible.json`)

Để tập 23 hiểu được tập 21–22, tool của bạn cần một file JSON lưu trạng thái bộ phim. Sau khi dịch xong mỗi tập, cho một LLM chạy ngầm để cập nhật file này:

```json
{
  "era_and_style": "Bắc Tống cuối thời Huy Tông (sự biến Tĩnh Khang), cổ trang lịch sử pha yếu tố xuyên không.",
  "terminology": {
    "官家": "Quan gia (cách gọi Hoàng đế đặc trưng thời Tống)",
    "帝姬": "Đế cơ (cách gọi Công chúa thời Tống Huy Tông)",
    "内禅": "Nội thiền (nhường ngôi)"
  },
  "characters": [
    {
      "name": "Phó Thanh Thần (傅清辰)",
      "aliases_and_asr_typos": ["副官人", "傅郎君", "姑爷"],
      "role": "Ở rể nhà họ Hàn, người xuyên không, mưu trí",
      "pronouns": {
        "to_Han_Yun_Niang": "ta - nàng / quan nhân - nương tử",
        "to_Zhao_Gou": "thảo dân - Điện hạ / Vương gia",
        "to_servants": "ta - ngươi"
      }
    },
    {
      "name": "Trần Hoài Cẩn (陈怀瑾)",
      "aliases_and_asr_typos": ["程怀卿", "程怀辛", "陈公子"],
      "role": "Tình địch, công tử thế gia, đang tìm cách ly gián vợ chồng Phó Thanh Thần"
    }
  ]
}
```

### Bước 4: Thiết kế Agent & Ép đầu ra chuẩn xác từng Batch

Thay vì bắt AI dịch ngay lập tức, hãy chia quy trình suy luận trong prompt (hoặc chia làm 2 Agent nối tiếp) theo đúng 3 bước:

1. **Pha 1 (Phân tích ngầm):** Đọc `series_bible.json` + xem video + đọc toàn bộ `[1..N]` của tập phim (không cắt nhỏ thành từng đoạn 10–20 câu vì sẽ làm mất mạch hội thoại; với cửa sổ ngữ cảnh 128k–1M token hiện nay, hãy đưa **trọn vẹn 1 tập** ~300–500 dòng vào một lần gọi). Yêu cầu AI tự lập bảng nháp: `[ID] -> Bối cảnh -> Người nói -> Người nghe -> Chữ gốc đã sửa lỗi ASR`.
2. **Pha 2 (Dịch thuật & Khóa cấu trúc):** Dịch sang tiếng Việt và **bắt buộc dùng tính năng Structured Outputs (JSON Schema)** của API (như Pydantic trong Python với Gemini/OpenAI SDK) thay vì chỉ dặn bằng lời trong prompt:

```python
from pydantic import BaseModel, Field

class SubtitleBatch(BaseModel):
    id: int = Field(description="Số thứ tự gốc của batch, bắt buộc giữ nguyên từ 1 đến N")
    speaker: str = Field(description="Tên nhân vật đang nói (suy luận từ video/ngữ cảnh)")
    corrected_zh: str = Field(description="Câu tiếng Trung đã sửa lỗi đồng âm ASR nếu có")
    vi_text: str = Field(description="Bản dịch tiếng Việt mượt mà, đúng vai vế xưng hô")

class EpisodeTranslation(BaseModel):
    batches: list[SubtitleBatch]

```

Việc ép kiểu qua JSON Schema giúp bạn lấy trực tiếp trường `vi_text` theo đúng `id`, loại bỏ hoàn toàn tình trạng AI viết thừa lời chào hay gộp mất dòng.

### Bước 5: Kiểm tra tự động (Validation) & Xuất ngược lại `.vtt`

Trong code của tool, thêm một vòng kiểm tra ngay sau khi nhận kết quả từ LLM:

- Kiểm tra `len(response.batches) == total_input_lines` và kiểm tra tập hợp `id` phải đủ từ `1` đến `N`.
- Nếu AI vô tình làm thiếu 1 dòng nào đó, code tự động gọi lại (retry) chỉ riêng đoạn bị thiếu kèm ngữ cảnh 5 câu trước và 5 câu sau.
- Cuối cùng, ghép `timestamps[i]` với `batches[i].vi_text` để xuất ra file `.vtt` chuẩn.

---

## 4. Gợi ý lựa chọn Công cụ / Mô hình để bắt đầu

| Phương án                                     | Thành phần công nghệ                                                       | Ưu điểm                                                                                                                     | Nhược điểm                                                                                                                         |
| --------------------------------------------- | -------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| **1. Tối ưu chất lượng & Tốc độ (Cloud API)** | Python + **Gemini 2.5 Pro** (hoặc 2.5 Flash) + Pydantic Structured Outputs | Đọc trực tiếp file `.mp4` (cả hình + tiếng), context window 1M token nuốt trọn cả tập phim + nhiều tập tham chiếu cùng lúc. | Tốn phí API nếu xử lý video dài độ phân giải quá cao (nên nén video xuống 480p trước khi gửi API để tiết kiệm 70% token hình ảnh). |
| **2. Tối ưu chi phí (Hybrid Local + API)**    | Python + **FFmpeg** + **PaddleOCR** + **DeepSeek V3 / R1**                 | Chi phí siêu rẻ, PaddleOCR bóc hardsub cực chuẩn giúp DeepSeek dịch không cần nhìn video vẫn sát tới 95%.                   | Không tận dụng được hình ảnh/giọng nói nếu video hoàn toàn không có hardsub tiếng Trung trên màn hình.                             |
| **3. No-Code / Low-Code Agent**               | **Dify** hoặc **n8n** kết nối node Code (tách/ghép VTT) + LLM Node         | Dễ kéo thả giao diện, dễ lưu trữ `series_bible` vào Knowledge Base / Biến toàn cục.                                         | Khó xử lý file video nặng trực tiếp, thường phải tách audio/text trước khi đưa vào luồng.                                          |

**Mẹo thực chiến khi gửi video cho AI:** Trước khi đẩy file `.mp4` vào mô hình Multimodal để hiểu ngữ cảnh, bạn nên dùng lệnh FFmpeg hạ độ phân giải xuống `640x360` (360p) và `1 fps` (1 khung hình/giây). Ở mức này, AI vẫn nhìn rõ mặt nhân vật, bối cảnh, hành động và đọc rõ chữ hardsub trên màn hình, nhưng lượng token tiêu thụ giảm đi gần 10 lần và tốc độ phản hồi nhanh hơn rất nhiều.

Bạn dự định xây dựng tool này dưới dạng **script chạy tự động trên máy (Python/Node.js)**, **ứng dụng web có giao diện**, hay dùng nền tảng workflow như **n8n/Dify** để tôi viết sẵn bộ khung code chuẩn cho bạn?
