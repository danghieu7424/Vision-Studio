# Kế hoạch train model lõi trên Google Colab

## Mục tiêu

Tạm dừng phát triển tính năng mới trong VisionSub Studio để tập trung tạo **context analyzer core**:

- nhận video/audio chunk;
- hiểu ASR/OCR/evidence và trạng thái nhân vật;
- phân loại utterance, speaker, speech mode và screen text;
- xuất output pipe ổn định: SPK, UTT, TXT;
- chưa dịch bằng HY-MT2;
- chưa export ONNX production cho tới khi model vượt baseline.

## Vai trò điều phối

Tôi sẽ điều phối theo từng phiên:

1. Chốt mục tiêu của phiên.
2. Chuẩn bị hoặc chỉnh notebook/script.
3. Kiểm tra dữ liệu, VRAM và checkpoint trước khi train.
4. Chạy thử một batch nhỏ trước.
5. Theo dõi loss, lỗi schema và mẫu output.
6. Lưu checkpoint/log vào Google Drive hoặc Hugging Face Hub.
7. Đánh giá trước khi cho phép chuyển phase.
8. Ghi lại lỗi để phiên Colab sau có thể resume.

Bạn cần gửi lại cho tôi output chính của mỗi phiên: loại GPU, lỗi, loss, checkpoint path và vài mẫu dự đoán.

## Vì sao dùng Colab

Máy hiện tại không nên chịu trách nhiệm train multimodal model. Colab cung cấp GPU theo availability, nhưng tài nguyên và thời lượng không cố định; free runtime thường có thể bị ngắt và giới hạn tối đa khoảng 12 giờ. Vì vậy checkpoint phải được lưu thường xuyên, không lưu chỉ trong thư mục tạm của runtime.

Nguồn tham khảo: [Colab FAQ](https://research.google.com/colaboratory/faq.html).

## Lựa chọn model ban đầu

### Pilot bắt buộc

Bắt đầu bằng một pilot nhỏ, không dùng video dài:

- checkpoint ban đầu: Qwen2.5-Omni-3B hoặc model tương đương;
- chỉ dùng Thinker/text output, bỏ Talker;
- LoRA/QLoRA, không full fine-tune;
- chunk dài 8–15 giây trong pilot;
- batch size vật lý = 1, gradient accumulation để tăng batch hiệu dụng;
- output chỉ gồm SPK/UTT/TXT;
- dataset pilot khoảng 100–300 mẫu đã kiểm tra thủ công.

Qwen2.5-Omni hỗ trợ text, image, audio và video; model card chính thức có hướng dẫn Transformers và notebook Colab/Kaggle. Cần kiểm tra license của checkpoint đã chọn trước khi phát hành model hoặc đưa vào sản phẩm:

- [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B)
- [Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B)

### Chưa dùng ngay

Không bắt đầu bằng:

- full fine-tune;
- scene dài vài phút;
- train audio tower toàn bộ;
- 4-bit cho vision/audio encoder;
- export ONNX trước khi có checkpoint tốt;
- gộp HY-MT2 vào loss của context analyzer.

## Phân chia dữ liệu

Mỗi mẫu train cần có:

- media chunk;
- thời gian bắt đầu tuyệt đối của chunk;
- timestamp tương đối trong target;
- ASR evidence nếu có;
- OCR candidates nếu có;
- prev_state của speaker/character;
- target output đã kiểm tra.

Mẫu target:

    SPK|S1|nam áo xanh góc trái|trầm ấm
    UTT|00.40|01.10|S1|oral|low|À... thì ra là ngươi.
    TXT|00.40|01.10|sub|啊……原来是你。

Chia dataset:

- train: 80%;
- validation: 10%;
- test cố định: 10%;
- test khó riêng: filler ngắn, nhạc nền, reverb, giọng giống nhau, chữ nhỏ, watermark, câu sát biên chunk.

Không để clip hoặc cùng một cảnh lọt vào cả train và test.

## Các phase train

### Phase A — Kiểm tra notebook

Mục tiêu: chứng minh Colab tải model, processor và một sample thành công.

Đầu ra bắt buộc:

- GPU name và VRAM;
- package versions;
- model load thành công;
- processor đọc được audio/video;
- một lần generate thành công;
- lưu environment information.

Chưa train nếu bước này chưa ổn định.

### Phase B — Overfit test

Dùng 8–16 mẫu.

Mục tiêu:

- loss giảm;
- model học được format SPK/UTT/TXT;
- output parse được;
- model không bỏ qua filler ngắn;
- không sinh markdown hoặc giải thích ngoài schema.

Nếu không overfit được tập rất nhỏ thì chưa được mở rộng dataset.

### Phase C — Pilot LoRA

Dùng dataset pilot 100–300 mẫu.

Theo dõi:

- train loss và validation loss;
- schema-valid rate;
- timestamp-valid rate;
- speaker ID consistency;
- speech mode accuracy;
- screen-text kind accuracy;
- recall của filler ngắn;
- thời gian và VRAM mỗi step.

Mỗi checkpoint phải có:

- adapter;
- tokenizer/processor config;
- training config;
- git commit hoặc source revision;
- metrics JSON;
- sample predictions.

### Phase D — Mở rộng dữ liệu

Chỉ mở rộng sau khi Phase C đạt ngưỡng đã đặt. Khi đó tăng dần:

1. 1.000 mẫu;
2. thêm mẫu khó;
3. chunk 15–25 giây;
4. thêm prev_state nhiều bước;
5. chỉ sau đó thử chunk tới 35 giây.

Không tăng model size và sequence length cùng một lần.

### Phase E — Đánh giá độc lập

Chạy test cố định không được dùng trong train. So sánh với baseline hiện tại:

- OCR precision/recall;
- ASR segment recall và WER nếu có transcript chuẩn;
- timestamp error;
- speaker consistency;
- speech mode accuracy;
- subtitle/caption/watermark classification;
- tỷ lệ output parse thành công;
- tốc độ inference và mức dùng VRAM.

Chỉ khi Phase E đạt thì mới xem xét export ONNX hoặc nối vào Rust production.

## Cấu hình tiết kiệm VRAM

Nguyên tắc mặc định:

- QLoRA/LoRA;
- mixed precision phù hợp GPU;
- gradient checkpointing;
- micro-batch 1;
- gradient accumulation;
- giới hạn số frame và độ dài audio trong pilot;
- không giữ toàn bộ video trong RAM;
- dùng save_steps nhỏ;
- resume từ checkpoint sau mỗi lần runtime bị ngắt.

Các tham số cụ thể phải được chọn sau khi biết GPU thật của phiên Colab. Không đoán VRAM từ tên gói Colab vì GPU được cấp có thể thay đổi.

## Quy tắc lưu trữ

Runtime Colab là tạm thời. Mỗi notebook phải:

1. mount Google Drive hoặc đăng nhập Hugging Face Hub;
2. tạo thư mục run có timestamp;
3. lưu config ngay đầu run;
4. lưu checkpoint định kỳ;
5. lưu metrics và sample predictions;
6. test resume trước khi chạy lâu.

Không coi thư mục /content là nơi lưu duy nhất.

## Quy trình mỗi phiên Colab

### Trước khi chạy

Bạn gửi cho tôi:

- đang dùng Colab Free, Pro hay Pay As You Go;
- GPU được cấp;
- dataset đã có chưa và ở đâu;
- link notebook hoặc lỗi hiện tại;
- muốn chạy phase nào.

### Trong phiên

Tôi sẽ đưa đúng các cell cần chạy theo thứ tự:

1. setup;
2. kiểm tra GPU;
3. mount storage;
4. cài phiên bản package đã khóa;
5. kiểm tra dataset;
6. load model;
7. chạy một sample;
8. overfit test hoặc train phase hiện tại;
9. validate;
10. save checkpoint.

Không chạy toàn bộ training dài trước khi cell kiểm tra nhỏ thành công.

### Sau phiên

Bạn gửi:

- log cuối;
- checkpoint đã lưu;
- metrics.json;
- 5–10 output dự đoán;
- lỗi hoặc warning;
- GPU và thời gian chạy.

Tôi sẽ quyết định phiên tiếp theo là tiếp tục, sửa dữ liệu, giảm cấu hình hay quay lại phase trước.

## Tiêu chí dừng hoặc quay lui

Dừng run nếu:

- loss là NaN;
- VRAM tăng liên tục;
- output không còn parse được;
- validation giảm mạnh trong khi train loss tiếp tục giảm;
- model bỏ hết câu ngắn;
- checkpoint không thể resume;
- Colab sắp hết runtime mà chưa lưu checkpoint.

Quay về checkpoint tốt nhất, không mặc định dùng checkpoint cuối.

## Kết quả cần đạt trước khi quay lại dự án Rust

Model core phải đạt:

- schema-valid rate cao trên test cố định;
- timestamp hợp lệ;
- không mất filler quan trọng;
- speaker state không đổi ID vô lý giữa các chunk;
- phân biệt được sub/cap/ignore trên bộ test;
- có checkpoint và adapter tái lập được;
- có script inference offline;
- có bộ test nhỏ chạy được ngoài Colab.

Sau đó mới quay lại tích hợp Rust, trước hết bằng backend Python/Ollama hoặc service local để kiểm chứng; ONNX là bước export sau cùng.

## Việc cần bạn chuẩn bị ngay

1. Tạo hoặc chọn Google Colab runtime có GPU.
2. Chuẩn bị Google Drive/Hugging Face Hub để lưu checkpoint.
3. Xác định dataset hiện có: video, audio, transcript, OCR và nhãn target.
4. Gửi cho tôi ảnh hoặc text của GPU trong Colab.
5. Gửi 3–5 mẫu dữ liệu thật đại diện cho bài toán.
6. Cho biết bạn muốn dùng checkpoint Qwen2.5-Omni-3B trước hay đã có model nền khác.

