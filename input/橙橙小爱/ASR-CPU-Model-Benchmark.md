# Benchmark ASR tiếng Trung trên CPU — 橙橙小爱

Ngày chạy: 2026-12-02 (các lượt trước); bổ sung FunASR ONNX ngày 2026-12-03.

## Kết luận

Trong ba cấu hình được chạy đủ sáu tập, Qwen3-ASR-0.6B cho CER thấp nhất: 7,30% (343 lỗi trên 4.701 ký tự), với 13 phút 40 giây suy luận. FunASR Paraformer-zh PyTorch đạt 8,38% (394/4.701) trong 1 phút 17 giây. Bản FunASR ONNX đạt 9,81% (461/4.701) trong 1 phút 09 giây sau warm-up: nhanh hơn bản PyTorch khoảng 10,6%, nhưng kém hơn 1,43 điểm CER. ONNX chỉ cải thiện 0,59 điểm so với baseline Sherpa text-only 10,40%. FireRedASR-AED-L được chạy hết EP01 theo phạm vi đã chọn: CER 8,87% và RTF 1,78; không chạy EP02–EP06.

Khuyến nghị: Qwen vẫn phù hợp khi ưu tiên chất lượng; bản FunASR PyTorch vẫn là lựa chọn cân bằng tốt hơn trong phép thử này. ONNX có lợi thế tốc độ nhỏ nhưng giảm chất lượng so với PyTorch, vì vậy chưa thay thế Sherpa hay được đưa vào pipeline production.

## Môi trường và phạm vi

- CPU: Intel Core i5-10400F, 6 nhân / 12 luồng; các lượt PyTorch/FunASR đặt 12 threads, CPU-only.
- Dữ liệu: vocal-clean 16 kHz đã có sẵn của EP01–EP06 và các VTT tiếng Trung chuẩn do người dùng cung cấp.
- Model được so sánh đủ sáu tập: Qwen3-ASR-0.6B; FunASR `paraformer-zh` + `fsmn-vad` + `ct-punc` qua PyTorch; cùng cấu hình FunASR qua ONNX Runtime.
- Sherpa được lấy từ VTT cache hiện có để làm baseline text-only; không chạy lại trong lượt benchmark này.
- FireRedASR-AED-L chỉ chạy EP01 theo quyết định phạm vi của người dùng sau khi đo pilot; không suy rộng điểm EP01 thành kết quả sáu tập.
- Không chạy Kaggle, không training và không thay đổi mã/pipeline production. PyTorch CPU chỉ được dùng để export model sang ONNX; inference benchmark ONNX chạy bằng ONNX Runtime CPU.

## Cách chấm

- Chỉ lấy cue thoại `line:90%` từ VTT tham chiếu; sau chuẩn hóa có 4.701 ký tự. Caption `line:20%` không được tính.
- Chuẩn hóa NFKC, bỏ dấu câu và khoảng trắng, giữ nguyên chữ số; CER dùng khoảng cách Levenshtein chia cho số ký tự tham chiếu.
- Đây là CER text-only trên transcript nối liền, không chấm timestamp, dấu câu, speaker hay bản dịch. Vì vậy không so trực tiếp với CER 13,43% trong [VAD-Sherpa-Benchmark.md](./VAD-Sherpa-Benchmark.md), vốn dùng căn chỉnh cue có dung sai thời gian và tập ký tự khác.
- Qwen dùng các cửa sổ 90 giây, không overlap, `max_new_tokens=512`; lần gọi toàn tập với giới hạn mặc định 512 token bị cắt giữa transcript nên không được dùng làm kết quả.
- FunASR dùng FSMN-VAD và CT-Punc cùng Paraformer; lượt Paraformer không VAD ban đầu không được dùng trong bảng chính vì chất lượng EP01 kém rõ rệt.
- FunASR ONNX dùng cùng SeACo Paraformer, FSMN-VAD và CT-Transformer. Các repository ModelScope chỉ cung cấp checkpoint PyTorch, nên lần chạy đầu export ONNX bằng FunASR `1.4.29`; `funasr-onnx` `0.4.11` và ONNX Runtime `1.24.4` dùng cho inference. PyTorch `2.5.1+cpu` chỉ tham gia export; lần benchmark PyTorch trước dùng PyTorch `2.15.0+cpu`, nên phiên bản exporter không hoàn toàn trùng.
- ONNX inference dùng 12 luồng CPU. Thời gian benchmark loại trừ lần warm-up; tổng inference gồm VAD, cắt/lưu đoạn thoại, ASR và punctuation. Thời gian tải/export và khởi tạo session được báo riêng.
- FireRed dùng beam 1, batch 1, cửa sổ 55 giây không overlap để tuân thủ giới hạn đầu vào tối đa 60 giây của model.
- Thời gian suy luận không gồm download và nạp model. Với các model CPU-only, RTF = thời gian suy luận / thời lượng audio.

## Kết quả tổng hợp

| Model / cấu hình | Phạm vi | CER | Lỗi / tham chiếu | Thời gian suy luận | RTF |
|---|---:|---:|---:|---:|---:|
| Qwen3-ASR-0.6B, cửa sổ 90 giây | EP01–EP06 | **7,30%** | 343 / 4.701 | 820,37 giây (13:40) | 0,434 |
| FunASR Paraformer-zh + FSMN-VAD + CT-Punc | EP01–EP06 | 8,38% | 394 / 4.701 | 76,82 giây (1:17) | 0,041 |
| FunASR SeACo Paraformer + FSMN-VAD + CT-Transformer (ONNX Runtime CPU) | EP01–EP06 | 9,81% | 461 / 4.701 | 68,68 giây (1:09; warm-up/setup loại trừ) | 0,036 |
| Sherpa vocal-clean, VTT cache, text-only | EP01–EP06 | 10,40% | 489 / 4.701 | Không đo trong lượt này | — |
| FireRedASR-AED-L, beam 1, cửa sổ 55 giây | Chỉ EP01 | 8,87% | 97 / 1.094 | 654,24 giây (10:54) | 1,778 |

Tổng audio sáu tập dài 1.892,06 giây (31:32). Qwen cải thiện 1,08 điểm CER so với FunASR PyTorch nhưng cần khoảng 10,7 lần thời gian suy luận. FunASR ONNX nhanh hơn PyTorch 10,6% nhưng thêm 67 lỗi ký tự; nó xử lý khoảng 27,5 lần thời lượng audio trong một giây benchmark sau warm-up. So với Sherpa text-only, bản ONNX giảm 28 lỗi trên 4.701 ký tự.

## CER theo tập

| Tập | Ký tự tham chiếu | Qwen CER | FunASR PyTorch CER | FunASR ONNX CER | Sherpa text-only CER |
|---|---:|---:|---:|---:|---:|
| EP01 | 1.094 | 4,30% | 5,58% | 9,51% | 11,06% |
| EP02 | 892 | 9,19% | 9,98% | 10,99% | 11,55% |
| EP03 | 1.084 | 8,03% | 8,03% | 8,86% | 8,49% |
| EP04 | 667 | 9,30% | 9,90% | 10,49% | 12,44% |
| EP05 | 511 | 5,28% | 6,65% | 8,81% | 7,05% |
| EP06 | 453 | 8,39% | 12,58% | 10,60% | 11,92% |

## Thử nghiệm FunASR ONNX

- Đã export ba model SeACo Paraformer, FSMN-VAD và CT-Transformer từ checkpoint ModelScope rồi chạy inference bằng ONNX Runtime CPU; không dùng GPU.
- VAD phát hiện 374 đoạn thoại; ASR trả trường timestamp ở cả 374 đoạn. Benchmark này chỉ chấm CER text, chưa đánh giá độ chính xác timestamp; timestamp hiện tương đối theo từng đoạn và chưa được cộng offset về timeline episode.
- `crates/core-onnx` không được dùng: nó là thử nghiệm Rust độc lập để chọn ONNX execution provider, không phải runtime/bộ đệm kết quả cần thiết cho FunASR. Benchmark inference chạy trực tiếp bằng `funasr-onnx`/ONNX Runtime.

## Nạp model và giới hạn

- Qwen lần đầu mất 175 giây cho tải/nạp model; lần nạp từ cache mất khoảng 6,5 giây. Suy luận sáu tập dùng cùng model đã nạp.
- FunASR lần khởi tạo đầu mất 195 giây cho tải/nạp các model ASR, VAD và punctuation; lượt dùng cache mất 37 giây.
- FunASR ONNX lần đầu mất 227,61 giây để tải/export model và khởi tạo session; lần khởi tạo từ cache mất 20,00 giây. Chỉ thời gian inference sau warm-up được dùng trong bảng.
- FireRed weights chiếm 4,68 GB, tải lần đầu mất khoảng 7 phút. Nạp model mất 15,58 giây. Checkpoint yêu cầu `argparse.Namespace`; để giữ `weights_only=True`, lượt chạy chỉ allowlist kiểu này thay vì tắt chế độ nạp an toàn.
- Pilot FireRed beam 3 mất 346,31 giây cho 55 giây audio và đã dừng; benchmark EP01 cuối dùng beam 1. Do thời gian CPU cao, không chạy EP02–EP06.
- Người dùng cho biết VTT chuẩn đạt 99,98%; benchmark này không xác minh độc lập độ chính xác của tham chiếu.
- Các lượt chia audio không overlap có thể làm lỗi tại biên chunk; metric chỉ đo transcript text, không đo căn thời gian.
