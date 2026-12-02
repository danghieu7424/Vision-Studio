# Báo cáo kiểm thử VAD + Sherpa — 橙橙小爱

Ngày chạy: 2026-12-02

## Kết luận

Với 6 tập và bản tiếng Trung chuẩn do người dùng cung cấp, cấu hình VAD tốt nhất trong 5 cấu hình đã thử đạt 86,57% accuracy gộp (CER 13,43%). Chỉ EP03 đạt trên 90%; chưa cấu hình nào đạt tiêu chí 90% trên tất cả các tập. Thay đổi VAD giúp cải thiện một phần nhưng chưa đủ để đưa Sherpa lên ngưỡng yêu cầu.

Không thay đổi cấu hình hoặc pipeline production. Các kết quả này chỉ là benchmark offline.

## Dữ liệu và giới hạn tham chiếu

- Audio đầu vào: vocal-clean 16 kHz đã có sẵn tại `.tmp_EP01` đến `.tmp_EP06`; không chạy lại tách vocal, OCR, dịch hoặc TTS.
- Bản tham chiếu: các file `EP01_accurate.zh.vtt` đến `EP06_accurate.zh.vtt` trong thư mục này. Người dùng cho biết bản Trung chuẩn đạt 99,98%; giá trị đó được xem là thông tin do người dùng cung cấp và chưa được kiểm chứng độc lập.
- ASR: Sherpa-ONNX SenseVoice int8, ngôn ngữ `zh`, CPU.
- Đối chiếu: bỏ tag người nói, dấu câu và khoảng trắng; gom cue theo thời gian với dung sai 500 ms; đo CER theo ký tự trên 4.951 ký tự tham chiếu. Accuracy = 1 − CER. Đây là phép đo transcript theo mốc thời gian, không phải đánh giá chất lượng bản dịch.

## Cấu hình và kết quả gộp

VAD dùng frame RMS 20 ms. Cấu hình hiện tại là ngưỡng 0,018, hangover 240 ms, padding 80 ms.

| Cấu hình | Ngưỡng | Hangover | Padding | Số đoạn VAD | Accuracy | CER | Lỗi / ký tự | Tập >= 90% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0,018 | 240 ms | 80 ms | 808 | 84,99% | 15,01% | 743 / 4.951 | 0/6 |
| Hangover dài | 0,018 | 480 ms | 120 ms | 565 | 86,29% | 13,71% | 679 / 4.951 | 0/6 |
| Ngưỡng thấp | 0,012 | 480 ms | 120 ms | 566 | 85,76% | 14,24% | 705 / 4.951 | 0/6 |
| Ngưỡng cao | 0,024 | 480 ms | 120 ms | 573 | **86,57%** | **13,43%** | **665 / 4.951** | **1/6** |
| Padding dài | 0,018 | 240 ms | 240 ms | 808 | 83,22% | 16,78% | 831 / 4.951 | 0/6 |

## Accuracy theo tập

| Tập | Baseline | Ngưỡng cao (tốt nhất gộp) |
|---|---:|---:|
| EP01 | 84,88% | 87,14% |
| EP02 | 81,16% | 81,57% |
| EP03 | 88,73% | **90,07%** |
| EP04 | 84,69% | 86,15% |
| EP05 | 86,21% | 88,02% |
| EP06 | 83,30% | 86,01% |

## Nhận xét

- Cấu hình ngưỡng cao giảm 78 lỗi ký tự so với baseline và tăng 1,58 điểm phần trăm accuracy gộp; đây chỉ là kết quả tốt nhất trong các cấu hình đã thử, không phải tối ưu toàn cục.
- Padding 240 ms làm kết quả giảm 1,78 điểm phần trăm so với baseline.
- VAD điều khiển cách cắt đoạn, không sửa được nhận dạng sai trong từng đoạn. Năm cấu hình đều chưa đạt 90% trên toàn bộ 6 tập.
- Mục tiêu tiếp theo nên là đánh giá lỗi ASR theo đoạn hoặc thử một hướng nhận dạng khác trên chính bộ tham chiếu này; chưa nên đổi mặc định production chỉ từ một sweep nhỏ.
