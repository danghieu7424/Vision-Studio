# Kế hoạch đối chiếu subtitle OCR–Sherpa hai lượt


> **Trạng thái:** Lượt OCR-window đã được triển khai opt-in; đã chạy chẩn đoán thăm dò trên cache EP127, còn benchmark có transcript tham chiếu và quyết định bật mặc định.
> **Phạm vi:** Dùng ASR trên vocal để bổ sung chứng cứ cho subtitle OCR, nhất là khi chữ bị watermark che. Không thay lõi OCR.

## Tôi hiểu ý tưởng như sau

OCR vẫn là nguồn chữ và timestamp hình ảnh. Sau khi có cue OCR và vocal đã tách/khử nhiễu:

1. **Lượt theo OCR:** dùng thời gian từng cue thoại OCR để lấy đoạn vocal tương ứng, chạy Sherpa trên cửa sổ đó rồi so văn bản ASR với cue OCR. Mục đích là kiểm tra cục bộ đúng lúc subtitle xuất hiện và có thể gợi ý phần chữ bị che.
2. **Lượt theo VAD:** chạy/đối chiếu Sherpa trên các đoạn lời nói do VAD tìm trong toàn vocal, rồi so kết quả này với OCR và kết quả lượt 1. Mục đích là phát hiện lời nói mà cửa sổ OCR bỏ lỡ, hoặc kiểm tra lại sự khớp khi chunk OCR bị cắt không tốt.
3. **Hợp nhất chứng cứ:** giữ OCR gốc, ghi rõ từng nguồn và mức độ khớp; chỉ tạo đề xuất hiệu chỉnh/duyệt khi có căn cứ. ASR không được âm thầm thay timestamp hay xóa cue OCR.

Ý tưởng hợp lý vì khai thác hai mốc thời gian khác nhau: cue OCR và vùng lời nói VAD. Tuy nhiên, cả hai lượt đều dùng **cùng Sherpa**, nên không phải hai mô hình độc lập và không được tính là hai phiếu ASR độc lập. Khác biệt chủ yếu là cách cắt âm thanh và ngữ cảnh. Bằng chứng OCR (hình ảnh) và ASR (âm thanh) mới là hai modality khác nhau.

## Trạng thái hiện tại trong repository

- Sherpa SenseVoice đã chạy trên vocal sạch mono 16 kHz, chia theo energy VAD; kết quả được lưu riêng và chỉ làm chứng cứ.
- Đã có báo cáo cross-check theo overlap thời gian và text overlap giữa cue OCR với Sherpa/Whisper.
- ASR có thể được gắn làm evidence cho OCR; một số đường xử lý hiện có thể bổ sung cue ASR không khớp OCR. Bộ lọc caption cũng dùng ASR như chứng cứ bảo vệ dòng có vẻ là lời nói.
- Đã thêm lượt Sherpa theo cửa sổ của cue thoại OCR (`[asr].ocr_window_sherpa_enabled`, mặc định tắt); cửa sổ chồng lấn được gộp và timestamp trả về được quy đổi về timeline vocal.
- Evidence lượt OCR-window được ghi riêng trong `ASR/sherpa_ocr_windows.json` và `ASR/asr_ocr_crosscheck.json`. Nó không được dùng để ghi đè cue OCR hay lọc caption/watermark.
- Đã thêm CLI `asr-ocr-diagnostic` để dùng cache OCR/Sherpa/vocal hiện tại, chạy riêng lượt OCR-window trên time range được chọn và xuất báo cáo JSON cùng VTT phục hồi để duyệt; không chạy lại pipeline video và không tự hợp nhất cue.
- Chưa có benchmark với transcript tham chiếu được người duyệt, chưa chốt quy tắc tự động sửa chữ và chưa có cơ sở bật lượt mới mặc định.

Vì vậy đây là **mở rộng có mục tiêu trên pipeline hiện có**, không phải xây lại OCR/ASR từ đầu. Xem thêm [tổng quan pipeline](../pipeline-overview.md) và [đánh giá Sherpa/caption filter](../reviews/2026-11-29-sherpa-caption-filter-evaluate.md).

### Kết quả chẩn đoán thăm dò EP127

- Dùng cache OCR, full-track Sherpa-VAD và vocal mono 16 kHz có sẵn cho `95,000–135,000 ms`; không chạy lại toàn pipeline.
- Có 28 cue thoại OCR và 23 span Sherpa-VAD trong vùng. OCR-window Sherpa gộp thành một cửa sổ `94,700–135,300 ms` (300 ms padding), nhận dạng được 23 span.
- Chuỗi OCR lặp `原创大虎动画` xuất hiện trong 19 cue: 10 cue chỉ có chuỗi lặp (ứng viên watermark), 9 cue có cả chuỗi lặp và chữ khác; 9 cue còn lại không có chuỗi lặp. Đây là heuristic để rà soát, không phải xác nhận watermark tuyệt đối.
- Đối chiếu VAD: 18 span được hỗ trợ về chữ, 4 span có bất đồng cần xem lại và 1 span chồng lên OCR chỉ có chuỗi lặp. VTT chỉ đề xuất cue `算了算了。` tại `01:42.400–01:43.460`, đánh dấu timestamp VAD là gần đúng.
- Báo cáo JSON lưu overlap, độ tương tự ký tự, phân loại từng cue và kết quả OCR-window; VTT là sidecar duyệt thủ công. Cả hai nằm trong cache cục bộ `input/.tmp_第127集｜《溟渡收尸人》_BV1jp1ezsEWv/ASR/` và không được ghép vào phụ đề đầu ra.
- Đây là lượt thăm dò, chưa có người xác nhận transcript chuẩn; các mismatch và candidate vẫn cần nghe/xem lại trước khi dùng làm benchmark hoặc sửa phụ đề.

## Sơ đồ định hướng

```mermaid
flowchart TD
    VIDEO["Video đầu vào"] --> OCR["OCR hiện tại<br/>giữ cue gốc + timestamp + track"]
    VIDEO --> VOCAL["Tách vocal → khử nhiễu<br/>mono 16 kHz"]

    OCR --> DIALOGUE["Chọn cue thoại OCR<br/>line:90%"]
    DIALOGUE --> WINDOW["Tạo cửa sổ vocal theo timestamp OCR<br/>đệm ngữ cảnh; gộp cửa sổ chồng lấn"]
    VOCAL --> WINDOW
    WINDOW --> LOCAL["Lượt 1 — Sherpa theo cue OCR"]
    LOCAL --> E1["Evidence lượt 1<br/>text + khoảng thời gian + cue ID"]

    VOCAL --> VAD["Energy VAD toàn vocal"]
    VAD --> SPEECH["Các đoạn lời nói có timestamp"]
    SPEECH --> GLOBAL["Lượt 2 — Sherpa theo đoạn VAD"]
    VOCAL --> GLOBAL
    GLOBAL --> E2["Evidence lượt 2<br/>text + khoảng thời gian"]

    OCR --> ALIGN["Đối chiếu thời gian + văn bản<br/>OCR ↔ lượt 1 ↔ lượt 2"]
    E1 --> ALIGN
    E2 --> ALIGN
    ALIGN --> RESULT["Kết quả có phân loại và lý do<br/>khớp / bất đồng / không có tiếng nói / chưa chắc"]
    RESULT --> REVIEW["Báo cáo hoặc đề xuất cần duyệt"]
    OCR -. "bất biến; không ghi đè ngầm" .-> FINAL["Cue đầu ra có nguồn gốc rõ ràng"]
    REVIEW -. "chỉ áp dụng theo chính sách được duyệt" .-> FINAL

    OCR --> CAPTION["line:20% caption"]
    CAPTION --> SAFE["Không dùng ASR để xác nhận/xóa watermark<br/>hoặc caption không có lời nói"]
```

## Quy tắc thiết kế cần giữ

1. **Giữ nguyên kết quả OCR gốc.** Lưu cue ID, text, timestamp, track và kết quả OCR thô để có thể so sánh/khôi phục. Đề xuất phục hồi chữ bị che là một trường riêng, không sửa tại chỗ.
2. **Chỉ lấy subtitle thoại cho lượt OCR-window ban đầu.** `line:90%` là phạm vi chính. `line:20%` caption, chữ trong cảnh và watermark không được xem là lời thoại chỉ vì trùng thời gian với ASR.
3. **Cắt chunk có ngữ cảnh.** Đánh giá padding hai đầu để tránh cắt âm tiết, gộp các cửa sổ gần/chồng lấn nhằm tránh chạy lặp, nhưng phải giữ ánh xạ từ cửa sổ về cue OCR gốc. Giá trị padding và ngưỡng gộp cần đo trên dữ liệu, không chốt tùy ý trong code.
4. **Giữ timestamp tuyệt đối.** Khi nhận dạng chunk con, cộng offset cửa sổ vào thời gian VAD/ASR; không coi thời gian tương đối trong chunk là thời gian video. Sherpa hiện cho span theo đoạn VAD, không đảm bảo timestamp từng token, vì vậy độ chính xác căn chỉnh bị giới hạn ở mức span.
5. **Đối chiếu có thể giải thích.** Ghi overlap thời gian, text similarity/character error phù hợp với tiếng Trung, trạng thái từng lượt và quy tắc quyết định. Chuẩn hóa dấu câu/ký tự chỉ dùng khi so sánh, không thay text hiển thị.
6. **Bất đồng không đồng nghĩa OCR sai.** Lượt ASR có thể nhận sai từ đồng âm, tiếng nền hoặc giọng ngắn; lượt không có kết quả không chứng minh là không có lời nói. Giữ trạng thái `uncertain` và yêu cầu nghe/xem lại thay vì đoán.
7. **Không nhân đôi độ tin cậy.** Hai lần chạy cùng model có thể mắc cùng lỗi. Kết quả trùng nhau là nhất quán giữa hai cửa sổ, không phải hai xác nhận độc lập.
8. **Không làm yếu bộ lọc caption.** ASR trùng thời gian chỉ là chứng cứ phụ cho dòng lời thoại; không xác nhận/xóa cả cue caption hoặc watermark. Bảo toàn chính sách hiện tại: watermark chỉ được lọc theo phân loại overlay có bằng chứng hình ảnh và ngưỡng tin cậy.
9. **Có thể tái lập và tắt được.** Ghi phiên bản schema/chính sách, cấu hình cắt chunk, trạng thái model và cache key; cung cấp cờ opt-in cho lượt OCR-window trong giai đoạn thử nghiệm. Lỗi đọc/giải mã phải được báo rõ, không giả thành “không có tiếng nói”.

## Các giai đoạn đề xuất

| Giai đoạn | Công việc | Điều kiện hoàn tất |
|---|---|---|
| 0. Bộ mẫu và baseline | Dùng đoạn mục tiêu `input/第126集｜《溟渡收尸人》_BV1te1XzfEgF.mp4` từ `02:25` đến `03:03` (145–183 giây), cùng các đoạn đối chứng: subtitle rõ, cue ngắn, lời nói không có OCR, không lời nói và caption/watermark. Ghi nhãn transcript tham chiếu và cue bị che; lưu kết quả OCR-only hiện tại. | Có mẫu đối chứng và nhãn được người duyệt; có baseline để so sánh, không lấy một đoạn làm kết luận tổng quát. |
| 1. Lượt OCR-window ở chế độ thử | **Đã triển khai opt-in:** tạo cửa sổ cho cue thoại OCR, padding/gộp chunk, chạy Sherpa, quy đổi timestamp về timeline gốc và lưu kết quả riêng. Chưa cho phép tự sửa cue. | Unit test kiểm tra lọc đúng `line:90%`, gộp/cắt cửa sổ và giữ cue OCR; cần đánh giá thêm tiếng nói sát biên trên mẫu tham chiếu. |
| 2. Chuẩn hóa lượt VAD và căn chỉnh | Tái sử dụng lượt Sherpa-VAD toàn vocal hiện có; chuẩn hóa format evidence để ghép được lượt 1, lượt 2 và cue OCR bằng overlap thời gian + so khớp chữ. | Báo cáo thể hiện rõ mỗi cue khớp với span nào, độ overlap, text score và giới hạn timestamp; cue ASR ngoài OCR vẫn phân biệt nguồn. |
| 3. Chính sách hợp nhất và duyệt | Gắn nhãn `agreement`, `partial_match`, `speech_but_text_mismatch`, `no_vad_overlap`, `asr_disagreement` hoặc `uncertain`. Tạo đề xuất phục hồi text chỉ khi có đủ bằng chứng; giữ bản OCR gốc và lý do. | Ca OCR bị watermark che được phát hiện/gợi ý mà không xóa nhầm cue rõ, caption, interjection ngắn hay cue không có ASR. |
| 4. Đánh giá và quyết định bật | So sánh OCR-only, OCR + lượt 1, và OCR + lượt 1 + lượt 2 trên cùng bộ mẫu. Đo character error rate/word error phù hợp, tỷ lệ phục hồi đúng/sai, bỏ sót lời nói, sai căn thời gian, thời gian chạy và số lần gọi Sherpa. | Có kết quả trước/sau và phân tích lỗi; chỉ bật mặc định nếu đạt ngưỡng chấp nhận được chốt sau baseline. Nếu chưa đạt, giữ opt-in hoặc chỉ xuất báo cáo. |

### Phép đo

- **Phục hồi văn bản:** CER trên vùng OCR bị che so với transcript tham chiếu; báo riêng tỉ lệ sửa đúng và sửa sai.
- **Bảo toàn cue:** số cue OCR bị xóa/đổi ngoài ý muốn; cue rỗng, ID, thứ tự và timestamp trước/sau.
- **Phát hiện tiếng nói:** recall trên đoạn lời nói có OCR lỗi/thiếu; tỷ lệ ASR false positive ở đoạn không lời nói.
- **Căn chỉnh:** thời gian giao nhau/độ lệch span; không chấm độ chính xác token timestamp nếu Sherpa không cung cấp token timestamp.
- **Chi phí:** thời gian chạy tăng thêm và số cửa sổ phải nhận dạng; so sánh với lượt VAD hiện tại.

## Trình tự cho phiên triển khai đầu tiên

1. Kiểm tra artifact `.tmp_<video>/OCR/` và `.tmp_<video>/ASR/` sẵn có của đúng video, không chạy lại toàn pipeline nếu chỉ cần đánh giá vùng mục tiêu.
2. Tạo/duyệt transcript tham chiếu cho vùng `02:25–03:03` và vài đoạn đối chứng; phân biệt lỗi OCR do watermark với caption/overlay không phải lời thoại.
3. Đọc cấu trúc `RawSubtitleCue`, hàm VAD/Sherpa và nơi tạo `asr_ocr_crosscheck.json`; quyết định schema evidence có tương thích cache hiện tại không.
4. Viết test cho việc cắt cửa sổ và quy đổi timestamp trước khi tích hợp vào pipeline; giữ feature opt-in.
5. Chạy đánh giá trên artifact đã có, sau đó mới quyết định sửa text tự động hay chỉ tạo đề xuất cho người duyệt.

**Không thuộc giai đoạn này:** huấn luyện model mới, thay PaddleOCR, thay engine Sherpa, chạy training trên Kaggle, hoặc tự động xóa/ghi đè cue. Mọi benchmark mới cần được chạy và ghi nhận riêng; kế hoạch này không khẳng định kết quả trên video đã được đo.
