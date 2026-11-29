# Lộ trình hoàn thiện pipeline OCR, dịch và đồng bộ media

> **Trạng thái:** Bản đề xuất để cân nhắc, chưa phải cam kết triển khai.
> **Ước lượng:** Ngày công kỹ thuật; chưa tính thời gian chờ tải model/API hoặc thời gian người dùng duyệt dữ liệu.

## Mục tiêu và nguyên tắc

- Tăng độ chính xác bằng chứng OCR/ASR/hình ảnh và chất lượng dịch, đồng thời đo được hồi quy.
- Giữ nguyên cue subtitle, ID, thứ tự và thời gian; không gộp cue để dịch rồi tách lại.
- Dùng OCR làm nguồn chữ chính; ASR từ vocal sạch chỉ bổ sung/đối chiếu lời nói, không dùng để xác nhận caption không có âm thanh.
- Nhận diện caption, chữ trong cảnh và watermark dựa trên bằng chứng lặp theo thời gian; không dựa vào danh sách chuỗi hoặc một vị trí cố định.
- Không coi các đề xuất nhận diện khuôn mặt/khẩu hình hay các con số độ chính xác trong tài liệu ý tưởng là năng lực đã có.

## Các giai đoạn

| Giai đoạn | Công việc và đầu ra | Tiêu chí hoàn tất | Ước lượng |
|---|---|---|---:|
| 0. Bộ dữ liệu chuẩn và đường cơ sở | Chọn video đại diện cho lời thoại, cue ngắn, caption, chữ trong cảnh, watermark di chuyển và cảnh đông người. Lưu kết quả đã duyệt, định nghĩa cách tính lỗi và ghi thời gian/API hiện tại. | Có bộ mẫu và hướng dẫn chấm nhất quán; kết quả gốc được lưu để so sánh; không dùng số liệu ước đoán làm baseline. | 1–2 ngày |
| 1. Bảo toàn cue và kiểm tra hồi quy | Tạo kiểm tra tự động cho số lượng cue, ID, thứ tự, thời gian, cue rỗng và trường hợp OCR/ASR trùng hoặc chỉ ASR có. Ghi rõ nguồn bằng chứng của cue. | Các thay đổi không âm thầm xóa, gộp, đổi ID hay dịch chuyển cue; sai khác được báo cụ thể. | 1–2 ngày |
| 2. Bằng chứng hình ảnh theo thời điểm | Đánh giá ảnh hiện được gửi cho từng scene; bổ sung ảnh/crop quanh thời điểm cue khó khi cần, có giới hạn chi phí và lưu dấu cue nào dùng ảnh nào. | Một tập cue khó có đủ bằng chứng để người kiểm tra đối chiếu; cue và timestamp gốc không đổi; có đo chi phí và thời gian phát sinh. | 2–4 ngày |
| 3. Phân loại caption và watermark | Dùng nội dung OCR, tần suất, thời lượng, biến thiên vị trí và bằng chứng hình ảnh để phân loại lời thoại, caption mô tả, chữ trong cảnh, watermark/ID kênh hoặc chưa chắc chắn. Trường hợp không chắc cần được giữ lại/đánh dấu, không tự xóa. | Báo cáo precision/recall riêng trên mẫu đã gán nhãn; kiểm tra cả watermark di chuyển và chữ nằm đè lên vùng phụ đề; không có luật phụ thuộc riêng vào một video. | 2–4 ngày |
| 4. Ngữ cảnh nhân vật và QA dịch | Thử nghiệm sổ tay tập phim có nguồn gốc rõ ràng: tên, cách xưng hô, quan hệ đã xác nhận và điều chưa chắc. Chỉ dùng quan hệ đủ bằng chứng cho QA; giữ nguyên từng cue và ID. | Cảnh báo QA nêu được cue/quy tắc gây lỗi; suy đoán không bị ghi thành sự thật; so sánh chất lượng dịch trên bộ mẫu với đường cơ sở. | 2–4 ngày |
| 5. Kiểm chứng audio/video/subtitle sau kéo giãn | Tạo ca kiểm tra cho freeze timeline, cue vượt tốc độ TTS, audio gốc, audio lồng tiếng và subtitle sau khi kéo giãn; kiểm tra track và timestamp trong file xuất thực tế. | File đầu ra mở được; track mong muốn còn đủ; các mốc hình, tiếng và subtitle khớp theo ca kiểm thử đã định nghĩa. | 1–2 ngày |
| 6. Tích hợp và quyết định phát hành | Chạy bộ kiểm thử hồi quy, ghi kết quả so sánh, thời gian và chi phí; xem lại các trường hợp xấu trước khi bật mặc định. | Có báo cáo trước/sau; không có hồi quy nghiêm trọng về cue hoặc đồng bộ; tính năng mới có thể tắt/giảm mức xử lý nếu chưa đạt. | 1–2 ngày |

## Tổng thời gian dự kiến

- **Khoảng 10–20 ngày công kỹ thuật**, tùy mức độ cần sửa trong các giai đoạn 2–5.
- Với một người làm lần lượt, có thể tương đương khoảng **2–4 tuần làm việc**; đây chỉ là quy đổi kế hoạch, không bao gồm thời gian duyệt mẫu, tải model hay chờ dịch vụ ngoài.
- Giai đoạn 0 là điều kiện để chốt phạm vi và cập nhật ước lượng. Nếu bộ dữ liệu hoặc tiêu chí chấm chưa sẵn sàng, chưa nên cam kết mốc hoàn tất cho các giai đoạn sau.

## Thứ tự ưu tiên nếu cần rút gọn

1. Giai đoạn 0–1: có đường cơ sở và bảo vệ cue trước.
2. Giai đoạn 2–3: cải thiện bằng chứng hình ảnh và lọc caption/watermark.
3. Giai đoạn 5: xác nhận đầu ra media đồng bộ trên file thực tế.
4. Giai đoạn 4: mở rộng ngữ cảnh nhân vật sau khi có bộ mẫu đủ để đánh giá.

## Ngoài phạm vi bản đề xuất này

- Không triển khai nhận diện khuôn mặt, theo dõi người nói hay lip-sync chỉ vì chúng xuất hiện trong tài liệu ý tưởng; cần đánh giá dữ liệu và lợi ích riêng trước.
- Không gửi toàn bộ video/âm thanh lên API nếu pipeline hiện tại không hỗ trợ và chưa đánh giá chi phí, quyền riêng tư, giới hạn dịch vụ.
- Không thay đổi mặc định hoặc loại cue tự động chỉ dựa trên một video thử nghiệm.
- Không đặt mục tiêu phần trăm chính xác trước khi có baseline và cách chấm đã thống nhất.

## Quyết định cần có trước khi triển khai

- Chọn các video/mẫu được phép dùng làm bộ kiểm thử và xác nhận kết quả tham chiếu.
- Chốt tiêu chí chấp nhận cho lỗi bỏ sót cue, cue bị loại nhầm, chất lượng dịch, thời gian chạy và chi phí API.
- Sau giai đoạn 0, cập nhật ước lượng và chọn các giai đoạn thực sự cần làm; lộ trình này chưa thay đổi hành vi hiện tại của ứng dụng.
