# TimeXer có học được thông tin về nhóm tuổi từ ảnh phổ giọng nói?

## Kịch bản báo cáo trong 5 phút

**0:00–0:35 · Đặt câu hỏi.** Với một đoạn nói ngắn, mô hình có thể nhận ra nhóm tuổi của một người chưa xuất hiện trong tập huấn luyện đến mức nào? Đầu ra có năm lớp từ dưới 18 đến 65+. Dữ liệu gốc chỉ gắn nhãn theo khoảng tuổi nên bài toán không cho phép suy ra tuổi chính xác.

**0:35–1:25 · Trình bày thay đổi kiến trúc.** Mỗi đoạn âm thanh được đưa về đơn kênh, 16 kHz, cắt hoặc đệm thành 5 giây. Phổ log-Mel 128 × 251 biểu diễn năng lượng theo tần số và thời gian. DINOv3 ViT-S/16 đóng băng xử lý ảnh phổ. Mỗi cột thời gian ghép 14 dải tần trước khi chiếu xuống 128 chiều. TimeXer kết hợp 14 token này, một token từ 51 thống kê âm học và một token toàn cục. Cross-attention đưa thông tin từ 13 biến ngoại sinh vào token toàn cục. Đầu phân loại dùng cross-entropy có trọng số và làm trơn nhãn.

**1:25–2:15 · Demo trực tiếp.** Vào **Tổng đài AI**, bật **Ước lượng nhóm tuổi**, bấm **Bắt đầu cuộc gọi** và cấp quyền micro. Đợi **Đang nghe** rồi nói “Mạng Wi-Fi nhà tôi không vào được, tôi phải làm thế nào?”. Dừng một nhịp để tổng đài tự trả lời. Nói “Có, đèn đang sáng” khi được hỏi về đèn nguồn. Chỉ ra ý định và nhóm tuổi ước lượng từ các lượt nói. Mở **Xem điểm chi tiết** để giải thích vì sao kết quả có thể chưa đủ chắc chắn để cá nhân hóa. Bấm **Kết thúc** để tắt micro và xem nhóm tuổi cuối cuộc gọi. Nếu còn thời gian, thử **Ngắn gọn** và **Từng bước** trước khi kết thúc.

**Nếu giảng viên hỏi cách chứng minh hiệu quả**, phân biệt kết quả phân loại với trải nghiệm người dùng. Các số liệu dưới đây chỉ đo dự đoán nhóm tuổi. Để kiểm tra giá trị cá nhân hóa, cần so sánh hai phiên bản có và không có gợi ý tuổi, giữ nguyên tình huống và quyền chọn cách tư vấn, rồi đo tỷ lệ hoàn thành, thời gian xử lý và điểm hài lòng. Chưa có dữ liệu để khẳng định lợi ích này.

**2:15–3:20 · So sánh có đối chứng.** Mở **Thực nghiệm**, chọn **Tất cả**. Các cấu hình dùng cùng 1.255 bản ghi kiểm thử từ 454 người nói. So sánh lần lượt các hàng trong bảng sau. Mỗi cặp chỉ thay một thành phần.

| Câu hỏi | Mốc so sánh | Cấu hình thay thế | Macro-F1 | Chênh lệch |
|---|---|---|---|---|
| DINOv3 đóng góp gì khi đã có ngữ điệu? | Linear + ngữ điệu | DINOv3 + ngữ điệu | 0,321 → 0,335 | +0,014 |
| Token ngữ điệu đóng góp gì khi đã có DINOv3? | DINOv3 | DINOv3 + ngữ điệu | 0,307 → 0,335 | +0,028 |
| Nếu chưa dùng ngữ điệu thì sao? | Linear | DINOv3 | 0,251 → 0,307 | +0,056 |

DINOv3 trong bảng dùng cách ghép dải tần theo từng cột thời gian. Hai phép so sánh đầu có khoảng tin cậy bootstrap 95% tương ứng [−0,027, +0,057] và [−0,024, +0,074]. Chưa đủ bằng chứng kết luận từng thay đổi riêng lẻ có lợi ổn định. So cả hệ thống với Linear không ngữ điệu cho chênh lệch +0,084, khoảng [0,027, 0,133]. Cặp này thay đổi **hai** thành phần.

**3:20–4:20 · Cho thấy giới hạn.** Bật **Hiện %**. Mô hình chỉ nhận đúng 5/56 bản ghi của nhóm 65+, trong đó 35/56 bị xếp vào nhóm 50–64. Chuyển sang **Tiếng Việt**. Có 361 bản ghi nhưng chỉ 17 người. Nhóm 50–64 có 40 bản ghi của một người, còn nhóm 65+ chưa có mẫu. Vì vậy không thể dùng kết quả trên số bản ghi để suy rộng cho mọi người nói tiếng Việt.

**4:20–5:00 · Đặt câu hỏi về độ tin cậy.** Chọn lại **Tất cả** và hàng đầu tiên. Tăng ngưỡng từ 0% lên 60%, rồi 90%.

| Điểm tối thiểu | Lượt được trả lời | Tỷ lệ được trả lời | Đúng trong số đã trả lời |
|---|---:|---:|---:|
| 0% | 1.255 | 100% | 489/1.255 = 39,0% |
| 60% | 448 | 35,7% | 223/448 = 49,8% |
| 90% | 20 | 1,6% | 6/20 = 30,0% |

Ở ngưỡng 90%, số mẫu còn quá ít để kết luận một xu hướng ổn định. Kết thúc bằng kế hoạch bổ sung người nói tiếng Việt lớn tuổi, hiệu chỉnh điểm trên tập xác thực và kiểm tra lại trên người nói mới. Không dùng ngưỡng đã xem trên tập test để công bố kết quả tối ưu.

## Các câu hỏi dễ gặp khi bảo vệ

**Vì sao lấy Macro-F1 làm chỉ số chính?** Mỗi lớp đóng góp 1/5 vào trung bình, kể cả nhóm ít mẫu. Theo [bảng tổng hợp](model_comparison.md), HistGradientBoosting có accuracy 40,6%, cao hơn 39,0% của mô hình đề xuất, nhưng Macro-F1 là 0,328 so với 0,335. Chênh lệch nhỏ. Không có tệp dự đoán từng bản ghi của HistGradientBoosting trong kho để tính khoảng ghép cặp cho cặp này.

**75,5% có phải tỷ lệ đoán đúng?** Có 39,0% đúng nhóm. Con số 75,5% tính cả dự đoán lệch sang một nhóm liền kề. Nhãn Common Voice theo thập niên còn gây sai số ở ranh giới vì teens được quy về dưới 18 và sixties được quy về 50–64.

**Các ô dưới phổ có phải trọng số attention?** Đây là phép đo độ nhạy. Giữ nguyên các đầu vào khác và thay từng giây của phổ bằng trung bình theo thời gian của từng dải Mel. Với nhóm thắng ban đầu, lấy 100 × (điểm ban đầu − điểm sau khi che). Số dương cho biết điểm giảm khi che. Số âm cho biết điểm tăng. Một lượt khác thay 51 thống kê bằng trung bình tập huấn luyện. Các kênh có thể chứa tín hiệu trùng nhau. Phép thử này không chứng minh nguyên nhân sinh học hay thay thế thí nghiệm huấn luyện lại khi bỏ một thành phần.

**Vì sao bootstrap theo người nói?** Các bản ghi cùng một người có liên hệ với nhau. Mỗi lượt lấy mẫu lại 454 người có hoàn lại, giữ nguyên toàn bộ bản ghi của từng người được chọn và tính hai mô hình trên cùng mẫu. Báo cáo dùng 2.000 lượt, seed 42, lấy phân vị 2,5% và 97,5%. Khoảng này phản ánh biến động do lấy mẫu người nói trong tập kiểm thử, chưa bao gồm biến động từ nhiều lần huấn luyện hoặc điều chỉnh cho nhiều phép so sánh.

**Ứng dụng có phân biệt tiếng nói với mọi âm thanh khác không?** Bộ lọc hiện chặn tệp quá ngắn, gần im lặng và báo nguy cơ vỡ tiếng. Âm nhạc, tiếng nền hoặc tín hiệu giả vẫn có thể qua bộ lọc. Dự đoán chỉ dùng để thí nghiệm, không dùng để xác minh tuổi.

## Chuẩn bị trước khi trình chiếu

- Khởi động theo [README](../README.md), chạy thử một lần trước giờ báo cáo để thư viện âm thanh khởi tạo. Dùng localhost hoặc HTTPS cho micro. Chuẩn bị một tệp giọng nói được phép sử dụng nếu micro bị chặn.
- Có thể mở riêng bảng thực nghiệm khi mất mạng. Từ thư mục dự án, chạy `python scripts/10_evaluate_demo.py --html Thuc-nghiem-TimeXer.html` trong môi trường có NumPy. Tệp HTML hoạt động độc lập, không chứa giọng nói hay mã người nói.
- Chỉ dùng trang **Đóng góp dữ liệu** khi người thu đồng ý. Dùng một mã ổn định cho từng người qua các lần thu. Mã tạo sẵn thay đổi khi tải lại trang, nên cần nhập lại mã cũ nếu tiếp tục thu cho cùng một người. Khi đổi người, bấm **Đổi người nói và xóa biểu mẫu**.
