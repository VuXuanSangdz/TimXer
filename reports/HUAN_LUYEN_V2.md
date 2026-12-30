# Huấn luyện lại bộ phân loại nhóm tuổi từ giọng nói

**Kết quả chính** · V2 đoán đúng 669/1.255 bản ghi. Mô hình V1 chạy lại bằng ONNX đúng 488/1.255. Chênh lệch 181 bản ghi tương đương **14,42 điểm phần trăm**. Đánh giá trên từng bản ghi, chưa đo hiệu quả tổng hợp nhiều lượt trong cuộc gọi thực tế.

## 1. Đối chiếu hai phiên bản

Hai phiên bản dùng cùng dữ liệu, cùng thứ tự lớp và cùng cách chấm điểm. Mỗi bản ghi có cùng trọng số. Tập kiểm thử gồm 454 người khác với người trong tập huấn luyện và tập xác thực.

| Chỉ số trên 1.255 bản ghi | V1 chạy lại | V2 |
|---|---:|---:|
| Đúng nhóm | 38,88% | **53,31%** |
| Macro-F1 | 0,334 | **0,486** |
| Trung bình recall của 5 nhóm | 33,54% | **48,87%** |
| Sai số trung bình theo số nhóm tuổi | 0,946 | **0,582** |
| Đúng hoặc lệch tối đa một nhóm | 75,46% | **90,76%** |

Khoảng tin cậy 95% của mức tăng tỷ lệ đúng là **+8,26 đến +20,73 điểm phần trăm**. Phép bootstrap lấy lại người nói 5.000 lần với seed 42, giữ các bản ghi của mỗi người cùng nhau và ghép cặp kết quả V1 với V2. Khoảng này chỉ phản ánh độ biến thiên giữa người nói trong mẫu kiểm thử. Khoảng Macro-F1 trên trang thực nghiệm dùng 2.000 lượt theo quy trình gốc.

**Vì sao có hai mốc cho V1?** Tệp dự đoán gốc dùng đặc trưng DINOv3 lưu sẵn, đúng 489/1.255 (38,96%). Khi chạy trực tiếp đồ thị ONNX, một mẫu đổi nhóm, còn 488/1.255 (38,88%). Bảng trên dùng hai đầu ra ONNX trên cùng một lần xử lý. V2 cho cùng nhóm với cách tính bằng đặc trưng lưu sẵn ở cả 1.255 mẫu.

## 2. Hiệu quả theo ngôn ngữ và nhóm tuổi

| Tập con | Số người | Số bản ghi | V1 | V2 | Chênh lệch |
|---|---:|---:|---:|---:|---:|
| Tiếng Việt | 17 | 361 | 48,75% | 54,85% | +6,09 điểm % |
| Tiếng Anh | 437 | 894 | 34,90% | 52,68% | +17,79 điểm % |

**Giới hạn với tiếng Việt.** Khoảng 95% cho mức thay đổi tỷ lệ đúng tiếng Việt từ −9,12 đến +21,52 điểm phần trăm, bao gồm 0. Macro-F1 trên năm lớp giảm từ 0,285 xuống 0,268. Mức tăng số bản ghi đúng chủ yếu đến từ nhóm 18–29. Chưa có cơ sở để kết luận V2 tốt hơn ổn định trên mọi nhóm người Việt.

| Nhóm tuổi | Đúng V1 toàn tập | Đúng V2 toàn tập | Đúng V1 tiếng Việt | Đúng V2 tiếng Việt |
|---|---:|---:|---:|---:|
| Dưới 18 | 65/225 | 133/225 | 19/45 | 13/45 |
| 18–29 | 145/377 | 228/377 | 125/184 | 168/184 |
| 30–49 | 129/294 | 126/294 | 31/92 | 17/92 |
| 50–64 | 144/303 | 167/303 | 1/40 | 0/40 |
| 65+ | 5/56 | 15/56 | Không có mẫu | Không có mẫu |

Cả 40 bản ghi tiếng Việt nhóm 50–64 đến từ **một người**, trong khi tập huấn luyện không có người Việt nào của nhóm này. Nhóm 65+ tiếng Việt chỉ có một người trong tập huấn luyện. Nhãn gốc Common Voice theo thập niên nên hai ranh giới 18 và 65 là xấp xỉ. Ưu tiên thu thêm người nói tiếng Việt độc lập, đặc biệt 30 tuổi trở lên, có đồng ý sử dụng dữ liệu. Dành riêng một tập mới chưa dùng để chọn mô hình. Kết quả chỉ phù hợp để minh họa, không dùng xác minh tuổi.

## 3. Cách huấn luyện

- Dùng 8.469 bản ghi Common Voice 17 có sẵn. Tập train gồm 6.184 bản ghi của 2.120 người, tập xác thực gồm 1.030 bản ghi của 454 người, tập test gồm 1.255 bản ghi của 454 người. Kiểm tra mã người nói và mã bản ghi giữa các tập trước khi huấn luyện.
- Giữ cố định DINOv3 ViT-S/16 và bộ mã hóa TimeXer đã huấn luyện ở V1. Nối 256 đặc trưng TimeXer, 51 thống kê ngữ điệu và 192 đặc trưng âm sắc do [CAM++](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) trích xuất. Mô hình nhận 499 giá trị, qua tầng ẩn 192 nút ReLU rồi phân loại 5 nhóm. Ba đầu phân loại có tổng cộng 290.895 tham số được học lại.
- Chuẩn hóa theo tập train. Dùng AdamW, batch 192, tốc độ học 0,002, dropout, làm trơn nhãn và kết hợp cross-entropy với sai số tích lũy theo thứ tự tuổi. Giảm trọng số người có nhiều bản ghi và điều chỉnh mất cân bằng lớp. Không đưa mã người nói, ngôn ngữ, giới tính hoặc nhãn tuổi vào đầu vào dự đoán.
- Chạy 5 cấu hình × 3 seed (42, 73, 101). Dừng sớm theo log loss trên tập xác thực. Chọn cấu hình theo 65% accuracy + 35% Macro-F1, sau đó cố định cấu hình và hiệu chỉnh nhiệt độ trên tập xác thực. Cấu hình được chọn là `fusion_balanced`, các epoch tốt nhất lần lượt là 3, 4 và 5. Lấy trung bình ba bộ logits rồi chia cho nhiệt độ 1,099 trước softmax.
- Mỗi lần kiểm thử chạy cùng bộ phân loại đã chốt. Mức tăng đo được là kết quả chung của đặc trưng bổ sung, cách huấn luyện và tổ hợp ba đầu phân loại. Chưa tách riêng đóng góp của từng yếu tố.

| Cấu hình | Accuracy xác thực | Macro-F1 xác thực |
|---|---:|---:|
| timexer | 34,76% | 0,325 |
| fusion | 52,04% | 0,517 |
| fusion_equal | 50,19% | 0,495 |
| fusion_balanced | **53,40%** | **0,534** |
| fusion_regularized | 52,14% | 0,518 |

## 4. Tái lập

Dùng Python 3.11. Để dùng trọng số đã học, chỉ cần thực hiện các bước trong [README](../README.md). Để huấn luyện lại, cần dữ liệu đúng thứ tự trong `data/processed`, bao gồm `audio_16k`, lưới DINOv3 và trọng số V1 của dự án. Dùng `scripts/03_build_dataset.py --save-wav` và `scripts/04_cache_dinov3_tokens.py` nếu cần dựng lại từ đầu. Thực hiện trong bản sao riêng để giữ nguyên kết quả đã báo cáo.

```bash
python -m pip install -r requirements.txt
python scripts/11_cache_voice_features.py --download --workers 4
python scripts/12_refit_age.py
python app/setup_age.py --directory checkpoints/age_v2
python scripts/13_evaluate_refit.py
```

Lệnh cuối so sánh cả hai đầu ra trên cùng tập kiểm thử và tạo `comparison.json` cùng `demo_aggregate.json` trong `checkpoints/age_v2`. Khi triển khai lại sau một lần huấn luyện khác, chép `age_head_v2.npz` vào `app/model/`, chép `comparison.json` thành `app/model/age_v2_comparison.json`, chạy `python app/setup_age.py` và `python scripts/10_evaluate_demo.py`, rồi khởi động lại ứng dụng. Giữ riêng bộ nhớ đệm đặc trưng của từng giọng nói. Bản phát hành chỉ chứa trọng số đã học và số liệu tổng hợp của lần huấn luyện này.

[Xem nhật ký 15 lượt](../checkpoints/age_v2/fit.json) · [Bảng đối chiếu chi tiết](../app/model/age_v2_comparison.json) · [Thực nghiệm trên máy](http://127.0.0.1:7860/static/evaluation.html)
