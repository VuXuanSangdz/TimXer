# Thử nghiệm bổ sung giọng nói tiếng Việt cho TimeXer và DINOv3

**Kết luận** · Hệ thống chưa đạt mục tiêu 70–80% đúng nhóm tuổi. V3 cải thiện trên tập xác thực nhưng giảm khi kiểm thử. Giữ V2 trong tổng đài mặc định. V3 có thể chạy riêng để đối chiếu trong buổi báo cáo.

## 1. Đánh giá trên cùng người nói

Chấm một nhóm có điểm cao nhất cho mỗi bản ghi. Giữ cả các dự đoán có điểm thấp. Năm nhóm theo thứ tự là dưới 18, 18–29, 30–49, 50–64 và 65+. Mỗi người trong Common Voice 17 chỉ xuất hiện trong một tập. Tập xác thực có 1.030 bản ghi của 454 người. Tập kiểm thử có 1.255 bản ghi của 454 người khác.

| Chỉ số | V2 mặc định | V3 thử nghiệm |
|---|---:|---:|
| Tỷ lệ đúng trên tập xác thực | 53,40% | 58,25% |
| Đúng nhóm trên toàn bộ tập kiểm thử | 669/1.255 (53,31%) | 634/1.255 (50,52%) |
| Macro-F1 kiểm thử | 0,486 | 0,472 |
| Đúng nhóm trên tiếng Việt | 198/361 (54,85%) | 181/361 (50,14%) |
| Macro-F1 tiếng Việt trên 5 nhóm | 0,268 | 0,236 |
| Đúng nhóm trên tiếng Anh | 471/894 (52,68%) | 453/894 (50,67%) |

Chênh lệch V3 so với V2 trên toàn tập là **−2,79 điểm phần trăm**. Khoảng tin cậy 95% theo bootstrap ghép cặp 5.000 lần, lấy mẫu lại theo người nói, từ −5,83 đến +0,35 điểm. Trên tiếng Việt, chênh lệch là **−4,71 điểm**, khoảng từ −9,36 đến −1,05 điểm. Các khoảng này chỉ mô tả biến thiên của mẫu người nói hiện có. Số liệu đo từng đoạn, chưa đo độ chính xác của một cuộc gọi nhiều lượt.

| Nhóm | Số người Việt kiểm thử | Đúng V2 tiếng Việt | Đúng V3 tiếng Việt | Đúng V2 mọi ngôn ngữ | Đúng V3 mọi ngôn ngữ |
|---|---:|---:|---:|---:|---:|
| Dưới 18 | 2 | 13/45 | 11/45 | 133/225 | 130/225 |
| 18–29 | 9 | 168/184 | 159/184 | 228/377 | 216/377 |
| 30–49 | 5 | 17/92 | 10/92 | 126/294 | 115/294 |
| 50–64 | 1 | 0/40 | 1/40 | 167/303 | 154/303 |
| 65+ | 0 | Chưa đo được | Chưa đo được | 15/56 | 19/56 |

**Giới hạn quan trọng nhất** · Cả 56 mẫu kiểm thử 65+ đều là tiếng Anh. V3 đúng thêm 4 mẫu trong nhóm này nhưng cũng dự đoán 65+ cho 64/303 mẫu 50–64, so với 48/303 ở V2. Chưa thể kết luận về độ chính xác cho người Việt 65+. Với người Việt 50–64, 36/40 đoạn bị V3 xếp vào 18–29. Tất cả 40 đoạn có nhãn gốc `sixties` của một người. Ánh xạ `teens` vào dưới 18 và `sixties` vào 50–64 chỉ xấp xỉ vì dữ liệu theo thập niên.

Tập xác thực tiếng Việt chỉ có người ở độ tuổi 20–49. Tỷ lệ đúng cao hơn ở bước này chưa chứng minh khả năng nhận biết giọng lớn tuổi. Macro-F1 luôn tính trên năm lớp, quy ước bằng 0 cho lớp không đủ dữ liệu. Bộ lọc điểm sẵn có của tổng đài yêu cầu điểm đầu từ 60% và hơn nhóm thứ hai ít nhất 25 điểm phần trăm. Nếu chỉ xét hai điều kiện điểm, V3 đúng 119/213 trên 361 đoạn tiếng Việt. Chỉ 213 đoạn vượt ngưỡng, chưa tính cảnh báo chất lượng.

## 2. Đã bổ sung những gì

- [Common Voice 22 tiếng Việt, bản sao của fsicoli](https://huggingface.co/datasets/fsicoli/common_voice_22_0/tree/ae911de250fe9375d08e2daa2105b671d659d446/transcript/vi) ghi giấy phép CC0. Loại mã người nói và mã bản ghi có sẵn trong toàn bộ dữ liệu gốc trước khi chọn tối đa 45 đoạn mỗi mã. Gần 5.000 bản ghi nhãn 60–69 thuộc mã người nói đã có trong tập kiểm thử nên bị loại. Trong 367 đoạn tải thêm, 24 đoạn của 5 mã qua mọi bước lọc. Có 14 đoạn nhóm 18–29 và 10 đoạn nhóm 30–49. 23 đoạn thuộc phần `other` chưa được cộng đồng xác thực đầy đủ nên nhận hệ số 0,5. Một đoạn từ phần `test` của CV22 được dùng để học sau khi lọc. Chỉ dùng CV17 để đánh giá. Đây không phải phép đánh giá trên bộ chuẩn CV22.
- [LSVSC, bản sao của doof-ferb](https://huggingface.co/datasets/doof-ferb/LSVSC/tree/269de0604fd94765648cbfcaed4341ef65a31e50) ghi giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Xem [bài báo về LSVSC](https://www.mdpi.com/2079-9292/13/5/977) và [mã xử lý nhãn](https://github.com/phineas-pta/fine-tune-whisper-vi/blob/main/misc/clean-lsvsc.py). Chọn 39 nhóm hàng của phần train có nhãn biên cần tìm theo thống kê Parquet. Đã lấy 584 đoạn `old` và 157 đoạn `very old` trước lọc. Giữ **1.209 đoạn** cho nhiệm vụ phụ, gồm 18 trẻ em, 388 trẻ, 409 trung niên, **348 già và 46 rất già**. Đây là nhãn định tính. Không gán mốc 50 hoặc 65 tuổi cho các nhãn này. Số đoạn không cho biết số người khác nhau.

Đầu vào chọn lọc gồm 2.345 đoạn, tối đa 600 đoạn mỗi nhãn LSVSC. Chuyển về mono 16 kHz, loại đoạn ngắn hoặc tín hiệu quá yếu, khử nhiễu, cắt khoảng lặng, chuẩn hóa về 5 giây và so trùng waveform. Còn 2.269 đoạn. So độ tương đồng cosine trung bình của hai bộ đặc trưng sau khi trừ trung bình tập huấn luyện tiếng Việt. Loại cả nhóm khi có đoạn đạt ngưỡng 0,55 với dữ liệu cũ. Dùng mã người nói CV22 và cụm tương đồng từ 0,75 cho LSVSC. Đã loại 917 đoạn theo quy tắc này và 119 đoạn vì giới hạn 20 đoạn mỗi cụm LSVSC. **Còn 1.233 đoạn**. Phép lọc có thể loại nhầm hoặc bỏ sót vì LSVSC thiếu mã người nói. Không thể xác nhận người nói ở hai nguồn hoàn toàn tách biệt.

Bản thăm dò đầu tiên dùng 0,55 cho cả hai ngưỡng. Liên kết bắc cầu tạo một cụm 1.826 đoạn và chỉ còn 77 đoạn LSVSC sau khi loại trùng. Tỷ lệ đúng kiểm thử toàn tập của lần này là 53,15%, tiếng Việt 51,80%. Đã sửa cách gom cụm, giữ nguyên ngưỡng so với tập cũ. Cả hai lần đều có nhật ký. Đây là tập kiểm thử cũ đã được sử dụng trong nhiều thí nghiệm. Cần một tập độc lập mới để xác nhận kết quả sau cùng.

## 3. Kiến trúc và lựa chọn mô hình

Giữ cố định TimeXer, DINOv3 và V2. Huấn luyện lại phần phân loại gồm tầng ẩn 192 nút dùng chung, đầu ra 5 nhóm tuổi cho 6.208 đoạn có nhãn chính (6.184 gốc và 24 bổ sung), và đầu phụ với bốn câu hỏi nhị phân về thứ tự tuổi cho 1.209 đoạn LSVSC. Đầu phụ chỉ tham gia khi học. Mỗi đầu vào bổ sung có 192 đặc trưng CAM++ và 256 đặc trưng WeSpeaker ResNet34-LM từ [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models). Không dùng mã người nói làm đầu vào.

Chạy 6 cấu hình, mỗi cấu hình 4 seed (42, 73, 101, 2026). Dừng sớm theo log loss xác thực. Chọn trên tập xác thực theo 65% tỷ lệ đúng và 35% Macro-F1, thử bốn tỷ lệ phối hợp với V2. Cấu hình được chọn là `light`, các epoch 3, 10, 4 và 2. Kết hợp 20% logits V2 với 80% logits trung bình của bốn bộ phân loại mới sau hiệu chỉnh. Phiên bản tính từ đặc trưng lưu sẵn và phiên bản dùng ONNX cho cùng nhóm trên 1.255/1.255 mẫu.

| Đối chứng cùng cấu hình và tỷ lệ phối hợp | Đúng trên xác thực | Macro-F1 xác thực |
|---|---:|---:|
| Hai bộ trích xuất, chỉ dùng dữ liệu gốc | 57,28% | 0,583 |
| Thêm Common Voice 22 | 56,99% | 0,581 |
| Thêm cả nhiệm vụ phụ LSVSC | 58,25% | 0,597 |

Phần lớn mức tăng trên tập xác thực đã xuất hiện khi đổi bộ đặc trưng và cách học. Các số trên chưa đủ để khẳng định dữ liệu bổ sung giúp dự đoán tốt hơn ngoài mẫu.

## 4. Chạy thử và tái lập

Dùng Python 3.11 trong thư mục dự án đã cài theo README. Mở [bảng so sánh tiếng Việt](http://127.0.0.1:7860/static/evaluation.html#age_v3-vi) khi ứng dụng đang chạy. Để thử V3 ở cổng khác, dùng các lệnh sau.

```powershell
python app/setup_age.py --v3
python scripts/run_demo.py --call --age-model v3 --port 7861
```

Khi có đủ dữ liệu gốc và bộ nhớ đệm V2 theo [hướng dẫn V2](HUAN_LUYEN_V2.md), có thể huấn luyện lại trong bản sao riêng. Dùng thư mục dữ liệu bổ sung trống cho lần tải đầu tiên.

```powershell
python -m pip install -r requirements.txt
python scripts/11_cache_voice_features.py --resnet --download --workers 4
python scripts/14_prepare_sources.py --data data/processed --folder data/raw/new_speech
python scripts/14_cache_vietnamese.py --data data/processed --folder data/raw/new_speech --out data/processed/new_v3.npz
python scripts/15_train_transfer.py
python scripts/16_evaluate_transfer.py
```

Lệnh cuối cần đồ thị V2 đã tạo bằng `app/setup_age.py`. Để chạy lại phép đánh giá trong cùng bản sao, giữ nguyên mô hình đã chọn. Không công bố âm thanh, mã cá nhân hoặc đặc trưng từng giọng. [Nhật ký](../checkpoints/age_v3/fit.json) · [Kết quả V3](../app/model/age_v3_comparison.json) · [Bản thăm dò](../checkpoints/age_v3/pilot_comparison.json).

## 5. Ưu tiên cho lần thu tiếp theo

Ưu tiên tuyển người tự nguyện có tuổi thật tại thời điểm thu, đặc biệt 50–64 và 65+. Có thể dùng [trang thu âm](http://127.0.0.1:7860/static/collect.html) với một mã ngẫu nhiên ổn định cho mỗi người. Mốc khởi đầu đề xuất là 30 người mỗi nhóm lớn tuổi, mỗi người nói 3–5 câu chăm sóc khách hàng trên nhiều thiết bị. Tách theo người trước khi chia đoạn, giữ riêng một nhóm người chưa từng dùng để huấn luyện hay chọn mô hình. Cần mở rộng cả các nhóm trẻ hơn và đo lại trên cuộc gọi thực tế. Mốc thu này không bảo đảm độ chính xác 70–80%.
