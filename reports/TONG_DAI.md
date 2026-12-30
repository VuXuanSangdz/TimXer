# Tổng đài AI · 6 API cho bản demo tiếng Việt

Tổng đài dùng lại mô hình TimeXer-DINOv3 để gợi ý cách trả lời khi khách hàng bật tính năng này. Kịch bản minh họa hỗ trợ viễn thông. Không truy cập dữ liệu thuê bao, phát sinh giao dịch hoặc chuyển cuộc gọi thật.

## Chạy trên máy tính

Dùng Python 3.11 trong môi trường ảo. Từ thư mục gốc của dự án, chạy lần lượt các lệnh sau.

```bash
python -m pip install -r app/requirements-render.txt "onnx>=1.17,<1.21"
python app/setup_age.py
python app/setup_speech.py
python scripts/run_demo.py --call
```

Ba bước đầu cần mạng khi cài đặt. Trình cài kiểm tra SHA-256 của trọng số CAM++ và hai gói giọng nói tiếng Việt. Các trọng số giọng nói không được đưa lên Git. Những lần sau chỉ cần lệnh cuối. Dừng bằng Ctrl+C. Nếu cổng 7860 đang được dùng, thêm `--port 7861` và sửa biến `baseUrl` trong Postman.

Mở [tổng đài](http://127.0.0.1:7860/call), [tài liệu FastAPI](http://127.0.0.1:7860/docs) hoặc tải [bộ yêu cầu Postman](TimeXer.postman_collection.json). [Health](http://127.0.0.1:7860/api/health) hiển thị sự hiện diện của hai bộ tệp trong `speech_files`. Mô hình giọng nói được nạp khi dùng lần đầu. Giao diện và xử lý âm thanh hoạt động tại máy chủ đang chạy ứng dụng. Giao diện Swagger mặc định của FastAPI có thể cần mạng để tải tài nguyên hiển thị.

Kiểm tra phiên bản ở [thông tin mô hình](http://127.0.0.1:7860/api/model). V2 dùng thêm CAM++ khi khách bật ước lượng tuổi. [Báo cáo V2](HUAN_LUYEN_V2.md) trình bày hiệu quả theo từng nhóm và giới hạn của mẫu tiếng Việt.

## Thử trong một phút

1. Bật **Ước lượng nhóm tuổi** nếu muốn thử TimeXer. Bấm **Bắt đầu cuộc gọi**, cho phép dùng micro và nghe lời chào.
2. Khi thấy **Đang nghe**, nói “Mạng Wi-Fi nhà tôi không vào được, tôi phải làm thế nào?” rồi dừng khoảng 0,8 giây. Trình duyệt tự gửi câu nói đến máy chủ.
3. Đợi tổng đài hỏi về đèn nguồn, trả lời “Có, đèn đang sáng”. Tiếp tục với “Không có đèn đỏ” và “Đã vào được”. Tổng đài tạm ngừng nhận âm thanh khi đang xử lý hoặc đọc, sau đó tự nghe tiếp. Dùng **Ngắt lời** nếu muốn kết thúc lời đọc sớm.
4. Chọn **Ngắn gọn** hoặc **Từng bước** để so sánh cách trả lời cùng một yêu cầu. Bấm **Nghe lại** nếu trình duyệt chặn tự phát âm thanh.
5. Bấm **Kết thúc** để đóng micro và xem một nhóm tuổi ước lượng cho cuộc gọi nếu đã có bản ghi phù hợp. Mở **Xem điểm chi tiết** khi cần giải thích độ chắc chắn. Bắt đầu cuộc gọi mới sẽ xóa hội thoại và điểm cũ trên giao diện.

**Chế độ thủ công** vẫn cho phép sửa bản chép lời trước khi gửi. Bấm **Tắt mic** để chuyển sang chế độ này hoặc nhập chữ ngay từ đầu. Nếu bị chặn quyền micro, có thể tải tệp hoặc nhập yêu cầu. Bấm **Bật mic** để chuyển lại chế độ rảnh tay.

![Giao diện đang thử tình huống mạng Wi-Fi bằng giọng nói tổng hợp](figures/app_call.png)

## Hợp đồng API

Mỗi chức năng có một đường dẫn POST độc lập. Dùng JSON UTF-8 trừ đầu vào của STT và đầu ra của TTS. Sáu API dùng chung các hàm nghiệp vụ. Máy chủ không lưu trạng thái cuộc gọi. Trình duyệt giữ nội dung và truyền `next_state` của lượt trước vào `state` của lượt tiếp theo.

| API | Đầu vào chính | Kết quả |
|---|---|---|
| `/api/calls` | `action` là `start`, `turn` hoặc `end`. Lượt `turn` cần `text`, có thể gửi `state`, `style`, `age` | Lời đáp, tốc độ đọc và trạng thái tiếp theo. Lượt trao đổi có thêm ý định và đánh giá điểm tuổi |
| `/api/stt` | Multipart `file`, `source=mic` hoặc `upload`, `analyze_age=false` mặc định | Bản chép lời, thời lượng, cảnh báo và `age` nếu được yêu cầu và xử lý được |
| `/api/intent` | `text` và `state` tùy chọn | Mã ý định, nhãn, phương pháp và điểm tương đồng nếu dùng TF-IDF |
| `/api/uncertainty` | `probs` đủ 5 nhóm, tổng bằng 1, có thể kèm `warnings` | `use_age`, nhóm đứng đầu, điểm, khoảng cách giữa hai nhóm đầu, ngưỡng và lý do bỏ qua |
| `/api/personalize` | `intent`, `style`, `age` tùy chọn và `state` nếu cần hỏi lại | `reply`, `style`, `speed`, `source`, `next_state` và `uncertainty` |
| `/api/tts` | `text` từ 1 đến 500 ký tự, `speed` từ 0,8 đến 1,25 | Dữ liệu nhị phân WAV PCM 16 bit, 22.050 Hz, kiểu `audio/wav` |

### Thử bằng Python

Cài `requests`, đặt tệp `khach.wav` vào thư mục hiện hành và chạy ví dụ dưới đây. Thay `False` bằng `True` ở trường `analyze_age` nếu muốn dùng điểm tuổi và đã có sự đồng ý của người nói.

```python
from pathlib import Path
import requests

def post(route, **kwargs):
    r = requests.post("http://127.0.0.1:7860/api/" + route, timeout=120, **kwargs)
    r.raise_for_status()
    return r

start = post("calls", json={"action": "start"}).json()
with open("khach.wav", "rb") as f:
    stt = post("stt", files={"file": f}, data={"analyze_age": False}).json()
text = stt["text"]
age = stt["age"]
topic = post("intent", json={"text": text}).json()
if age:
    print(post("uncertainty", json=age).json())
advice = post("personalize", json={"intent": topic["intent"], "style": "guided", "age": age}).json()
print(advice["reply"])
turn = post("calls", json={"action": "turn", "state": start["next_state"],
                            "text": text, "style": "guided", "age": age}).json()
sound = post("tts", json={"text": turn["reply"], "speed": turn["speed"]})
Path("phan-hoi.wav").write_bytes(sound.content)
print(post("calls", json={"action": "end", "state": turn["next_state"]}).json())
```

Trong ứng dụng tích hợp, `/api/calls` tự xác định ý định và cá nhân hóa cho mỗi lượt. Có thể gọi riêng ba API quyết định để xem trước hoặc so sánh, như trong ví dụ.

### Nguyên tắc cá nhân hóa

- Giao diện mặc định tắt ước lượng tuổi. Khi bật, trình duyệt giữ điểm tổng hợp của một người nói trong cuộc gọi. Mỗi nhóm có điểm bằng trung bình các điểm của nhóm đó qua các lượt, với trọng số là thời lượng từng đoạn tính bằng giây, tối đa 5 giây mỗi đoạn. Nhóm có điểm tổng hợp cao nhất là kết quả chính. Đây là quy tắc tổng hợp thử nghiệm, chưa đo mức cải thiện độ chính xác.
- Lượt micro dưới 1,5 giây chỉ dùng để chép lời. Các đoạn có cảnh báo chỉ cho ước lượng sơ bộ khi chưa có đoạn đạt chất lượng. Khi có đoạn đạt chất lượng, hệ thống chỉ tổng hợp các đoạn đạt chất lượng. Nhập chữ, nghe lại hoặc đổi cách tư vấn không tăng số mẫu. Tắt ước lượng để xóa điểm. Khi đổi người nói, hãy bắt đầu cuộc gọi mới.
- Khi tự động, chỉ dùng điểm khi nhóm đầu đạt tối thiểu 0,60, hơn nhóm thứ hai ít nhất 0,25 và không có cảnh báo âm thanh. Đây là ngưỡng minh họa, chưa hiệu chỉnh trên tập xác thực. Không dùng để xác minh tuổi hay giới hạn quyền tiếp cận dịch vụ.
- Quy tắc minh họa gợi ý `guided` cho nhóm 50–64 và 65+, `brief` cho 18–29, `standard` cho các nhóm còn lại. Chưa có bằng chứng người ở một độ tuổi cụ thể sẽ thích một cách trả lời nhất định. Khách hàng luôn có thể tự chọn. Lựa chọn rõ ràng được ưu tiên. Thiếu điểm hoặc điểm không đủ ngưỡng thì chế độ tự động dùng `standard`.
- Nhận diện yêu cầu kết hợp ngữ cảnh, cụm từ tiếng Việt và TF-IDF ký tự từ các câu mẫu tự soạn. Sáu chủ đề chính là Wi-Fi, Internet gia đình, dữ liệu di động, hóa đơn, khiếu nại và gặp nhân viên. Hệ thống hỏi lại khi không nhận diện được. Phản hồi theo kịch bản, chưa được đánh giá bằng bộ hội thoại thực tế.

### Dữ liệu và lỗi

- Chế độ rảnh tay nhận diện tiếng nói theo năng lượng so với mức nền, giữ một đoạn âm thanh trước lúc phát hiện và tự ngắt sau khoảng 0,8 giây im lặng hoặc khi đủ 19 giây. Hãy nói từng câu trong môi trường yên tĩnh. Tiếng ồn lớn có thể kích hoạt nhầm và khoảng dừng dài có thể tách một câu thành hai lượt.
- API STT nhận WAV, FLAC hoặc MP3 mà libsndfile giải mã được, tối đa 8 MiB và từ 0,8 đến 20 giây, một hoặc hai kênh, 8–96 kHz. Chế độ rảnh tay gửi WAV mono ở tần số của trình duyệt, máy chủ chuyển về 16 kHz. Bản ghi thủ công được chuyển sang WAV 16 kHz trước khi gửi. Chỉ dùng localhost hoặc HTTPS cho micro.
- Các API tổng đài không ghi âm thanh, văn bản hay điểm tuổi vào SQLite. Khi chạy trên máy chủ khác, trình duyệt gửi tệp đến chính máy chủ đó. Không đưa dữ liệu khách hàng thật vào bản mô phỏng.
- HTTP 400 cho tệp rỗng, 413 khi vượt kích thước, 422 khi âm thanh hoặc dữ liệu đầu vào không hợp lệ, 503 khi thiếu bộ giọng nói. Nếu thiếu mô hình, vẫn có thể thử luồng văn bản.
- Chạy `python -m pytest tests -q` sau khi cài thêm PyTorch CPU, pytest và httpx. Bài kiểm thử giọng nói thật của mô hình được bỏ qua nếu chưa cài tệp STT/TTS. Bài kiểm thử dùng giọng nói tổng hợp, không đo độ chính xác nhận dạng trên khách hàng thực tế.
- Chạy `node --test tests/call-voice.test.cjs` để kiểm tra tách lượt, loại tiếng động ngắn và tổng hợp nhóm tuổi.

### Mô hình tiếng Việt

Ứng dụng dùng [Zipformer tiếng Việt 30M int8](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/zipformer-transducer-models.html) để chép lời và [Piper VITS vi_VN-vais1000-medium](https://k2-fsa.github.io/sherpa/onnx/tts/all/Vietnamese/vits-piper-vi_VN-vais1000-medium.html) để tạo giọng đọc qua sherpa-onnx. Tệp giới thiệu và thẻ mô hình nằm trong thư mục cài đặt. Nhánh này giữ nguyên trọng số TimeXer-DINOv3.
