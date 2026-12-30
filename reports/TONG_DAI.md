# Tổng đài AI · 6 API cho bản demo tiếng Việt

Tổng đài dùng lại mô hình TimeXer-DINOv3 để gợi ý cách trả lời khi khách hàng bật tính năng này. Kịch bản minh họa hỗ trợ viễn thông. Không truy cập dữ liệu thuê bao, phát sinh giao dịch hoặc chuyển cuộc gọi thật.

## Chạy trên máy tính

Dùng Python 3.11 trong môi trường ảo. Từ thư mục gốc của dự án, chạy lần lượt các lệnh sau.

```bash
python -m pip install -r app/requirements-render.txt
python app/setup_speech.py
python scripts/run_demo.py --call
```

Hai bước đầu cần mạng khi cài đặt. Trình cài tải hai gói từ GitHub, kiểm tra SHA-256 trước khi giải nén và chỉ giữ các tệp phục vụ suy luận trong `app/model/speech/`. Các trọng số giọng nói không được đưa lên Git. Những lần sau chỉ cần lệnh cuối. Dừng bằng Ctrl+C. Nếu cổng 7860 đang được dùng, thêm `--port 7861` và sửa biến `baseUrl` trong Postman.

Mở [tổng đài](http://127.0.0.1:7860/call), [tài liệu FastAPI](http://127.0.0.1:7860/docs) hoặc tải [bộ yêu cầu Postman](TimeXer.postman_collection.json). [Health](http://127.0.0.1:7860/api/health) hiển thị sự hiện diện của hai bộ tệp trong `speech_files`. Mô hình giọng nói được nạp khi dùng lần đầu. Giao diện và xử lý âm thanh hoạt động tại máy chủ đang chạy ứng dụng. Giao diện Swagger mặc định của FastAPI có thể cần mạng để tải tài nguyên hiển thị.

## Thử trong một phút

1. Bật **Gợi ý theo nhóm tuổi** nếu muốn dùng TimeXer. Bấm **Bắt đầu cuộc gọi** và nghe lời chào.
2. Bấm **Ghi âm**, nói “Mạng Wi-Fi nhà tôi không vào được, tôi phải làm thế nào?” rồi dừng. Nếu micro bị chặn, tải tệp hoặc nhập câu trực tiếp.
3. Xem và chỉnh bản chép lời trước khi bấm **Gửi**. Cột bên cạnh cho biết ý định, cách tư vấn, tốc độ đọc và lý do dùng hay bỏ qua gợi ý tuổi.
4. Đổi qua **Ngắn gọn** và **Từng bước**. Ứng dụng soạn lại cùng một phản hồi, giữ nguyên bước hội thoại. Bấm **Nghe lại** nếu trình duyệt chặn tự phát âm thanh.
5. Trả lời **Có, đèn đang sáng**, **Không có đèn đỏ**, rồi **Đã vào được** để thấy câu hỏi thay đổi theo ngữ cảnh. Bấm **Kết thúc**. Cuộc gọi mới sẽ xóa hội thoại cũ khỏi giao diện.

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

- Giao diện mặc định tắt ước lượng tuổi. Điểm chỉ áp dụng cho lượt thu âm được phân tích. Lượt nhập chữ vẫn có đầy đủ chức năng tư vấn.
- Khi tự động, chỉ dùng điểm khi nhóm đầu đạt tối thiểu 0,60, hơn nhóm thứ hai ít nhất 0,25 và không có cảnh báo âm thanh. Đây là ngưỡng minh họa, chưa hiệu chỉnh trên tập xác thực. Không dùng để xác minh tuổi hay giới hạn quyền tiếp cận dịch vụ.
- Quy tắc minh họa gợi ý `guided` cho nhóm 50–64 và 65+, `brief` cho 18–29, `standard` cho các nhóm còn lại. Chưa có bằng chứng người ở một độ tuổi cụ thể sẽ thích một cách trả lời nhất định. Khách hàng luôn có thể tự chọn. Lựa chọn rõ ràng được ưu tiên. Thiếu điểm hoặc điểm không đủ ngưỡng thì chế độ tự động dùng `standard`.
- Nhận diện yêu cầu kết hợp ngữ cảnh, cụm từ tiếng Việt và TF-IDF ký tự từ các câu mẫu tự soạn. Sáu chủ đề chính là Wi-Fi, Internet gia đình, dữ liệu di động, hóa đơn, khiếu nại và gặp nhân viên. Hệ thống hỏi lại khi không nhận diện được. Phản hồi theo kịch bản, chưa được đánh giá bằng bộ hội thoại thực tế.

### Dữ liệu và lỗi

- API STT nhận WAV, FLAC hoặc MP3 mà libsndfile giải mã được, tối đa 8 MiB và từ 0,8 đến 20 giây, một hoặc hai kênh, 8–96 kHz. Giao diện chuyển các định dạng trình duyệt hỗ trợ sang WAV 16 kHz trước khi gửi. Chỉ dùng localhost hoặc HTTPS cho micro.
- Các API tổng đài không ghi âm thanh, văn bản hay điểm tuổi vào SQLite. Khi chạy trên máy chủ khác, trình duyệt gửi tệp đến chính máy chủ đó. Không đưa dữ liệu khách hàng thật vào bản mô phỏng.
- HTTP 400 cho tệp rỗng, 413 khi vượt kích thước, 422 khi âm thanh hoặc dữ liệu đầu vào không hợp lệ, 503 khi thiếu bộ giọng nói. Nếu thiếu mô hình, vẫn có thể thử luồng văn bản.
- Chạy `python -m pytest tests -q` sau khi cài thêm PyTorch CPU, pytest và httpx. Bài kiểm thử giọng nói thật của mô hình được bỏ qua nếu chưa cài tệp STT/TTS. Bài kiểm thử dùng giọng nói tổng hợp, không đo độ chính xác nhận dạng trên khách hàng thực tế.

### Mô hình tiếng Việt

Ứng dụng dùng [Zipformer tiếng Việt 30M int8](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-transducer/zipformer-transducer-models.html) để chép lời và [Piper VITS vi_VN-vais1000-medium](https://k2-fsa.github.io/sherpa/onnx/tts/all/Vietnamese/vits-piper-vi_VN-vais1000-medium.html) để tạo giọng đọc qua sherpa-onnx. Tệp giới thiệu và thẻ mô hình nằm trong thư mục cài đặt. Nhánh này giữ nguyên trọng số TimeXer-DINOv3.
