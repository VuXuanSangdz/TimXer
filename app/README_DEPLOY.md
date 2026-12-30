# Deploy TimeXer AI (Dự đoán độ tuổi từ giọng nói)

Ứng dụng là một container Docker duy nhất (FastAPI + UI tĩnh + ONNX Runtime), cổng **7860**.

## Docker Hub

[Workflow phát hành](../.github/workflows/dockerhub.yml) gọi [CI](../.github/workflows/ci.yml) khi push lên bất kỳ nhánh nào có workflow này. Mỗi lượt đạt được phát hành dưới thẻ SHA đầy đủ của commit đầu nhánh. Riêng `feat/voice-age-experiments` cập nhật thêm `latest` trên Docker Hub. Khi chạy lại một commit đã cũ, workflow kiểm tra đầu nhánh để tránh hạ phiên bản `latest`. Pull request chỉ chạy CI.

### Thiết lập một lần

1. Trong [Docker Hub](https://hub.docker.com/repositories), tạo kho `timexer-dinov3-voice-age` trong tài khoản cá nhân và đặt [quyền truy cập Public](https://docs.docker.com/docker-hub/repos/manage/access/).
2. Tạo [personal access token](https://docs.docker.com/security/access-tokens/) có quyền **Read & Write**. Trong [GitHub Actions Secrets](https://github.com/VuXuanSangdz/TimXer/settings/secrets/actions), tạo hai repository secret. `DOCKERHUB_USERNAME` chứa Docker ID viết thường, `DOCKERHUB_TOKEN` chứa token. Giữ token ngoài mã nguồn, lệnh shell và nhật ký.
3. Sau khi lưu secret, push mã nguồn để tự động chạy. Khi cần chạy thủ công, vào [CD — Docker Hub](https://github.com/VuXuanSangdz/TimXer/actions/workflows/dockerhub.yml), chọn **Run workflow**. Để cập nhật cả `latest`, chọn nhánh `feat/voice-age-experiments` và đánh dấu `latest`. Lệnh GitHub CLI tương đương được ghi bên dưới.

```bash
gh workflow run dockerhub.yml --ref feat/voice-age-experiments -f latest=true
```

### Bản phát hành được kiểm tra thế nào?

* Hai job chạy song song. Một job kiểm thử JavaScript và Python với trọng số thật. Job còn lại build Dockerfile gốc cho Linux/AMD64, khởi động ứng dụng bằng người dùng không có quyền root và chạy [bài thử container](../scripts/smoke_container.py).
* Bài thử xác nhận mô hình ONNX V2, năm nhóm tuổi và giao diện cuộc gọi. Hệ thống tự đọc một câu hỏi về hóa đơn, dự đoán nhóm tuổi từ WAV, chép lời và kiểm tra ý định tư vấn. Đây là kiểm tra chức năng. Độ chính xác phân loại cần đánh giá riêng trên dữ liệu có nhãn.
* Khi cả hai job đạt, CD nạp image từ artifact của chính lượt chạy và đối chiếu ID trước khi đăng nhập. CD đẩy thẻ SHA trước, sau đó cập nhật `latest` nếu đúng nhánh phát hành. Với từng thẻ, CD thử kéo lại bằng cấu hình Docker trống và so khớp ID. Kiểm tra dòng `Public pull verified` trong Summary để xác nhận. Lỗi ở bước này có thể xảy ra sau khi đã đẩy thẻ.
* Trên `main`, job GHCR nhận cùng artifact và hoạt động độc lập với thông tin đăng nhập Docker Hub. Để quay lại phiên bản trước, thay `latest` bằng SHA đầy đủ của lần phát hành đã đạt.

### Chạy bản đã phát hành

Dùng [kho Docker Hub của dự án](https://hub.docker.com/r/vuxuansang/timexer-dinov3-voice-age/tags). Cổng `7861` trên máy chủ giúp tránh xung đột khi ứng dụng cục bộ đang dùng `7860`.

```bash
docker pull vuxuansang/timexer-dinov3-voice-age:latest
docker run --rm -p 127.0.0.1:7861:7860 vuxuansang/timexer-dinov3-voice-age:latest
```

Mở [tổng đài](http://127.0.0.1:7861/call) hoặc [trạng thái](http://127.0.0.1:7861/api/health). Nếu có mã nguồn, chạy `python scripts/smoke_container.py http://127.0.0.1:7861` trong cửa sổ khác. Khi dùng `--rm` và không gắn volume, dữ liệu phiên trong container bị xóa khi dừng.

### Chạy từ artifact khi chưa kết nối Docker Hub

Trong **Actions → CD — Docker Hub → Summary → Artifacts**, tải `timexer-<SHA>` của lượt chạy thành công trên nhánh và giải nén ZIP. Artifact lưu một ngày. Trong thư mục đã giải nén, thay `COMMIT_SHA` bằng mã đầy đủ trong thông báo của `docker load`.

```bash
docker load -i timexer.tar.gz
docker run --rm -p 127.0.0.1:7861:7860 timexer:COMMIT_SHA
```

## Bộ phân loại V2

Hai Dockerfile mặc định dựng mô hình mới bằng `app/setup_age.py` từ ONNX V1, đầu phân loại đã học và bộ trích xuất CAM++ tải khi build. Có thể đặt `--build-arg WITH_AGE_V2=0` để dùng V1. Dùng `/api/model` để kiểm tra trường `run_name`. Xem [kết quả và giới hạn](../reports/HUAN_LUYEN_V2.md).

## Tổng đài tiếng Việt

Hai Dockerfile tải gói nhận dạng và tổng hợp tiếng Việt khi build bằng `app/setup_speech.py`. Cần kết nối tới GitHub Releases trong giai đoạn này. Khi chạy, mở `/call` và kiểm tra `speech_files` ở `/api/health`. Xem [hướng dẫn 6 API](../reports/TONG_DAI.md). Các mô hình nạp vào RAM khi dùng lần đầu. Với máy chủ ít RAM, đo mức sử dụng trước khi chạy nhiều người dùng. Có thể build với `--build-arg WITH_SPEECH=0` để chỉ dùng tổng đài văn bản và dự đoán tuổi. Cấu hình này không có STT và TTS.

## A. Hugging Face Spaces (Docker SDK) — khuyến nghị, miễn phí

1. Xuất model: `python scripts/07_export_model.py` → `app/model/{timexer_dinov3.onnx, timexer_dinov3_head.pt, model_card.json}`.
2. Tạo Space mới: https://huggingface.co/new-space → SDK **Docker**, hardware CPU basic (2 vCPU, 16 GB).
3. Đẩy code lên Space (Space là một git repo; file > 10 MB cần Git LFS):

```bash
pip install -U "huggingface_hub[cli]"
hf auth login                                    # token write
hf repo create timexer-ai-voice-age --type space --space_sdk docker   # tên tuỳ ý

git clone https://huggingface.co/spaces/<hf_username>/timexer-ai-voice-age space && cd space
# copy phần cần thiết của repo
robocopy ..\src src /E ; robocopy ..\configs configs /E ; robocopy ..\app app /E /XD data certs speech __pycache__
copy ..\app\Dockerfile Dockerfile
git lfs install && git lfs track "*.onnx" "*.pt" && git add .gitattributes
git add . && git commit -m "TimeXer-DINOv3 voice age app" && git push
```

4. Thêm vào đầu `README.md` của Space (metadata bắt buộc):

```yaml
---
title: TimeXer AI – Voice Age
emoji: 🎙️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---
```

5. Space build ~5–8 phút → link dạng `https://huggingface.co/spaces/<hf_username>/timexer-ai-voice-age`
   (hoặc `https://<hf_username>-timexer-ai-voice-age.hf.space`). Trang thu thập dữ liệu: `/collect`.

> Nếu không đưa file ONNX lên (tiết kiệm LFS), app tự dựng model PyTorch: tải backbone DINOv3 từ `timm` lúc khởi
> động (cần `torch`, `timm` trong `requirements-deploy.txt`) và nạp `timexer_dinov3_head.pt` (~7 MB, đã có trong
> repo; chứa cả mean/std chuẩn hoá prosody).

## B. Render Docker Free (khuyến nghị nếu không dùng HF)

Image gốc repo (`Dockerfile`) dùng ONNX Runtime trên CPU. Hãy đo RAM khi dùng cả giọng nói và dự đoán tuổi trước khi chọn gói máy chủ.

1. Đưa repo lên GitHub (kèm `app/model/timexer_dinov3.onnx`).
2. https://dashboard.render.com → **New → Blueprint** (đọc `render.yaml`)  
   hoặc **New → Web Service** → kết nối repo:
   - Runtime: **Docker**
   - Dockerfile path: `Dockerfile` (thư mục gốc)
   - Docker build context: `.`
   - Instance: **Free**
   - Health check: `/api/health`
3. Render gán biến `PORT` — container đã lắng nghe `${PORT:-7860}`.
4. Link dạng `https://timexer-ai-voice-age.onrender.com` (HTTPS → điện thoại ghi âm được).

Giới hạn Free: ngủ sau 15 phút không ai vào, lần mở sau ~1 phút; hết 750 giờ instance/tháng thì tạm ngưng đến tháng sau.

* Fly.io: `fly launch --dockerfile Dockerfile --internal-port 7860`.
* Railway: deploy từ GitHub, Dockerfile = `Dockerfile`.

## C. VPS / máy nội bộ

```bash
docker build -t timexer-ai .
docker run -d --name timexer-ai -p 127.0.0.1:7860:7860 -v timexer-app-data:/tmp/app_data -v timexer-private-raw:/tmp/private_raw timexer-ai
```

Biến môi trường: `APP_DATA_DIR` (SQLite lịch sử), `PRIVATE_RAW_DIR` (bản ghi đóng góp), `HF_HOME` (cache timm).

## Kiểm tra sau deploy

```bash
curl https://<host>/api/health
curl -F "file=@sample.wav" -F "source=upload" https://<host>/api/predict
```
