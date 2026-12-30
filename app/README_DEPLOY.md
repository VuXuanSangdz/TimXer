# Deploy TimeXer AI (Dự đoán độ tuổi từ giọng nói)

Ứng dụng là một container Docker duy nhất (FastAPI + UI tĩnh + ONNX Runtime), cổng **7860**.

## Docker Hub

[Workflow phát hành](../.github/workflows/dockerhub.yml) tự chạy khi push lên một nhánh có cấu hình này. Pull request chỉ dùng [CI](../.github/workflows/ci.yml) để build và kiểm thử.

### Chuỗi phát hành

1. GitHub Actions chạy bộ kiểm thử phù hợp với phiên bản ứng dụng, build Dockerfile gốc cho Linux/AMD64 và khởi động container. Bản tổng đài có thêm [cuộc gọi thử](../scripts/smoke_container.py) bằng giọng tổng hợp. Kiểm thử chức năng này không đo độ chính xác dự đoán tuổi.
2. Khi kiểm thử đạt, [GHCR](../.github/workflows/ghcr.yml) nạp đúng image đã thử, so khớp ID, gắn thẻ SHA của commit rồi đẩy bằng `GITHUB_TOKEN`. GHCR cập nhật `latest` trên `main`. GitHub lưu digest vào biên nhận `timxer-hub-…` trong Actions và đặt trạng thái `Docker Hub / publish` thành đang chờ.
3. Trên máy Windows đã cấu hình, tác vụ `TimXer-DockerHub-Sync` chạy khi đăng nhập và mỗi 5 phút. [Script đồng bộ](../.github/scripts/Sync-DockerHub.ps1) kiểm tra kết quả các job, nguồn image, commit và digest trước khi sao chép từ GHCR sang Docker Hub. Tác vụ chỉ đọc siêu dữ liệu và dùng công cụ đã cài trên máy. Nó không thực thi mã từ commit.
4. Docker Hub nhận thẻ SHA đầy đủ cho mỗi lần push đạt. Chỉ đầu nhánh `feat/voice-age-experiments` được cập nhật `latest`. Sau khi xác minh thẻ công khai bằng cấu hình ẩn danh, tác vụ báo thành công trên commit. Xem trạng thái `Docker Hub / publish` để xác nhận image đã đến đích.

### Vận hành trên Windows

Máy cần đăng nhập Windows, có mạng, GitHub CLI đã đăng nhập với quyền đọc Actions và ghi trạng thái commit, cùng phiên Docker Hub của `vuxuansang` có quyền push. Tác vụ dùng Docker credential helper và `crane.exe` để chuyển image. Workflow không dùng `DOCKERHUB_TOKEN`. Khi máy tắt hoặc mất mạng, tác vụ xử lý tiếp khi máy sẵn sàng, trong thời gian biên nhận Actions còn được lưu. Nếu biên nhận hết hạn, chạy lại workflow của commit cần phát hành.

Bản đang chạy nằm trong `%LOCALAPPDATA%\TimXer\DockerHubSync` cùng `crane.exe`, nhật ký `delivery.log` và thư mục `state` chứa biên nhận đã gửi. Kiểm tra thay đổi trước khi cập nhật bản script cài trên máy. Thay đổi trong Git không tự ghi đè script cục bộ.

```powershell
Get-ScheduledTaskInfo -TaskName TimXer-DockerHub-Sync
Start-ScheduledTask -TaskName TimXer-DockerHub-Sync
Get-Content "$env:LOCALAPPDATA\TimXer\DockerHubSync\delivery.log" -Tail 12
```

Dùng `Disable-ScheduledTask -TaskName TimXer-DockerHub-Sync` để tạm dừng và `Enable-ScheduledTask -TaskName TimXer-DockerHub-Sync` để tiếp tục. Khi cần chạy lại thủ công cho bản tổng đài, dùng `gh workflow run dockerhub.yml --ref feat/voice-age-experiments -f latest=true` từ thư mục dự án.

### Chạy bản đã phát hành

Dùng [kho Docker Hub của dự án](https://hub.docker.com/r/vuxuansang/timexer-dinov3-voice-age/tags). Cổng `7861` trên máy chủ giúp tránh xung đột khi ứng dụng cục bộ đang dùng `7860`.

```bash
docker pull vuxuansang/timexer-dinov3-voice-age:latest
docker run --rm -p 127.0.0.1:7861:7860 vuxuansang/timexer-dinov3-voice-age:latest
```

Mở [tổng đài](http://127.0.0.1:7861/call) hoặc [trạng thái](http://127.0.0.1:7861/api/health). Nếu có mã nguồn, chạy `python scripts/smoke_container.py http://127.0.0.1:7861` trong cửa sổ khác. Khi dùng `--rm` và không gắn volume, dữ liệu phiên trong container bị xóa khi dừng.

### Chạy từ artifact khi chưa kết nối Docker Hub

Trong **Actions → CI, GHCR and Docker Hub queue → Summary → Artifacts**, tải `timexer-<SHA>` của lượt chạy thành công trên nhánh và giải nén ZIP. Artifact lưu một ngày. Trong thư mục đã giải nén, thay `COMMIT_SHA` bằng mã đầy đủ trong thông báo của `docker load`.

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
