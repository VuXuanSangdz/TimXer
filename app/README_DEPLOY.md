# Deploy TimeXer AI (Dự đoán độ tuổi từ giọng nói)

Ứng dụng là một container Docker duy nhất (FastAPI + UI tĩnh + ONNX Runtime), cổng **7860**.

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

Image gốc repo (`Dockerfile`) chỉ cài ONNX Runtime (không PyTorch) cho vừa gói Free **512 MB RAM**.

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
docker build -f app/Dockerfile -t timexer-ai .
docker run -d --name timexer-ai -p 7860:7860 -v $PWD/app_data:/tmp/app_data -v $PWD/private_raw:/tmp/private_raw timexer-ai
```

Biến môi trường: `APP_DATA_DIR` (SQLite lịch sử), `PRIVATE_RAW_DIR` (bản ghi đóng góp), `HF_HOME` (cache timm).

## Kiểm tra sau deploy

```bash
curl https://<host>/api/health
curl -F "file=@sample.wav" -F "source=upload" https://<host>/api/predict
```
