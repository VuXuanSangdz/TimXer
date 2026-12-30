# syntax=docker/dockerfile:1
# Prepare the verified inference assets without shipping the build tools or training data.
FROM python:3.11-slim AS assets
WORKDIR /build
ARG WITH_SPEECH=1
ARG WITH_AGE_V2=1
COPY app/setup_speech.py app/setup_age.py ./app/
COPY src/models/voice_features.py ./src/models/
RUN if [ "$WITH_SPEECH" = 1 ]; then python app/setup_speech.py; fi
RUN if [ "$WITH_AGE_V2" = 1 ]; then pip install --no-cache-dir 'onnx>=1.17,<1.21' 'numpy<3'; fi
COPY app/model/timexer_dinov3.onnx app/model/model_card.json app/model/age_head_v2.npz app/model/age_v2_comparison.json ./app/model/
RUN set -eu; if [ "$WITH_AGE_V2" = 1 ]; then \
      python app/setup_age.py; \
      test -s app/model/timexer_age_v2.onnx; test -s app/model/campplus.onnx; \
      rm app/model/timexer_dinov3.onnx; \
    else test -s app/model/timexer_dinov3.onnx; fi; \
    rm app/model/age_head_v2.npz

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    APP_DATA_DIR=/tmp/app_data PRIVATE_RAW_DIR=/tmp/private_raw \
    NUMBA_CACHE_DIR=/tmp/numba MPLCONFIGDIR=/tmp/mpl OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 timexer \
    && install -d -m 700 -o timexer -g timexer /tmp/app_data /tmp/private_raw
WORKDIR /code
COPY app/requirements-render.txt ./requirements.txt
RUN pip install -r requirements.txt
COPY --from=assets /build/app/model ./app/model
COPY src/common/*.py ./src/common/
COPY src/data/audio_processing.py ./src/data/
COPY src/models/voice_features.py ./src/models/
COPY app/backend/*.py ./app/backend/
COPY app/frontend ./app/frontend
USER timexer
EXPOSE 7860
HEALTHCHECK --interval=30s --start-period=45s --timeout=8s --retries=3 \
  CMD python -c "import json, os, urllib.request; h=json.load(urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','7860')+'/api/health',timeout=5)); exit(0 if h.get('model_loaded') and h.get('backend')=='onnxruntime' else 1)"
CMD ["sh", "-c", "exec uvicorn app.backend.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
