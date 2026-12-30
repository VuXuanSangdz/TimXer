"""
TimeXer AI — API + web UI (slide 3) + endpoint thu thập dữ liệu private (slide 2).

Chạy local:   uvicorn app.backend.main:app --host 0.0.0.0 --port 7860 --reload
Docker/HF:    xem app/Dockerfile
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import sys
import uuid
import wave
from contextlib import asynccontextmanager
from datetime import datetime
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent
sys.path.insert(0, str(ROOT))

from app.backend.inference import AudioInputError, VoiceAgePredictor, check_signal  # noqa: E402
from app.backend import call_api, speech  # noqa: E402
from src.common.constants import AGE_GROUP_LABELS_VI, AGE_GROUPS, SAMPLE_RATE, age_years_to_group  # noqa: E402

DATA_DIR = Path(os.environ.get("APP_DATA_DIR", APP_DIR / "data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
PRIVATE_RAW_DIR = Path(os.environ.get("PRIVATE_RAW_DIR", ROOT / "data" / "raw" / "private"))
DB_PATH = DATA_DIR / "history.db"
MAX_UPLOAD_MB = 15

predictor: VoiceAgePredictor | None = None


def db() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH)
    con.execute(
        "CREATE TABLE IF NOT EXISTS history (id TEXT PRIMARY KEY, ts TEXT, filename TEXT, source TEXT, pred_group TEXT, confidence REAL, probs TEXT, features TEXT, latency_ms INTEGER)"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS contributions (id TEXT PRIMARY KEY, ts TEXT, age_group TEXT, gender TEXT, locale TEXT, device TEXT, environment TEXT, path TEXT)"
    )
    return con


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor
    predictor = VoiceAgePredictor()
    app.state.age_model = predictor
    # One graph at a time on the small CPU deployment, without blocking /api/health.
    app.state.inference_slot = asyncio.Semaphore(1)
    con = db()
    with con:
        # Older records have no browser owner and are intentionally not exposed.
        if "owner" not in {row[1] for row in con.execute("PRAGMA table_info(history)")}:
            con.execute("ALTER TABLE history ADD COLUMN owner TEXT")
        con.execute("CREATE INDEX IF NOT EXISTS history_owner ON history(owner, ts DESC)")
    con.close()
    yield
    predictor = None
    app.state.age_model = None


app = FastAPI(title="TimeXer AI — Phân tích giọng nói và tổng đài mô phỏng", version="1.2.0", lifespan=lifespan)
app.include_router(call_api.router)


def browser_id(request: Request, response: Response) -> str:
    key = request.cookies.get("timexer_history", "")
    if len(key) != 32 or not all(c in "0123456789abcdef" for c in key):
        key = uuid.uuid4().hex
        response.set_cookie("timexer_history", key, httponly=True, samesite="lax",
                            secure=request.url.scheme == "https", max_age=30 * 86400)
    response.headers["Cache-Control"] = "private, no-store"
    return key


# ----------------------------------------------------------------------------- API
@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": predictor is not None, "backend": predictor.backend if predictor else None,
            "speech_files": {"stt": speech.present("stt"), "tts": speech.present("tts")}}


@app.get("/api/model")
def model_info():
    return {"age_groups": AGE_GROUPS, "labels_vi": AGE_GROUP_LABELS_VI, **(predictor.info if predictor else {}), "backend": predictor.backend if predictor else None}


async def _read_upload(file: UploadFile) -> bytes:
    blob = await file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if not blob:
        raise HTTPException(400, "File rỗng")
    if len(blob) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File quá lớn (> {MAX_UPLOAD_MB} MB)")
    return blob


@app.post("/api/predict")
async def predict(request: Request, response: Response, file: UploadFile = File(...), source: str = Form("upload"),
                  recorded_at: str | None = Form(None), explain: bool = Form(False)):
    assert predictor is not None
    blob = await _read_upload(file)
    try:
        rec = datetime.fromisoformat(recorded_at) if recorded_at else datetime.now()
    except ValueError:
        rec = datetime.now()
    try:
        async with request.app.state.inference_slot:
            res = await run_in_threadpool(predictor.predict, blob, recorded_at=rec, source_mic=(source == "mic"),
                                          explain=explain)
    except AudioInputError as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        logging.exception("Inference failed")
        raise HTTPException(500, "Mô hình gặp lỗi khi phân tích. Hãy thử lại.") from e
    rid = uuid.uuid4().hex[:12]
    res["id"] = rid
    res["timestamp"] = rec.isoformat(timespec="seconds")
    res["filename"] = file.filename or ("recording.wav" if source == "mic" else "upload")
    con = db()
    con.execute(
        "INSERT INTO history (id, ts, filename, source, pred_group, confidence, probs, features, latency_ms, owner) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        (rid, res["timestamp"], res["filename"], source, res["pred_group"], res["confidence"],
         json.dumps(res["probs"]), json.dumps(res["features"]), res["latency_ms"], browser_id(request, response)),
    )
    con.commit(); con.close()
    return res


@app.get("/api/history")
def history(request: Request, response: Response, limit: int = Query(20, ge=1, le=100)):
    con = db()
    rows = con.execute("SELECT id, ts, filename, source, pred_group, confidence, probs, features, latency_ms "
                       "FROM history WHERE owner=? ORDER BY ts DESC LIMIT ?",
                       (browser_id(request, response), limit)).fetchall()
    con.close()
    return [
        {"id": r[0], "timestamp": r[1], "filename": r[2], "source": r[3], "pred_group": r[4], "pred_label_vi": AGE_GROUP_LABELS_VI.get(r[4], r[4]), "confidence": r[5], "probs": json.loads(r[6]), "features": json.loads(r[7]), "latency_ms": r[8]}
        for r in rows
    ]


@app.delete("/api/history")
def clear_history(request: Request, response: Response):
    con = db()
    con.execute("DELETE FROM history WHERE owner=?", (browser_id(request, response),))
    con.commit()
    con.close()
    return {"ok": True}


def validate_contribution(blob: bytes) -> list[str]:
    """Only store audio that matches the WAV format used by the collection page."""
    try:
        with wave.open(BytesIO(blob), "rb") as audio:
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, SAMPLE_RATE):
                raise ValueError
            samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
            if len(samples) != audio.getnframes():
                raise ValueError
    except (wave.Error, EOFError, ValueError) as exc:
        raise HTTPException(422, "Cần tệp WAV mono PCM 16 bit, 16 kHz. Hãy dùng trang Đóng góp dữ liệu.") from exc
    try:
        return check_signal(samples.astype(np.float32) / 32768)
    except AudioInputError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/collect")
async def collect(
    file: UploadFile = File(...),
    age: str | None = Form(None),
    age_group: str | None = Form(None),
    gender: str = Form(""),
    locale: str = Form("vi"),
    device: str = Form("unknown"),
    environment: str = Form("unknown"),
    speaker_id: str = Form(""),
    sentence: str = Form(""),
    consent: str = Form("false"),
):
    """Thu thập dữ liệu private: lưu audio + metadata vào data/raw/private (đưa vào pipeline bằng scripts/02_ingest_private.py)."""
    if consent.lower() not in ("true", "1", "yes", "on"):
        raise HTTPException(400, "Cần đồng ý chia sẻ dữ liệu (consent)")
    group = (age_group or "").strip()
    raw = (age or "").strip()
    if raw:
        try:
            years = int(raw)
        except ValueError as exc:
            raise HTTPException(400, "Tuổi phải là số nguyên.") from exc
        if not 5 <= years <= 100:
            raise HTTPException(400, "Hãy nhập tuổi trong khoảng 5–100.")
        if group and group != age_years_to_group(years):
            raise HTTPException(400, "Tuổi và nhóm tuổi không khớp. Hãy kiểm tra lại.")
        group = age_years_to_group(years)
    if group not in AGE_GROUPS:
        raise HTTPException(400, "Hãy nhập tuổi hoặc chọn một nhóm tuổi hợp lệ.")
    blob = await _read_upload(file)
    warnings = await run_in_threadpool(validate_contribution, blob)
    PRIVATE_RAW_DIR.mkdir(parents=True, exist_ok=True)
    cid = datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]
    ext = ".wav"  # frontend luôn gửi WAV PCM 16 kHz sau decodeToWav
    (PRIVATE_RAW_DIR / f"{cid}{ext}").write_bytes(blob)
    meta = {
        "clip_id": cid, "recorded_at": datetime.now().isoformat(timespec="seconds"), "age": age, "age_group": group,
        "gender": gender, "locale": locale, "device": device, "environment": environment,
        "speaker_id": speaker_id.strip() or f"anon_{uuid.uuid4().hex[:12]}", "sentence": sentence, "consent": True,
        "quality_warnings": warnings,
    }
    (PRIVATE_RAW_DIR / f"{cid}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    con = db()
    con.execute("INSERT INTO contributions VALUES (?,?,?,?,?,?,?,?)", (cid, meta["recorded_at"], group, gender, locale, device, environment, f"{cid}{ext}"))
    con.commit(); con.close()
    return {"ok": True, "clip_id": cid, "age_group": group, "warnings": warnings}


@app.get("/api/collect/stats")
def collect_stats():
    con = db()
    rows = con.execute("SELECT age_group, COUNT(*) FROM contributions GROUP BY age_group").fetchall()
    con.close()
    return {"total": sum(r[1] for r in rows), "by_group": {g: 0 for g in AGE_GROUPS} | {r[0]: r[1] for r in rows}}


# ----------------------------------------------------------------------------- UI
FRONTEND = APP_DIR / "frontend"
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")


@app.get("/")
def index():
    return FileResponse(FRONTEND / "index.html")


@app.get("/collect")
def collect_page():
    return FileResponse(FRONTEND / "collect.html")


@app.get("/call", include_in_schema=False)
def call_page():
    return FileResponse(FRONTEND / "call.html")


@app.exception_handler(404)
async def not_found(_, __):
    return JSONResponse({"detail": "Not found"}, status_code=404)
