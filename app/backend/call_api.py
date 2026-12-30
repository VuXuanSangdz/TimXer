"""Six independent HTTP endpoints. The client holds dialogue state between turns."""
import logging
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from app.backend import speech, support
from app.backend.inference import AudioInputError
from src.common.constants import SAMPLE_RATE

router = APIRouter(prefix="/api", tags=["Tổng đài mô phỏng"])
NO_STORE = {"Cache-Control": "private, no-store"}
AUDIO_LIMIT = 8 * 1024 * 1024


class Transcript(BaseModel):
    text: str
    language: Literal["vi"]
    duration_s: float
    warnings: list[str]
    age: support.AgeScores | None


class Intent(BaseModel):
    intent: support.Topic
    label: str
    method: Literal["context", "keyword", "tfidf", "fallback"]
    similarity: float | None


class Assessment(BaseModel):
    use_age: bool
    group: str | None
    score: float | None
    margin: float | None
    min_score: float
    min_margin: float
    reasons: list[str]


class Reply(BaseModel):
    reply: str
    speed: float
    next_state: support.State


class Advice(Reply):
    style: Literal["standard", "guided", "brief"]
    source: Literal["preference", "default", "age_hint"]
    uncertainty: Assessment


class Turn(Advice, Intent):
    action: Literal["turn"]


class CallBoundary(Reply):
    action: Literal["start", "end"]


@router.post("/calls", response_model=Turn | CallBoundary, summary="Bắt đầu, trao đổi hoặc kết thúc cuộc gọi mô phỏng")
def calls(payload: support.CallInput, response: Response):
    """Gửi next_state của lượt trước vào state. Không gọi điện, không truy cập tài khoản."""
    response.headers.update(NO_STORE)
    return support.call(payload)


@router.post("/intent", response_model=Intent, summary="Nhận diện yêu cầu tiếng Việt có xét ngữ cảnh")
def intent(payload: support.IntentInput):
    return support.identify(payload.text, payload.state)


@router.post("/uncertainty", response_model=Assessment, summary="Kiểm tra điểm nhóm tuổi trước khi dùng làm gợi ý")
def uncertainty(payload: support.AgeScores):
    """Ngưỡng minh họa trên điểm softmax. Không dùng để xác minh tuổi."""
    return support.uncertainty(payload)


@router.post("/personalize", response_model=Advice, summary="Soạn lời tư vấn và chọn tốc độ đọc")
def personalize(payload: support.PersonalizeInput):
    return support.personalize(payload)


def _listen(blob, analyze_age, source, predictor):
    samples, warnings = speech.decode(blob, short_reply=source == "mic")
    text = speech.transcribe(samples)
    age = None
    # A one-word mic reply is useful to STT, but too little evidence for age.
    if analyze_age and (source != "mic" or len(samples) >= 1.5 * SAMPLE_RATE):
        try:
            # No /api/predict history entry for a call. Never store the waveform.
            prediction = predictor.predict(speech.wav(samples, SAMPLE_RATE), source_mic=source == "mic")
            age = {"probs": prediction["probs"], "warnings": prediction["warnings"]}
        except AudioInputError as exc:
            warnings.append(str(exc))
    return {"text": text, "language": "vi", "duration_s": round(len(samples) / SAMPLE_RATE, 2),
            "warnings": warnings, "age": age}


async def _run_audio(request, fn, *args):
    try:
        async with request.app.state.inference_slot:
            return await run_in_threadpool(fn, *args)
    except AudioInputError as exc:
        raise HTTPException(422, str(exc)) from exc
    except speech.SpeechUnavailable as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        logging.exception("Speech processing failed")
        raise HTTPException(500, "Lỗi xử lý giọng nói. Bạn vẫn có thể dùng văn bản.") from exc


@router.post("/stt", response_model=Transcript, summary="Chép lời nói tiếng Việt từ tệp âm thanh")
async def stt(request: Request, response: Response, file: UploadFile = File(...),
              analyze_age: bool = Form(False), source: Literal["mic", "upload"] = Form("upload")):
    """0,8–20 giây, tối đa 8 MiB. Bật analyze_age khi cần thêm điểm từ TimeXer."""
    response.headers.update(NO_STORE)
    blob = await file.read(AUDIO_LIMIT + 1)
    if not blob:
        raise HTTPException(400, "Tệp rỗng.")
    if len(blob) > AUDIO_LIMIT:
        raise HTTPException(413, "Tệp vượt quá 8 MB.")
    return await _run_audio(request, _listen, blob, analyze_age, source, request.app.state.age_model)


@router.post("/tts", summary="Đọc văn bản tiếng Việt thành tệp WAV",
             response_class=Response,
             responses={200: {"content": {"audio/wav": {"schema": {"type": "string", "format": "binary"}}}}})
async def tts(request: Request, payload: support.SpeechInput):
    """Tối đa 500 ký tự, tốc độ từ 0,8 đến 1,25. Trả về WAV PCM 16 bit."""
    audio = await _run_audio(request, speech.synthesize, payload.text, payload.speed)
    return Response(content=audio, media_type="audio/wav", headers=NO_STORE)
