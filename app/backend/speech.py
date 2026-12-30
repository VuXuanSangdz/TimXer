"""Local Vietnamese speech. Model files are installed once with app/setup_speech.py."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import re
import unicodedata

import numpy as np
import soundfile as sf

from app.backend.inference import AudioInputError, check_signal
from src.common.constants import SAMPLE_RATE

MODEL_ROOT = Path(__file__).resolve().parents[1] / "model" / "speech"
MAX_SECONDS = 20
STT = ("encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx", "tokens.txt")
TTS = ("vi_VN-vais1000-medium.onnx", "tokens.txt", "espeak-ng-data/vi_dict")


class SpeechUnavailable(RuntimeError):
    pass


def present(kind):
    files = STT if kind == "stt" else TTS
    return all((MODEL_ROOT / kind / name).is_file() for name in files)


def _runtime(kind):
    if not present(kind):
        raise SpeechUnavailable("Thiếu mô hình tiếng Việt. Chạy python app/setup_speech.py rồi thử lại.")
    try:
        import sherpa_onnx
    except (ImportError, OSError) as exc:
        raise SpeechUnavailable("Thiếu thư viện âm thanh. Cài lại app/requirements-render.txt.") from exc
    return sherpa_onnx


def decode(blob: bytes, *, short_reply: bool = False) -> tuple[np.ndarray, list[str]]:
    """Limit decoded duration and channels before allocating the full waveform."""
    try:
        with sf.SoundFile(BytesIO(blob)) as f:
            sr = f.samplerate
            if f.channels > 2 or not 8_000 <= sr <= 96_000:
                raise AudioInputError("Hãy dùng âm thanh mono hoặc stereo từ 8 đến 96 kHz.")
            if len(f) > MAX_SECONDS * sr:
                raise AudioInputError(f"Mỗi lượt nói tối đa {MAX_SECONDS} giây.")
            pcm = f.read(MAX_SECONDS * sr + 1, dtype="float32", always_2d=True).mean(axis=1)
    except (sf.LibsndfileError, RuntimeError) as exc:
        raise AudioInputError("Không đọc được tệp. Hãy thử WAV, MP3 hoặc FLAC.") from exc
    if len(pcm) > MAX_SECONDS * sr:
        raise AudioInputError(f"Mỗi lượt nói tối đa {MAX_SECONDS} giây.")
    if sr != SAMPLE_RATE:
        import soxr
        pcm = soxr.resample(pcm, sr, SAMPLE_RATE)
    return pcm, check_signal(pcm, short_reply=short_reply)


def wav(samples, rate):
    buffer = BytesIO()
    sf.write(buffer, samples, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


@lru_cache(maxsize=1)
def _recognizer():
    runtime = _runtime("stt")
    encoder, decoder, joiner, tokens = [str(MODEL_ROOT / "stt" / name) for name in STT]
    return runtime.OfflineRecognizer.from_transducer(
        encoder=encoder, decoder=decoder, joiner=joiner, tokens=tokens,
        num_threads=2, sample_rate=SAMPLE_RATE, provider="cpu",
    )


def transcribe(samples):
    recognizer = _recognizer()
    stream = recognizer.create_stream()
    stream.accept_waveform(SAMPLE_RATE, samples)
    recognizer.decode_stream(stream)
    text = " ".join(stream.result.text.split()).capitalize()
    text = re.sub(r"\b(wi fi|wifi|quai phai|qua phài|quai phây|oai phai)\b", "Wi-Fi", text, flags=re.I)
    text = re.sub(r"\b(bốn|4) (gi|g|ghi|di)\b", "4G", text, flags=re.I)
    text = re.sub(r"\b(năm|5) (gi|g|ghi|di)\b", "5G", text, flags=re.I)
    if not text:
        raise AudioInputError("Chưa nhận ra lời nói. Hãy nói rõ hơn hoặc nhập yêu cầu bằng chữ.")
    return text


@lru_cache(maxsize=1)
def _synthesizer():
    runtime = _runtime("tts")
    model, tokens, dictionary = [str(MODEL_ROOT / "tts" / name) for name in TTS]
    config = runtime.OfflineTtsConfig(
        model=runtime.OfflineTtsModelConfig(
            vits=runtime.OfflineTtsVitsModelConfig(model=model, tokens=tokens, data_dir=str(Path(dictionary).parent)),
            num_threads=2, provider="cpu"),
        max_num_sentences=1,
    )
    if not config.validate():
        raise SpeechUnavailable("Không khởi tạo được giọng đọc tiếng Việt. Kiểm tra bộ mô hình.")
    return runtime.OfflineTts(config)


def synthesize(text, speed):
    text = unicodedata.normalize("NFC", text).lower()
    # Spell out telecom terms that are absent from the Vietnamese lexicon.
    for pattern, spoken in (
        (r"wi[\s-]?fi", "quai phai"), (r"4g", "bốn giê"), (r"5g", "năm giê"),
        (r"internet", "in tơ nét"), (r"modem", "mô đem"), (r"los", "lờ ô ét"),
        (r"data", "dữ liệu"), (r"timexer", "tai mơ ích sơ"), (r"power", "pao ơ"),
    ):
        text = re.sub(r"\b" + pattern + r"\b", spoken, text)
    if not any(c.isalnum() for c in text):
        raise AudioInputError("Hãy nhập câu cần đọc bằng tiếng Việt.")
    audio = _synthesizer().generate(text, sid=0, speed=speed)
    samples = np.asarray(audio.samples, dtype=np.float32)
    if not samples.size or not np.isfinite(samples).all() or np.abs(samples).max() < 0.001:
        raise AudioInputError("Không tạo được giọng đọc cho văn bản này.")
    return wav(samples, audio.sample_rate)
