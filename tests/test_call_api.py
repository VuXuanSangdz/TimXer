"""Run with python -m pytest tests. Install speech models for the real offline round trip."""
from io import BytesIO

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.backend import main, speech
from src.common.constants import AGE_GROUPS


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    folder = tmp_path_factory.mktemp("calls")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(main, "DB_PATH", folder / "test.db")
        patch.setattr(main, "PRIVATE_RAW_DIR", folder / "private")
        with TestClient(main.app) as session:
            yield session
            assert session.get("/api/history").json() == []
            assert not main.PRIVATE_RAW_DIR.exists()


def age(values, warnings=()):
    return {"probs": dict(zip(AGE_GROUPS, values)), "warnings": list(warnings)}


def test_standalone_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    for name in ["calls", "stt", "tts", "personalize", "intent", "uncertainty"]:
        assert "post" in paths["/api/" + name]
    assert "audio/wav" in paths["/api/tts"]["post"]["responses"]["200"]["content"]
    assert client.get("/call").status_code == 200


@pytest.mark.parametrize(("text", "expected"), [
    ("Mạng Wi-Fi nhà tôi không vào được", "wifi"),
    ("MẠNG QUAI PHAI NHÀ TÔI KHÔNG VÀO ĐƯỢC", "wifi"),
    ("Tôi muốn lắp mạng cho gia đình", "internet_plan"),
    ("dang ky goi 5g", "mobile_data"),
    ("Mình cần tra cứu hóa đơn tháng này", "billing"),
    ("Tôi muốn khiếu nại hóa đơn", "complaint"),
    ("Cho gặp nhân viên hỗ trợ wifi", "agent"),
    ("dịch vụ quá tệ", "complaint"),
    ("Thời tiết hôm nay thế nào?", "unknown"),
    ("Tôi muốn ăn phở", "unknown"),
])
def test_intent(client, text, expected):
    result = client.post("/api/intent", json={"text": text})
    assert result.json()["intent"] == expected


def test_dialogue(client):
    def step(state, text, intent):
        result = client.post("/api/calls", json={"text": text, "state": state}).json()
        assert result["intent"] == intent
        assert result["reply"]
        return result["next_state"]

    assert client.post("/api/calls", json={"action": "start"}).json()["next_state"] == "open"
    state = step("open", "Mạng Wi-Fi chậm", "wifi")
    assert step(state, "Tôi chưa hiểu câu hỏi", "clarify") == state
    assert step(state, "Có gói 5G nào không?", "mobile_data") == "open"
    state = step(state, "Có", "power_on")
    state = step(state, "Không", "signal_ok")
    state = step(state, "Đã vào được", "resolved")
    assert state == "open"
    assert step("power", "Không sáng", "power_off") == "power"
    assert step("power", "Tôi đã kiểm tra rồi, đèn nguồn màu xanh trên bộ phát mạng vẫn đang sáng bình thường", "power_on") == "signal"
    assert step("power", "Đèn nguồn vẫn sáng nhưng tôi không vào mạng được", "power_on") == "signal"
    assert step("power", "Tôi vừa kiểm tra và thấy đèn nguồn của bộ phát không còn sáng", "power_off") == "power"
    assert step("signal", "Tôi đã nhìn kỹ rồi, không thấy đèn nào nhấp nháy màu đỏ cả", "signal_ok") == "retry"
    assert step("retry", "Tôi đã thử khởi động lại rồi nhưng vẫn chưa vào được mạng", "still_offline") == "open"
    assert step("signal", "Có đèn đỏ", "signal_red") == "handoff"
    assert step("handoff", "Có", "agent") == "open"
    assert step("usage", "Tôi họp trực tuyến", "heavy_use") == "open"
    assert client.post("/api/calls", json={"action": "end"}).json()["next_state"] == "ended"
    for bad in [{"state": "ended", "text": "alo"}, {}, {"text": "  "}, {"state": "invalid", "text": "alo"}]:
        assert client.post("/api/calls", json=bad).status_code == 422


def test_gate_and_user_preference(client):
    confident = age([.02, .02, .1, .15, .71])
    assert client.post("/api/uncertainty", json=confident).json()["use_age"]
    for unclear in [age([.2, .2, .2, .2, .2]), age([0, .6, .4, 0, 0]),
                    age([0, .1, .1, .8, 0], ["Tín hiệu yếu"])]:
        result = client.post("/api/uncertainty", json=unclear).json()
        assert not result["use_age"] and result["reasons"]
        standard = client.post("/api/personalize", json={"intent": "wifi", "age": unclear}).json()
        assert standard["style"] == "standard" and standard["source"] == "default"
    auto = client.post("/api/personalize", json={"intent": "wifi", "age": confident}).json()
    assert auto["source"] == "age_hint" and auto["style"] == "guided"
    direct = client.post("/api/personalize", json={"intent": "wifi", "style": "brief", "age": confident}).json()
    assert direct["source"] == "preference" and direct["style"] == "brief"
    assert direct["speed"] > auto["speed"] and len(direct["reply"]) < len(auto["reply"])
    default = client.post("/api/calls", json={"text": "wifi"}).json()
    assert default["style"] == "standard" and default["uncertainty"]["group"] is None
    for bad in [age([1]), age([1, 1, 0, 0, 0]), age([-.1, .2, .3, .3, .3]), {"probs": {"age": 1}}]:
        assert client.post("/api/uncertainty", json=bad).status_code == 422


def test_short_mic_reply_only_for_transcription(client, monkeypatch):
    monkeypatch.setattr(speech, "transcribe", lambda samples: "Có")
    signal = np.zeros(16000)
    signal[3200:6400] = .08 * np.sin(np.arange(3200) * .2)
    files = {"file": ("short.wav", speech.wav(signal, 16000))}
    data = {"source": "mic", "analyze_age": True}
    result = client.post("/api/stt", files=files, data=data).json()
    assert result["text"] == "Có" and result["age"] is None
    assert client.post("/api/stt", files=files).status_code == 422
    silent = {"file": ("quiet.wav", speech.wav(np.zeros(16000), 16000))}
    assert client.post("/api/stt", files=silent, data=data).status_code == 422


def test_bad_audio_and_text(client, monkeypatch, tmp_path):
    for text in ["  ", "!", "a" * 501]:
        assert client.post("/api/tts", json={"text": text}).status_code == 422
    assert client.post("/api/tts", json={"text": "Xin chào", "speed": 9}).status_code == 422
    for blob, status in [(b"", 400), (b"broken", 422), (bytes(8 * 1024 * 1024 + 1), 413),
                         (speech.wav(np.zeros(16000), 16000), 422),
                         (speech.wav(np.zeros(21 * 16000), 16000), 422)]:
        response = client.post("/api/stt", files={"file": ("bad.wav", blob)})
        assert response.status_code == status
    monkeypatch.setattr(speech, "MODEL_ROOT", tmp_path)
    speech._synthesizer.cache_clear()
    assert client.post("/api/tts", json={"text": "Xin chào"}).status_code == 503
    assert client.post("/api/calls", json={"text": "Tôi muốn hỏi gói cước Internet"}).status_code == 200


@pytest.mark.skipif(not all(speech.present(k) for k in ["stt", "tts"]), reason="Run python app/setup_speech.py")
def test_local_speech_round_trip(client):
    # No microphone, real speech models and real age inference. Not a benchmark.
    audio = client.post("/api/tts", json={"text": "Xin chào, tôi muốn tra cứu hóa đơn tiền cước tháng này."})
    assert audio.status_code == 200 and audio.headers["content-type"] == "audio/wav"
    signal, sr = sf.read(BytesIO(audio.content))
    assert sr == 22050 and len(signal) > sr and np.std(signal) > .005
    files = {"file": ("example.wav", audio.content, "audio/wav")}
    assert client.post("/api/stt", files=files).json()["age"] is None
    decoded = client.post("/api/stt", files=files, data={"analyze_age": True}).json()
    assert decoded["text"] and sum(decoded["age"]["probs"].values()) == pytest.approx(1)
    turn = client.post("/api/calls", json={"text": decoded["text"], "age": decoded["age"]}).json()
    assert turn["intent"] == "billing"
    assert "hóa đơn" in turn["reply"]
