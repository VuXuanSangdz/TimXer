"""Black-box checks for the public V2 + Vietnamese speech image. Uses only Python's stdlib."""
import argparse
import json
import math
import time
import urllib.error
import urllib.request


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def smoke(base):
    def request(path, body=None, content_type="application/json"):
        req = urllib.request.Request(base + path, data=body, headers={"Content-Type": content_type})
        with urllib.request.urlopen(req, timeout=120) as response:
            require(response.status == 200, f"{path} returned {response.status}")
            return response.read()

    for attempt in range(60):
        try:
            health = json.loads(request("/api/health"))
            if health["model_loaded"]:
                break
        except (urllib.error.URLError, ConnectionError):
            pass
        time.sleep(2)
    else:
        raise RuntimeError("Container did not become ready within 120 seconds")
    require(health["backend"] == "onnxruntime" and all(health["speech_files"][k] for k in ("stt", "tts")),
            "Missing ONNX or speech files")
    model = json.loads(request("/api/model"))
    require(model["run_name"].endswith(" v2") and model["model_file"] == "timexer_age_v2.onnx",
            "Unexpected deployed model")
    groups = ["<18", "18-29", "30-49", "50-64", "65+"]
    require(model["age_groups"] == groups, "Age labels changed")
    require(b"call.js" in request("/call"), "Call interface missing")
    message = {"text": "Xin chào, tôi muốn tra cứu hóa đơn tiền cước tháng này."}
    wav = request("/api/tts", json.dumps(message).encode())
    require(wav.startswith(b"RIFF") and len(wav) > 32000, "Invalid speech audio")
    boundary = "timexer-container-audio"
    form = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="sample.wav"\r\n'
            'Content-Type: audio/wav\r\n\r\n').encode() + wav + f"\r\n--{boundary}--\r\n".encode()
    media = "multipart/form-data; boundary=" + boundary
    result = json.loads(request("/api/predict", form, media))
    scores = result["probs"]
    require(set(scores) == set(groups) and all(0 <= p <= 1 for p in scores.values())
            and math.isclose(sum(scores.values()), 1, abs_tol=1e-5)
            and max(scores, key=scores.get) == result["pred_group"], "Invalid prediction")
    transcript = json.loads(request("/api/stt", form, media))
    require(transcript["text"].strip(), "Empty transcript")
    reply = json.loads(request("/api/calls", json.dumps({"text": transcript["text"]}).encode()))
    require(reply["intent"] == "billing" and reply["reply"], "Call flow failed")
    print("PASS", model["run_name"], "health + UI + TTS + age + STT + billing", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("url", nargs="?", default="http://127.0.0.1:7860")
    smoke(cli.parse_args().url.rstrip("/"))
