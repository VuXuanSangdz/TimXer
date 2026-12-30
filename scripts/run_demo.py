"""Start the local ONNX demo and open a browser once the server is ready."""
from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

import numpy as np
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.backend.main import app  # noqa: E402
from src.common.constants import SAMPLE_RATE  # noqa: E402
from src.data.audio_processing import process_samples  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--call", action="store_true", help="Open the simulated call center")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--age-model", choices=("auto", "v2", "v3"), help="Override the default age model")
    args = parser.parse_args()
    if args.age_model:
        os.environ["TIMEXER_AGE_VERSION"] = args.age_model
    host = "127.0.0.1"
    with socket.socket() as sock:
        sock.bind((host, args.port))
        port = sock.getsockname()[1]
        url = f"http://{host}:{port}/" + ("call" if args.call else "")
        print("Đang khởi tạo thư viện âm thanh. Lần đầu có thể mất hơn một phút.", flush=True)
        # Compile and cache signal-processing kernels without recording or storing any speech.
        t = np.arange(SAMPLE_RATE * 2) / SAMPLE_RATE
        signal = (0.2 * np.sin(2 * np.pi * (140 * t + 12 * t**2))).astype(np.float32)
        process_samples(signal, SAMPLE_RATE)
        server = uvicorn.Server(uvicorn.Config(app, host=host, port=port))

        def open_when_ready():
            while not server.started and not server.should_exit:
                time.sleep(0.1)
            if server.started:
                print(f"TimeXer đã sẵn sàng tại {url}   •   Nhấn Ctrl+C để dừng.", flush=True)
                if not args.no_browser:
                    webbrowser.open(url)

        threading.Thread(target=open_when_ready, daemon=True).start()
        server.run(sockets=[sock])


if __name__ == "__main__":
    main()
