"""Attach the trained ensemble to the frozen TimeXer ONNX graph. No runtime downloads."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "app/model"
sys.path.insert(0, str(ROOT))
from src.models.voice_features import download


def build(base: Path, head: Path, out: Path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(base)
    graph = model.graph
    pooled = next(node.output[0] for node in graph.node if node.name == "/head/Concat")
    graph.input.append(helper.make_tensor_value_info("voice", TensorProto.FLOAT, ["batch", 192]))
    graph.node.append(helper.make_node("Concat", [pooled, "prosody", "voice"], ["v2_input"], axis=1))
    with np.load(head) as arrays:
        weights = [arrays[k] for k in ("w", "b", "v", "c")]
        temp = float(arrays["temperature"])
    if not np.isfinite(temp) or not .49 < temp < 3.01 or not all(np.isfinite(w).all() for w in weights):
        raise ValueError("Invalid head")
    if [w.shape for w in weights] != [(3,499,192), (3,192), (3,192,5), (3,5)]:
        raise ValueError("Unexpected classifier layout")
    outputs = []
    for i, params in enumerate(zip(*weights)):
        prefix = f"v2_{i}_"
        for key, matrix in zip("wbvc", params):
            graph.initializer.append(numpy_helper.from_array(matrix, name=prefix + key))
        graph.node.extend([
            helper.make_node("Gemm", ["v2_input", prefix + "w", prefix + "b"], [prefix + "hidden"]),
            helper.make_node("Relu", [prefix + "hidden"], [prefix + "relu"]),
            helper.make_node("Gemm", [prefix + "relu", prefix + "v", prefix + "c"], [prefix + "logits"]),
        ])
        outputs.append(prefix + "logits")
    graph.initializer.append(numpy_helper.from_array(np.float32(temp), name="v2_temperature"))
    graph.node.extend([
        helper.make_node("Mean", outputs, ["v2_mean"]),
        helper.make_node("Div", ["v2_mean", "v2_temperature"], ["age_logits"]),
    ])
    # Keep the original logits as a second output to compare on the exact same forward pass.
    graph.output.insert(0, helper.make_tensor_value_info("age_logits", TensorProto.FLOAT, ["batch", 5]))
    helper.set_model_props(model, {"head_sha256": sha256(head.read_bytes()).hexdigest()})
    onnx.checker.check_model(model)
    tmp = out.with_suffix(".tmp")
    onnx.save(model, tmp)
    tmp.replace(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=MODEL)
    parser.add_argument("--v3", action="store_true", help="Also install WeSpeaker to try the V3 experiment")
    args = parser.parse_args()
    folder = args.directory
    report = folder / "age_v3_comparison.json"
    if args.v3 or (report.is_file() and json.loads(report.read_text(encoding="utf8"))["promote"]):
        download(folder / "resnet34.onnx", resnet=True)
    download(folder / "campplus.onnx")
    build(MODEL / "timexer_dinov3.onnx", folder / "age_head_v2.npz", folder / "timexer_age_v2.onnx")
    print("TimeXer-DINOv3 + CAM++ ready. Restart the local server.")


if __name__ == "__main__":
    main()
