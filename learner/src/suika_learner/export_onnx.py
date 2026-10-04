"""Exports a trained PolicyValueNet checkpoint (.pt) to a single self-contained ONNX file.

The exported graph takes `observation` (`[B, observation_size]` float32) and returns
`logits` (`[B, columns]` float32) and `value` (`[B]` float32), ready for `onnxruntime-web`
(WebGPU / WASM) inside the browser overlay with zero backend server.
Usage: cd learner; uv run suika-export-onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from suika_learner.env_pool import REPO_ROOT
from suika_learner.log import Log
from suika_learner.model import PolicyValueNet, load_network

SOURCE = "export-onnx"
DEFAULT_MODEL = REPO_ROOT / ".cache" / "runs" / "afterstate-w256-001" / "best.pt"
DEFAULT_OUTPUT = REPO_ROOT / ".cache" / "models" / "suika-model.onnx"
OPSET_VERSION = 17


def _sample_observation(network: PolicyValueNet, batch: int) -> np.ndarray:
    layout = network.layout
    obs = np.zeros((batch, layout.observation_size), dtype=np.float32)
    for b in range(batch):
        for slot in range(min(12, layout.max_fruits)):
            obs[b, slot * 3] = float((slot + b) % 6 + 1)
            obs[b, slot * 3 + 1] = 0.05 + (slot % 5) * 0.045
            obs[b, slot * 3 + 2] = 0.39 - (slot // 5) * 0.035
        tail = layout.max_fruits * layout.fruit_fields
        obs[b, tail] = float((b % 5) + 1)
        obs[b, tail + 1] = float(((b + 1) % 5) + 1)
        obs[b, tail + 2 : tail + 2 + layout.bag_types] = 2.0
    return obs


def export_model(model_path: Path, output_path: Path, log: Log | None = None) -> dict:
    """Exports `model_path` to a single self-contained ONNX file and verifies ORT parity."""
    network = load_network(model_path, torch.device("cpu")).eval()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.from_numpy(_sample_observation(network, batch=2))

    # Use legacy TorchScript ONNX exporter for clean single-file graph with opset 17 & dynamic B.
    torch.onnx.export(
        network,
        (dummy,),
        str(output_path),
        input_names=["observation"],
        output_names=["logits", "value"],
        dynamic_axes={
            "observation": {0: "batch"},
            "logits": {0: "batch"},
            "value": {0: "batch"},
        },
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        dynamo=False,
    )

    # Ensure all weights are embedded inside the single .onnx file (no external .data sidecar).
    proto = onnx.load(str(output_path), load_external_data=True)
    onnx.save_model(proto, str(output_path), save_as_external_data=False)
    sidecar = Path(f"{output_path}.data")
    if sidecar.exists():
        sidecar.unlink()

    # Verify numerical parity against PyTorch for both B=1 and B=8.
    session = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    max_logit_err = 0.0
    max_value_err = 0.0
    for batch in (1, 8):
        sample = _sample_observation(network, batch=batch)
        with torch.no_grad():
            pt_logits, pt_val = network(torch.from_numpy(sample))
        ort_logits, ort_val = session.run(None, {"observation": sample})
        max_logit_err = max(max_logit_err, float(np.abs(pt_logits.numpy() - ort_logits).max()))
        max_value_err = max(max_value_err, float(np.abs(pt_val.numpy() - ort_val).max()))

    size_mb = output_path.stat().st_size / (1024 * 1024)
    report = {
        "output": str(output_path),
        "sizeMB": round(size_mb, 2),
        "maxLogitErr": max_logit_err,
        "maxValueErr": max_value_err,
    }
    if log is not None:
        log.info(
            SOURCE,
            f"exported {output_path.name} ({size_mb:.2f} MB); "
            f"parity maxLogitErr={max_logit_err:.2e}, maxValueErr={max_value_err:.2e}",
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    export_model(args.model, args.output, Log())


if __name__ == "__main__":
    main()
