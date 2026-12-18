# Copyright (c) 2026, Black Sesame Technologies Inc.
# SPDX-License-Identifier: MIT
"""MapTRv2 demo (PyBSNN, on board; supports INT8/INT16/UINT8 DWH & WHD inputs)."""
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
from pybsnn import BSNNLite

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.normpath(os.path.join(BASE_DIR, "../.."))
sys.path.insert(0, os.path.join(REPO_ROOT, "runtime/common"))
sys.path.insert(0, BASE_DIR)

from pybsnn_paths import get_platform, resolve_model_dir, resolve_prebuild_asset  # noqa: E402
import maptrv2_backbone_process as proc  # noqa: E402

VARIANT = "maptrv2_backbone"
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def pack_input_for_meta(bgr: np.ndarray, meta_path: str) -> np.ndarray:
    meta = json.load(open(meta_path, encoding="utf-8"))
    t0 = meta["in_tensors"]["tensor_0"]
    dtype = t0.get("dtype", "INT8").upper()
    dorder = t0.get("dorder", "WHD").upper()
    size = t0["Dim"]["size"]
    pitch = t0["Dim"].get("pitch", size)
    sc = t0.get("dequant_scale", [1.0])
    scale = float(sc[0]) if isinstance(sc, list) and sc else float(sc or 1.0)

    if dorder == "DWH" or size[0] == 3:
        w, h, p0 = int(size[1]), int(size[2]), max(int(pitch[0]), 3)
        rgb = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
        if dtype == "UINT8":
            out = np.zeros((h, w, p0), dtype=np.uint8)
            out[:, :, :3] = rgb
            return np.ascontiguousarray(out).view(np.uint8)
        norm = (rgb.astype(np.float32) - MEAN) / STD
        lo, hi, npdt = (-32768, 32767, np.int16) if "16" in dtype else (-128, 127, np.int8)
        q = np.clip(np.floor(norm / scale + 0.5), lo, hi).astype(npdt)
        out = np.zeros((h, w, p0), dtype=npdt)
        out[:, :, :3] = q
        return np.ascontiguousarray(out).view(np.uint8)

    w, h = int(size[0]), int(size[1])
    rgb = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
    chw = rgb.transpose(2, 0, 1)
    if dtype == "UINT8":
        return np.ascontiguousarray(chw, dtype=np.uint8)
    norm = (chw.astype(np.float32) - MEAN[:, None, None]) / STD[:, None, None]
    lo, hi, npdt = (-32768, 32767, np.int16) if "16" in dtype else (-128, 127, np.int8)
    return np.ascontiguousarray(np.clip(np.floor(norm / scale + 0.5), lo, hi).astype(npdt)).view(np.uint8)


def main() -> int:
    model_dir = resolve_model_dir(BASE_DIR, VARIANT)
    metas = glob.glob(os.path.join(model_dir, "*.meta"))
    if not metas:
        print(f"Error: no {VARIANT} model package for platform '{get_platform()}' ({model_dir})")
        return 1
    image_path = sys.argv[1] if len(sys.argv) > 1 else resolve_prebuild_asset(BASE_DIR, "test.jpg")
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        print(f"Error: could not read image {image_path}")
        return 1

    print("Running MapTRv2 Demo...")
    model = BSNNLite(model_dir)
    x = pack_input_for_meta(img, metas[0])
    model.inference([x])  # warmup
    t0 = time.perf_counter()
    outputs = model.inference([x])
    infer_ms = (time.perf_counter() - t0) * 1000
    print(f"-> bsnn model inference time : {infer_ms:.3f} ms")

    results = proc.postprocess(outputs)
    for k, o in enumerate(results):
        flat = np.asarray(o).reshape(-1)
        print(f"-> output {k}: shape {np.asarray(o).shape}, argmax {int(flat.argmax())} ({flat.max():.4f})")
    np.save("pybsnn_output.npy", np.asarray(outputs[0], dtype=np.float32).reshape(-1))
    print("Saved output 0 to pybsnn_output.npy")
    print("Test Passed: Predictions generated successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
