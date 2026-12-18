# Copyright (c) 2026, Black Sesame Technologies Inc.
#
# SPDX-License-Identifier: MIT
"""MapTRv2 pre/post-processing: the single source of truth.

Used by pybsnn_demo.py, the evaluator and the pipeline's make_inputs.py.
runtime/cpp/src/model_process.cpp must reproduce preprocess() byte for byte.
"""
import cv2
import numpy as np

# Input geometry of the image stage (W, H); normalization is applied inside the compiled model.
INPUT_W, INPUT_H = 800, 480
MEAN = np.array([0, 0, 0], dtype=np.float32)    # per channel, target_image_format order
SCALE = np.array([1, 1, 1], dtype=np.float32)


def preprocess(bgr: np.ndarray) -> np.ndarray:
    """OpenCV BGR HWC uint8 -> uint8 CHW, exactly what the board consumes.

    Plain resize to the model input; the channel order follows target_image_format in the
    conversion YAML.
    """
    resized = cv2.resize(bgr, (INPUT_W, INPUT_H), interpolation=cv2.INTER_LINEAR)
    rgb = resized[:, :, ::-1]
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.uint8)


def to_float_input(chw: np.ndarray) -> np.ndarray:
    """uint8 CHW -> float32 NCHW, the normalization the compiled model applies internally.

    Feed this to the float ONNX and to quant_model.onnx on the PC.
    """
    x = (chw.astype(np.float32) - MEAN[:, None, None]) * SCALE[:, None, None]
    return x[None]


def postprocess(outputs):
    """Return the raw output tensors (list of float32 arrays from PyBSNN).

    Camera geometry, view transformation and 3D decoding are not part of this sample.
    """
    return [np.asarray(o) for o in outputs]
