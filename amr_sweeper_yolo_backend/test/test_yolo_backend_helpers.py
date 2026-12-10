# Copyright 2026 O-Robotics
# SPDX-License-Identifier: Apache-2.0
"""Deterministic unit tests for yolo_backend_node helpers and first-frame debug gating."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_YOLO_PATH = Path(__file__).resolve().parents[1] / "scripts" / "yolo_backend_node.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_yolo_helpers():
    yolo = _load("yolo_backend_node", _YOLO_PATH)
    assert yolo.resolve_half_precision(True, "cuda:0") is True
    assert yolo.resolve_half_precision(True, "cpu") is False
    assert yolo.resolve_half_precision(False, "cuda:0") is False

    assert yolo.validate_queue_depth(1) == 1
    with pytest.raises(ValueError):
        yolo.validate_queue_depth(0)

    img = np.zeros((8, 8, 3), dtype=np.uint8)
    assert yolo.convert_color_if_needed(img, "rgb8", "rgb8") is img
    assert yolo.convert_color_if_needed(img, "BGR8", "bgr8") is img


def test_debug_gating_first_frame_after_subscribe_arrives_immediately(monkeypatch):
    yolo = _load("yolo_backend_node", _YOLO_PATH)
    monkeypatch.setattr(yolo, "DetectionArray", lambda: SimpleNamespace())

    class _FakePub:
        def __init__(self, inter=0, intra=0):
            self._inter = inter
            self._intra = intra
            self.messages = []

        def get_subscription_count(self):
            return self._inter

        def get_intra_process_subscription_count(self):
            return self._intra

        def publish(self, msg):
            self.messages.append(msg)

    class _FakeResult:
        def __init__(self):
            self.plot_calls = 0

        def plot(self):
            self.plot_calls += 1
            return np.zeros((4, 4, 3), dtype=np.uint8)

    fake_result = _FakeResult()
    det_pub = _FakePub()
    dbg_pub = _FakePub(0, 0)
    legacy_pub = _FakePub(0, 0)

    node = object.__new__(yolo.YoloBackendNode)
    node.threshold = 0.35
    node.iou = 0.5
    node.device = "cpu"
    node.effective_half = False
    node.augment = False
    node.agnostic_nms = False
    node.retina_masks = False
    node.max_det = 10
    node.imgsz_height = 0
    node.imgsz_width = 0
    node.use_debug = True
    node.gate_debug_on_subscribers = True
    node.detections_pub = det_pub
    node.debug_image_pub = dbg_pub
    node.debug_image_legacy_pub = legacy_pub
    node._model = SimpleNamespace(predict=lambda **kwargs: [fake_result])
    node._result_to_detections = lambda r: []
    node._numpy_to_image_msg = lambda arr, hdr, enc: SimpleNamespace(
        header=hdr, encoding=enc, shape=arr.shape
    )

    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    yolo.YoloBackendNode._run_inference(node, frame, "h0")
    assert len(det_pub.messages) == 1
    assert fake_result.plot_calls == 0
    assert len(dbg_pub.messages) == 0

    dbg_pub._inter = 1
    yolo.YoloBackendNode._run_inference(node, frame, "h1")
    assert len(det_pub.messages) == 2
    assert fake_result.plot_calls == 1
    assert len(dbg_pub.messages) == 1
    assert dbg_pub.messages[0].header == "h1"
