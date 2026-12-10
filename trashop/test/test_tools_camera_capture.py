# Copyright 2026 O-Robotics
# SPDX-License-Identifier: Apache-2.0
"""Deterministic unit tests for tools_camera_capture_node JPEG passthrough."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_CAP_PATH = Path(__file__).resolve().parents[1] / "scripts" / "tools_camera_capture_node.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_direct_jpeg_passthrough_detection(tmp_path):
    cap = _load("tools_camera_capture_node", _CAP_PATH)
    valid = b"\xff\xd8\xff\xe0dummy-jpeg-payload\xff\xd9"
    assert cap.is_complete_jpeg(valid, "bgr8; jpeg compressed bgr8") is True
    assert cap.is_complete_jpeg(valid, "rgb8; png compressed") is False
    assert cap.is_complete_jpeg(b"\xff\xd8truncated", "jpeg") is False
    assert cap.is_complete_jpeg(b"not-jpeg\xff\xd9", "jpeg") is False

    node = object.__new__(cap.ToolsCameraCaptureNode)
    node._latest_msg = SimpleNamespace(data=list(valid), format="bgr8; jpeg compressed")
    node._frame_counter = 0
    node.output_directory = str(tmp_path)
    node.direct_jpeg_passthrough = True
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *a: None, warn=lambda *a: None, error=lambda *a: None
    )
    cap.ToolsCameraCaptureNode._save_latest_frame(node)
    written = list(tmp_path.glob("tools_camera_*.jpg"))
    assert len(written) == 1
    assert written[0].read_bytes() == valid
    assert node._frame_counter == 1


def test_non_jpeg_or_disabled_passthrough_falls_back_to_decode(monkeypatch, tmp_path):
    cap = _load("tools_camera_capture_node", _CAP_PATH)
    called = []
    monkeypatch.setattr(cap.cv2, "imdecode", lambda buf, flag: np.zeros((2, 2, 3), dtype=np.uint8))
    monkeypatch.setattr(cap.cv2, "imwrite", lambda p, img: called.append(p) or True)

    node = object.__new__(cap.ToolsCameraCaptureNode)
    node._latest_msg = SimpleNamespace(data=b"\x01\x02\x03\x04", format="rgb8; png compressed")
    node._frame_counter = 0
    node.output_directory = str(tmp_path)
    node.direct_jpeg_passthrough = True
    node.get_logger = lambda: SimpleNamespace(
        info=lambda *a: None, warn=lambda *a: None, error=lambda *a: None
    )
    cap.ToolsCameraCaptureNode._save_latest_frame(node)
    assert len(called) == 1
    assert node._frame_counter == 1
