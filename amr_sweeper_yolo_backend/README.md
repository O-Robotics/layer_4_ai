# amr_sweeper_yolo_backend

Minimal in-repo Ultralytics backend for `layer_4_ai`.

## What It Does

The backend subscribes directly to an RGB image topic and runs either:

- open-vocabulary object detection with YOLO-World, or
- pose estimation with standard YOLO pose checkpoints such as `yolov8m-pose.pt`

It can consume either:

- raw `sensor_msgs/Image`, or
- compressed `sensor_msgs/CompressedImage`

depending on the selected topic.

## Published Interface

Under the current `yolo` namespace, it publishes:

- `detections`
- `dbg_image`
- `debug_image`
- `set_classes` service when the current model type is `World`

This preserves the topic contract that the higher-level adapter and Foxglove
layouts already expect.

## Current Scope

Implemented now:

- YOLO-World detections
- pose-checkpoint inference
- debug-image overlays
- `set_classes` updates for YOLO-World

Accepted for compatibility but not yet fully implemented:

- `use_tracking`
- `use_3d`

## Goal

The goal is to keep the AMR Sweeper stack independent of upstream
`yolo_bringup` launch behavior while preserving the existing topic contract and
keeping `layer_4_ai` as the single bringup entrypoint for perception workloads.
