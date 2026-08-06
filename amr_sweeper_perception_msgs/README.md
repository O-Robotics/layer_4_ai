# amr_sweeper_perception_msgs

Minimal in-repo message and service definitions for `layer_4_ai`.

## Purpose

This package replaces the previous runtime dependency on upstream `yolo_msgs`
while preserving the small message surface the current AMR Sweeper perception
stack already uses:

- `DetectionArray`
- `Detection`
- `KeyPoint2D`
- `SetClasses`

The goal is to keep `layer_4_ai` self-contained enough to launch object
detection and pose estimation without bringing in the full upstream `yolo_ros`
workspace just for message definitions.
