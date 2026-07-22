# amr_sweeper_yolo_backend

Minimal in-repo Ultralytics backend for `layer_4_ai`.

It subscribes directly to an RGB image topic, runs either:

- open-vocabulary object detection with YOLO-World, or
- human pose estimation with standard YOLO pose checkpoints

and publishes ROS topics under the current `yolo` namespace:

- `detections`
- `dbg_image`
- `debug_image`
- `set_classes` service (for YOLO-World)

The goal is to keep the AMR Sweeper stack independent of upstream
`yolo_bringup` launch behavior while preserving the existing topic contract.
