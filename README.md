# layer_4_ai

This source tree is reserved for AI- and model-driven runtime packages that do
not fit cleanly into navigation, controls, or hardware ownership.

## Goals

- Keep heavyweight inference dependencies separate from `layer_3_navigation`.
- Make AI bringup optional on robots that do not need perception.
- Provide a stable integration boundary so navigation consumes AI outputs rather
  than owning model runtimes directly.

## Current Packages

- `_amr_sweeper_layer_4_ai_bringup`
  - Optional layer-4 entrypoint that can launch AMR AI workloads.
- `amr_sweeper_object_detection`
  - AMR-facing launch, filtering, and prompt-sync package for YOLO-based
    perception workloads.
- `amr_sweeper_yolo_backend`
  - In-repo Ultralytics backend that runs open-vocabulary detection or pose
    estimation without depending on `yolo_bringup` at runtime.
- `amr_sweeper_perception_msgs`
  - In-repo message and service definitions for detections, keypoints, and
    YOLO-World class updates.
- `amr_sweeper_intent_fusion`
  - ARISE/HRI runtime package that fuses speech text, human gesture/keypoint
    detections, localization odometry, and FSM state into normalized intent JSON
    plus a VDA5050-style action suggestion.
- `trashop`
  - Small ROS 2 utility package for periodic image capture from the tools
    camera, useful for quick data collection and labeling workflows.

## Planned Additions

- `amr_sweeper_dataset_tools`
  - Capture, export, and labeling helpers for AMR-specific training data.

## Runtime Boundary

`layer_4_ai` now owns the runtime backend launch path for YOLO inference.
The intended stack is:

- `layer_1_hardware` publishes camera streams
- `amr_sweeper_layer_4_ai_bringup` launches the internal YOLO backend
- downstream consumers subscribe to stable AMR topics such as
  `/amr_sweeper/object_detection/detections`
- `amr_sweeper_intent_fusion` can be enabled for ARISE/HRI runs with
  `use_amr_sweeper_intent_fusion:=true`; it publishes recommendations only and
  leaves VDA5050 mission execution/MQTT side effects to layer 0.

This means robots no longer need to launch `yolo_bringup` explicitly just to
run object detection or human pose estimation through `layer_4_ai`.

## External Dependencies

This repo still does not vendor the full upstream `yolo_ros` runtime. The
current expectation is:

- `ultralytics` is installed in the target Python environment
- `amr_sweeper_perception_msgs` is built in the sourced ROS workspace

The dependency manifest under `dependencies/` can still be used to import the
upstream repository when you want to compare behavior against upstream tooling,
but `layer_4_ai` no longer needs `yolo_msgs` just to launch.
