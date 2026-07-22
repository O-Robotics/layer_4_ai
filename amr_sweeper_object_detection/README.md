# amr_sweeper_object_detection

This package is the AMR Sweeper object-detection wrapper for upstream
`mgonzs13/yolo_ros`.

## What It Owns

- AMR-facing launch and parameter defaults.
- A detection adapter node that republishes and filters upstream detections onto
  stable AMR topics.
- A YOLO-World prompt sync helper that pushes `world_class_prompts` into
  `/amr_sweeper/yolo/set_classes` on startup.
- A clean boundary so navigation and mission code consume detections without
  directly depending on the upstream YOLO launch layout.

## What It Does Not Own

- Model training.
- `yolo_ros` source code.
- CUDA, TensorRT, or GPU runtime installation.

## External Dependency

Import the upstream repository with:

```bash
vcs import src < src/layer_4_ai/dependencies/yolo_ros.repos
```

Build it together with this wrapper after `yolo_ros` has been added:

```bash
colcon build --packages-select \
  yolo_msgs \
  yolo_bringup \
  amr_sweeper_object_detection \
  amr_sweeper_layer_4_ai_bringup \
  --symlink-install
```

## Default Topic Contract

The default inference input is the D555 RGB stream:

- `/amr_sweeper/depth_camera/color/image_raw`

Optional 3D detections can additionally use:

- `/amr_sweeper/depth_camera/depth/image_rect_raw`
- `/amr_sweeper/depth_camera/depth/camera_info`

- Input detections from upstream YOLO:
  - `/amr_sweeper/yolo/detections`
- Canonical AMR detections:
  - `object_detection/detections`
- Optional UI-friendly alias:
  - `depth_camera/color/image_raw/compressed/detections`
- Status:
  - `object_detection/status`

The alias topic exists only to mirror detections alongside the source camera
stream. The canonical machine-facing topic should stay `object_detection/detections`.

## Launch Examples

Start only the adapter while an upstream YOLO stack is launched separately:

```bash
ros2 launch amr_sweeper_object_detection amr_sweeper_object_detection.launch.py \
  start_yolo_backend:=false
```

Start the layer-4 bringup with object detection enabled:

```bash
ros2 launch amr_sweeper_layer_4_ai_bringup amr_sweeper_layer_4_ai_bringup.launch.py \
  use_amr_sweeper_object_detection:=true
```

Start the upstream YOLO launch through this wrapper once `yolo_ros` is present:

```bash
ros2 launch amr_sweeper_object_detection amr_sweeper_object_detection.launch.py \
  start_yolo_backend:=true \
  yolo_model:=yolov8n-world.pt
```

Disable the prompt-sync helper if you want to manage YOLO-World classes
manually:

```bash
ros2 launch amr_sweeper_object_detection amr_sweeper_object_detection.launch.py \
  start_world_prompt_sync:=false
```

The exact backend launch arguments depend on the installed `yolo_ros` version,
so this wrapper forwards them as JSON instead of hard-coding assumptions here.

## Recommended Rollout

1. Start with `YOLO-World` for zero-shot experiments and dataset bootstrapping.
2. Capture AMR-specific examples of weeds, algae, moss, dry leaves, and litter.
3. Fine-tune a custom detector or segmenter for production use.
