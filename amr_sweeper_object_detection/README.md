# amr_sweeper_object_detection

This package is the AMR Sweeper perception-facing launch and adaptation layer
for YOLO-based inference in `layer_4_ai`.

## What It Owns

- AMR-facing launch and parameter defaults.
- A detection adapter node that republishes and filters backend detections onto
  stable AMR topics.
- A YOLO-World prompt sync helper that pushes `world_class_prompts` into
  `/amr_sweeper/yolo/set_classes` on startup.
- A clean boundary so navigation and mission code consume detections without
  caring whether the backend is running YOLO-World or a pose checkpoint.

## What It Does Not Own

- Model training.
- The low-level inference loop itself. That now lives in
  `amr_sweeper_yolo_backend`.
- CUDA, TensorRT, or GPU runtime installation.

## Runtime Dependency

The default `start_yolo_backend:=true` path launches the in-repo backend
package `amr_sweeper_yolo_backend`, not upstream `yolo_bringup`.

At runtime you still need:

- `ultralytics` installed in the Python environment
- `amr_sweeper_perception_msgs` available in the sourced ROS workspace

If you still want the upstream repository for comparison or migration work, you
can import it with:

```bash
vcs import src < src/layer_4_ai/dependencies/yolo_ros.repos
```

Build the current layer-4 packages with:

```bash
colcon build --packages-select \
  amr_sweeper_perception_msgs \
  amr_sweeper_yolo_backend \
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

- Backend detections:
  - `/amr_sweeper/yolo/detections`
- Backend debug image:
  - `/amr_sweeper/yolo/dbg_image`
  - `/amr_sweeper/yolo/debug_image`
- Canonical AMR detections:
  - `/amr_sweeper/object_detection/detections`
- Optional UI-friendly alias:
  - `/amr_sweeper/depth_camera/color/image_raw/compressed/detections`
- Status:
  - `/amr_sweeper/object_detection/status`

The alias topic exists only to mirror detections alongside the source camera
stream. The canonical machine-facing topic should stay `object_detection/detections`.

## Launch Examples

Start the layer-4 bringup with object detection enabled:

```bash
ros2 launch amr_sweeper_layer_4_ai_bringup amr_sweeper_layer_4_ai_bringup.launch.py \
  use_amr_sweeper_object_detection:=true
```

Start open-vocabulary object detection on the default D555 RGB stream:

```bash
ros2 launch amr_sweeper_object_detection amr_sweeper_object_detection.launch.py \
  start_yolo_backend:=true \
  yolo_model_type:=World \
  yolo_model:=/home/dev/yolov8s-world.pt
```

Start human pose estimation with a YOLO pose checkpoint:

```bash
ros2 launch amr_sweeper_object_detection amr_sweeper_object_detection.launch.py \
  start_yolo_backend:=true \
  yolo_model_type:=YOLO \
  yolo_model:=/home/dev/yolov8m-pose.pt
```

Switch the RGB source to the tools camera compressed stream:

```bash
ros2 launch amr_sweeper_object_detection amr_sweeper_object_detection.launch.py \
  input_rgb_image_topic:=/amr_sweeper/usb_cameras/tools_camera/image_raw/compressed \
  yolo_model_type:=World \
  yolo_model:=/home/dev/yolov8s-world.pt
```

Start only the adapter while a backend is launched separately:

```bash
ros2 launch amr_sweeper_object_detection amr_sweeper_object_detection.launch.py \
  start_yolo_backend:=false
```

Disable the prompt-sync helper if you want to manage YOLO-World classes
manually:

```bash
ros2 launch amr_sweeper_object_detection amr_sweeper_object_detection.launch.py \
  start_world_prompt_sync:=false
```

The legacy `backend_launch_package`, `backend_launch_file`, and
`backend_launch_arguments_json` arguments are still accepted so older bringup
commands do not break, but they now only serve as compatibility inputs for the
internal backend parameter mapping.

## Recommended Rollout

1. Start with `YOLO-World` for zero-shot experiments and dataset bootstrapping.
2. Capture AMR-specific examples of weeds, algae, moss, dry leaves, and litter.
3. Use pose checkpoints separately for human-pose experiments and technician
   gesture pipelines.
4. Fine-tune a custom detector or segmenter for production use.
