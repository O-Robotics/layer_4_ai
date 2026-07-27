# trashop

Small ROS 2 utility package for periodic image capture from the tools camera.

## Default behavior

- Subscribes to `/amr_sweeper/usb_cameras/tools_camera/image_raw/compressed`
- Saves one decoded JPEG every `5.0` seconds
- Writes images into `~/amr_sweeper_ws/src/layer_4_ai/trashop/captured_images`

## Build

```bash
cd ~/amr_sweeper_ws
colcon build --packages-select trashop
source install/setup.bash
```

## Run

```bash
ros2 launch trashop capture_tools_camera.launch.py
```

## Useful overrides

```bash
ros2 launch trashop capture_tools_camera.launch.py \
  capture_interval_sec:=2.0 \
  output_directory:=/tmp/tools_camera_captures
```
