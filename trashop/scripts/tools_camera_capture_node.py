#!/usr/bin/env python3

import os
from datetime import datetime

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage


# ITU-T T.81 JPEG Start Of Image (SOI) and End Of Image (EOI) marker bytes.
_JPEG_SOI = b"\xff\xd8"
_JPEG_EOI = b"\xff\xd9"


def is_complete_jpeg(data: bytes, fmt: str) -> bool:
    """Return True if msg.format names JPEG and payload starts with SOI and ends with EOI."""
    token = str(fmt).strip().lower()
    if "jpeg" not in token and "jpg" not in token:
        return False
    return len(data) >= len(_JPEG_SOI) + len(_JPEG_EOI) and (
        data.startswith(_JPEG_SOI) and data.endswith(_JPEG_EOI)
    )


class ToolsCameraCaptureNode(Node):
    def __init__(self) -> None:
        super().__init__("tools_camera_capture_node")

        self.declare_parameter(
            "image_topic",
            "/amr_sweeper/usb_cameras/tools_camera/image_raw/compressed",
        )
        self.declare_parameter("capture_interval_sec", 5.0)
        self.declare_parameter(
            "output_directory",
            "/storage/trashop_caps",
        )
        self.declare_parameter("direct_jpeg_passthrough", True)

        self.image_topic = self.get_parameter("image_topic").get_parameter_value().string_value
        self.capture_interval_sec = (
            self.get_parameter("capture_interval_sec").get_parameter_value().double_value
        )
        self.direct_jpeg_passthrough = (
            self.get_parameter("direct_jpeg_passthrough").get_parameter_value().bool_value
        )
        output_directory = (
            self.get_parameter("output_directory").get_parameter_value().string_value
        )
        self.output_directory = os.path.expanduser(output_directory)
        os.makedirs(self.output_directory, exist_ok=True)

        self._latest_msg: CompressedImage | None = None
        self._frame_counter = 0

        self.create_subscription(
            CompressedImage,
            self.image_topic,
            self._image_callback,
            10,
        )
        self.create_timer(self.capture_interval_sec, self._save_latest_frame)

        self.get_logger().info(
            "Sampling '%s' every %.2f s into %s"
            % (self.image_topic, self.capture_interval_sec, self.output_directory)
        )

    def _image_callback(self, msg: CompressedImage) -> None:
        self._latest_msg = msg

    def _save_latest_frame(self) -> None:
        if self._latest_msg is None:
            self.get_logger().warn("No compressed image received yet; skipping this interval.")
            return

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"tools_camera_{timestamp}_{self._frame_counter:06d}.jpg"
        output_path = os.path.join(self.output_directory, filename)

        raw_bytes = bytes(self._latest_msg.data)
        if self.direct_jpeg_passthrough and is_complete_jpeg(raw_bytes, self._latest_msg.format):
            with open(output_path, "wb") as out_file:
                out_file.write(raw_bytes)
            self._frame_counter += 1
            self.get_logger().info(f"Saved (direct JPEG) {output_path}")
            return

        np_buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
        image = cv2.imdecode(np_buffer, cv2.IMREAD_COLOR)
        if image is None:
            self.get_logger().error("Failed to decode compressed image; skipping this frame.")
            return

        if not cv2.imwrite(output_path, image):
            self.get_logger().error(f"OpenCV could not write image to {output_path}")
            return

        self._frame_counter += 1
        self.get_logger().info(f"Saved {output_path}")


def main(args=None) -> int:
    rclpy.init(args=args)
    node = ToolsCameraCaptureNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
