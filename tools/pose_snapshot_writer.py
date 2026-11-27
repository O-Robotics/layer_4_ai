#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import rclpy
from rclpy.node import Node

from amr_sweeper_perception_msgs.msg import DetectionArray


def keypoint_to_dict(keypoint) -> dict:
    return {
        "id": int(keypoint.id),
        "point": {
            "x": float(keypoint.point.x),
            "y": float(keypoint.point.y),
        },
        "score": float(keypoint.score),
    }


def detection_to_dict(detection) -> dict:
    return {
        "class_id": int(detection.class_id),
        "class_name": str(detection.class_name),
        "score": float(detection.score),
        "bbox": {
            "center": {
                "position": {
                    "x": float(detection.bbox.center.position.x),
                    "y": float(detection.bbox.center.position.y),
                },
                "theta": float(detection.bbox.center.theta),
            },
            "size": {
                "x": float(detection.bbox.size.x),
                "y": float(detection.bbox.size.y),
            },
        },
        "keypoints": {
            "data": [keypoint_to_dict(kp) for kp in detection.keypoints.data],
        },
    }


class PoseSnapshotWriter(Node):
    def __init__(self, topic: str, output_path: str, min_score: float) -> None:
        super().__init__("pose_snapshot_writer")
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.min_score = float(min_score)

        self.subscription = self.create_subscription(
            DetectionArray,
            topic,
            self._callback,
            10,
        )

        self.get_logger().info(
            f"Writing pose snapshots from {topic} to {self.output_path} (min_score={self.min_score})"
        )

    def _callback(self, msg: DetectionArray) -> None:
        detections = []
        for detection in msg.detections:
            if str(detection.class_name).strip().lower() != "person":
                continue
            if float(detection.score) < self.min_score:
                continue
            detections.append(detection_to_dict(detection))

        snapshot = {
            "header": {
                "stamp": {
                    "sec": int(msg.header.stamp.sec),
                    "nanosec": int(msg.header.stamp.nanosec),
                },
                "frame_id": str(msg.header.frame_id),
            },
            "detections": detections,
        }

        tmp_path = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
        tmp_path.write_text(json.dumps(snapshot, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp_path, self.output_path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--topic",
        default="/amr_sweeper/yolo/detections",
        help="Pose detections topic",
    )
    parser.add_argument(
        "--output",
        default="/storage/gesture_context/latest_pose_snapshot.json",
        help="Output JSON snapshot path",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.25,
        help="Minimum person detection score to keep",
    )
    args = parser.parse_args()

    rclpy.init()
    node = PoseSnapshotWriter(args.topic, args.output, args.min_score)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
