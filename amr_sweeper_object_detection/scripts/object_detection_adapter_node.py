#!/usr/bin/env python3

import fnmatch
import sys
from copy import deepcopy

import rclpy
from rclpy.exceptions import ParameterUninitializedException
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String

try:
    from amr_sweeper_perception_msgs.msg import DetectionArray
except ImportError:
    DetectionArray = None


def _normalize_label(label: str) -> str:
    return str(label).strip().lower()


def _get_string_array_parameter(node: Node, name: str) -> list[str]:
    try:
        parameter = node.get_parameter(name)
    except ParameterUninitializedException:
        return []

    return list(parameter.get_parameter_value().string_array_value)


class ObjectDetectionAdapterNode(Node):
    def __init__(self) -> None:
        super().__init__("object_detection_adapter_node")

        self.declare_parameter("input_detections_topic", "yolo/detections")
        self.declare_parameter("output_detections_topic", "object_detection/detections")
        self.declare_parameter(
            "output_detections_alias_topic",
            "depth_camera/color/image_raw/compressed/detections",
        )
        self.declare_parameter("status_topic", "object_detection/status")
        self.declare_parameter("min_confidence", 0.35)
        self.declare_parameter("allowed_classes", Parameter.Type.STRING_ARRAY)
        self.declare_parameter("blocked_classes", Parameter.Type.STRING_ARRAY)
        self.declare_parameter("world_class_prompts", Parameter.Type.STRING_ARRAY)

        self.input_detections_topic = (
            self.get_parameter("input_detections_topic").get_parameter_value().string_value
        )
        self.output_detections_topic = (
            self.get_parameter("output_detections_topic").get_parameter_value().string_value
        )
        self.output_detections_alias_topic = (
            self.get_parameter("output_detections_alias_topic")
            .get_parameter_value()
            .string_value
        )
        self.status_topic = (
            self.get_parameter("status_topic").get_parameter_value().string_value
        )
        self.min_confidence = (
            self.get_parameter("min_confidence").get_parameter_value().double_value
        )
        self.allowed_classes = [
            _normalize_label(value)
            for value in _get_string_array_parameter(self, "allowed_classes")
        ]
        self.blocked_classes = [
            _normalize_label(value)
            for value in _get_string_array_parameter(self, "blocked_classes")
        ]
        self.world_class_prompts = _get_string_array_parameter(
            self, "world_class_prompts"
        )

        self.status_publisher = self.create_publisher(String, self.status_topic, 10)
        self.output_publisher = self.create_publisher(
            DetectionArray, self.output_detections_topic, 10
        )
        self.alias_publisher = None
        if (
            self.output_detections_alias_topic
            and self.output_detections_alias_topic != self.output_detections_topic
        ):
            self.alias_publisher = self.create_publisher(
                DetectionArray, self.output_detections_alias_topic, 10
            )

        self.subscription = self.create_subscription(
            DetectionArray,
            self.input_detections_topic,
            self._detections_callback,
            10,
        )

        prompt_summary = ", ".join(self.world_class_prompts) if self.world_class_prompts else "(none)"
        self._publish_status(
            "configured"
            f"; input={self.input_detections_topic}"
            f"; output={self.output_detections_topic}"
            f"; alias={self.output_detections_alias_topic or '(disabled)'}"
            f"; min_confidence={self.min_confidence:.2f}"
            f"; prompts={prompt_summary}"
        )

    def _publish_status(self, text: str) -> None:
        message = String()
        message.data = text
        self.status_publisher.publish(message)

    def _label_matches(self, label: str, patterns: list[str]) -> bool:
        normalized = _normalize_label(label)
        for pattern in patterns:
            if normalized == pattern or fnmatch.fnmatch(normalized, pattern):
                return True
        return False

    def _keep_detection(self, detection) -> bool:
        label = getattr(detection, "class_name", "")
        score = float(getattr(detection, "score", 0.0))

        if score < self.min_confidence:
            return False

        if self.blocked_classes and self._label_matches(label, self.blocked_classes):
            return False

        if self.allowed_classes and not self._label_matches(label, self.allowed_classes):
            return False

        return True

    def _detections_callback(self, message: DetectionArray) -> None:
        filtered_message = DetectionArray()
        filtered_message.header = message.header

        for detection in message.detections:
            if self._keep_detection(detection):
                filtered_message.detections.append(deepcopy(detection))

        self.output_publisher.publish(filtered_message)
        if self.alias_publisher is not None:
            self.alias_publisher.publish(filtered_message)

        self._publish_status(
            "streaming"
            f"; received={len(message.detections)}"
            f"; forwarded={len(filtered_message.detections)}"
        )


def main() -> int:
    if DetectionArray is None:
        print(
            "amr_sweeper_object_detection requires amr_sweeper_perception_msgs "
            "to be installed in the sourced workspace.",
            file=sys.stderr,
        )
        return 1

    rclpy.init()
    node = ObjectDetectionAdapterNode()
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
