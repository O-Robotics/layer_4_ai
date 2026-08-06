#!/usr/bin/env python3

import sys

import rclpy
from rclpy.exceptions import ParameterUninitializedException
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String

try:
    from amr_sweeper_perception_msgs.srv import SetClasses
except ImportError:
    SetClasses = None


def _extract_string_array_field_names(request) -> list[str]:
    fields = []
    getter = getattr(request, "get_fields_and_field_types", None)
    if callable(getter):
        for name, field_type in getter().items():
            if "string" in str(field_type).lower() and (
                "sequence" in str(field_type).lower() or "array" in str(field_type).lower()
            ):
                fields.append(name)
    if fields:
        return fields

    for name in ("classes", "class_names", "labels", "names"):
        if hasattr(request, name):
            fields.append(name)
    return fields


def _get_string_array_parameter(node: Node, name: str) -> list[str]:
    try:
        parameter = node.get_parameter(name)
    except ParameterUninitializedException:
        return []

    return list(parameter.get_parameter_value().string_array_value)


class WorldPromptSyncNode(Node):
    def __init__(self) -> None:
        super().__init__("world_prompt_sync_node")

        self.declare_parameter("status_topic", "object_detection/status")
        self.declare_parameter("set_classes_service", "yolo/set_classes")
        self.declare_parameter("service_wait_timeout_sec", 60.0)
        self.declare_parameter("service_call_timeout_sec", 20.0)
        self.declare_parameter("world_class_prompts", Parameter.Type.STRING_ARRAY)

        self.status_topic = (
            self.get_parameter("status_topic").get_parameter_value().string_value
        )
        self.set_classes_service = (
            self.get_parameter("set_classes_service").get_parameter_value().string_value
        )
        self.service_wait_timeout_sec = (
            self.get_parameter("service_wait_timeout_sec")
            .get_parameter_value()
            .double_value
        )
        self.service_call_timeout_sec = (
            self.get_parameter("service_call_timeout_sec")
            .get_parameter_value()
            .double_value
        )
        self.world_class_prompts = _get_string_array_parameter(
            self, "world_class_prompts"
        )

        self.status_publisher = self.create_publisher(String, self.status_topic, 10)

    def publish_status(self, text: str) -> None:
        message = String()
        message.data = text
        self.status_publisher.publish(message)
        self.get_logger().info(text)

    def run(self) -> int:
        if SetClasses is None:
            self.publish_status(
                "prompt_sync_failed; reason=perception_msgs_not_available"
            )
            return 1

        if not self.world_class_prompts:
            self.publish_status("prompt_sync_skipped; reason=no_world_class_prompts")
            return 0

        client = self.create_client(SetClasses, self.set_classes_service)
        self.publish_status(
            "prompt_sync_waiting"
            f"; service={self.set_classes_service}"
            f"; prompts={', '.join(self.world_class_prompts)}"
        )
        if not client.wait_for_service(timeout_sec=self.service_wait_timeout_sec):
            self.publish_status(
                "prompt_sync_failed"
                f"; reason=service_unavailable"
                f"; service={self.set_classes_service}"
            )
            return 1

        request = SetClasses.Request()
        candidate_fields = _extract_string_array_field_names(request)
        if not candidate_fields:
            self.publish_status(
                "prompt_sync_failed; reason=no_string_array_field_in_request"
            )
            return 1

        setattr(request, candidate_fields[0], self.world_class_prompts)
        future = client.call_async(request)
        rclpy.spin_until_future_complete(
            self, future, timeout_sec=self.service_call_timeout_sec
        )
        if not future.done():
            self.publish_status(
                "prompt_sync_failed; reason=service_call_timeout"
            )
            return 1

        exception = future.exception()
        if exception is not None:
            self.publish_status(
                f"prompt_sync_failed; reason=service_exception; detail={exception}"
            )
            return 1

        response = future.result()
        success = getattr(response, "success", True)
        detail = getattr(response, "message", "")
        if success:
            self.publish_status(
                "prompt_sync_applied"
                f"; prompts={', '.join(self.world_class_prompts)}"
            )
            return 0

        self.publish_status(
            "prompt_sync_failed"
            f"; reason=backend_rejected_request"
            f"; detail={detail}"
        )
        return 1


def main() -> int:
    rclpy.init()
    node = WorldPromptSyncNode()
    try:
        return node.run()
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
