#!/usr/bin/env python3

import json

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _safe_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _launch_bool(value: str) -> str:
    return "True" if _safe_bool(value) else "False"


def _safe_float(value: str, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: str, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalize_namespace(namespace: str) -> str:
    return namespace.strip().strip("/")


def _qualify_topic(namespace: str, relative_topic: str) -> str:
    cleaned_namespace = _normalize_namespace(namespace)
    cleaned_topic = relative_topic.strip().strip("/")
    if not cleaned_namespace:
        return f"/{cleaned_topic}"
    return f"/{cleaned_namespace}/{cleaned_topic}"


def _parse_backend_launch_arguments(raw_json: str) -> dict[str, object]:
    if not raw_json.strip():
        return {}
    parsed = json.loads(raw_json)
    if not isinstance(parsed, dict):
        raise ValueError("backend_launch_arguments_json must decode to a JSON object")
    return {str(key): value for key, value in parsed.items()}


def _filter_backend_parameter_overrides(raw_overrides: dict[str, object]) -> dict[str, object]:
    allowed_keys = {
        "threshold",
        "iou",
        "enable",
        "use_tracking",
        "use_3d",
        "use_debug",
        "image_reliability",
        "depth_image_reliability",
        "depth_info_reliability",
        "yolo_encoding",
        "half",
        "augment",
        "agnostic_nms",
        "retina_masks",
        "max_det",
        "imgsz_height",
        "imgsz_width",
        "fuse_model",
        "input_image_topic",
        "input_depth_topic",
        "input_depth_info_topic",
        "output_detections_topic",
        "output_debug_image_topic",
        "output_debug_image_legacy_topic",
    }
    return {key: value for key, value in raw_overrides.items() if key in allowed_keys}


def _build_nodes(context):
    actions = []
    namespace = LaunchConfiguration("namespace").perform(context)
    params_file = LaunchConfiguration("params_file").perform(context)
    start_yolo_backend = _safe_bool(LaunchConfiguration("start_yolo_backend").perform(context))
    start_adapter = _safe_bool(LaunchConfiguration("start_adapter").perform(context))
    backend_launch_package = LaunchConfiguration("backend_launch_package").perform(context)
    backend_launch_file = LaunchConfiguration("backend_launch_file").perform(context)
    backend_launch_arguments_json = LaunchConfiguration("backend_launch_arguments_json").perform(context)
    input_rgb_image_topic = LaunchConfiguration("input_rgb_image_topic").perform(context)
    input_depth_image_topic = LaunchConfiguration("input_depth_image_topic").perform(context)
    input_depth_info_topic = LaunchConfiguration("input_depth_info_topic").perform(context)
    yolo_backend_namespace = LaunchConfiguration("yolo_backend_namespace").perform(context)
    yolo_model_type = LaunchConfiguration("yolo_model_type").perform(context)
    yolo_model = LaunchConfiguration("yolo_model").perform(context)
    yolo_device = LaunchConfiguration("yolo_device").perform(context)
    yolo_encoding = LaunchConfiguration("yolo_encoding").perform(context)
    yolo_threshold = LaunchConfiguration("yolo_threshold").perform(context)
    yolo_use_tracking = LaunchConfiguration("yolo_use_tracking").perform(context)
    yolo_use_3d = LaunchConfiguration("yolo_use_3d").perform(context)
    start_world_prompt_sync = _safe_bool(
        LaunchConfiguration("start_world_prompt_sync").perform(context)
    )
    set_classes_service = LaunchConfiguration("set_classes_service").perform(context)

    if not input_rgb_image_topic:
        input_rgb_image_topic = _qualify_topic(namespace, "depth_camera/color/image_raw")
    if not input_depth_image_topic:
        input_depth_image_topic = _qualify_topic(namespace, "depth_camera/depth/image_rect_raw")
    if not input_depth_info_topic:
        input_depth_info_topic = _qualify_topic(namespace, "depth_camera/depth/camera_info")
    if not yolo_backend_namespace:
        normalized_namespace = _normalize_namespace(namespace)
        yolo_backend_namespace = (
            f"{normalized_namespace}/yolo" if normalized_namespace else "yolo"
        )

    if start_yolo_backend:
        try:
            backend_parameters = {
                "model_type": yolo_model_type,
                "model": yolo_model,
                "device": yolo_device,
                "yolo_encoding": yolo_encoding,
                "threshold": _safe_float(yolo_threshold, 0.35),
                "use_tracking": _safe_bool(yolo_use_tracking),
                "use_3d": _safe_bool(yolo_use_3d),
                "input_image_topic": input_rgb_image_topic,
                "input_depth_topic": input_depth_image_topic,
                "input_depth_info_topic": input_depth_info_topic,
                "image_reliability": 2,
                "depth_image_reliability": 2,
                "depth_info_reliability": 2,
                "use_debug": True,
                "gate_debug_on_subscribers": True,
                # Queue depth 1 drops stale frames under load to bound latency.
                "image_queue_depth": 1,
                "output_detections_topic": "detections",
                "output_debug_image_topic": "dbg_image",
                "output_debug_image_legacy_topic": "debug_image",
            }
            backend_parameters.update(
                _filter_backend_parameter_overrides(
                    _parse_backend_launch_arguments(backend_launch_arguments_json)
                )
            )
            actions.append(
                LogInfo(
                    msg=(
                        "[amr_sweeper_object_detection] Starting internal backend "
                        f"(compat args retained for {backend_launch_package}/{backend_launch_file}) "
                        f"on rgb={input_rgb_image_topic}"
                    )
                )
            )
            actions.append(
                Node(
                    package="amr_sweeper_yolo_backend",
                    executable="yolo_backend_node.py",
                    name="yolo_backend_node",
                    namespace=yolo_backend_namespace,
                    output="screen",
                    parameters=[backend_parameters],
                )
            )
        except ValueError as error:
            actions.append(
                LogInfo(
                    msg=(
                        "[amr_sweeper_object_detection] Invalid "
                        f"backend_launch_arguments_json: {error}"
                    )
                )
            )

    if start_adapter:
        actions.append(
            Node(
                package="amr_sweeper_object_detection",
                executable="object_detection_adapter_node.py",
                name="object_detection_adapter_node",
                namespace=namespace,
                output="screen",
                parameters=[
                    params_file,
                    {
                        "use_sim_time": LaunchConfiguration("use_sim_time"),
                    },
                ],
            )
        )

    if start_world_prompt_sync and str(yolo_model_type).strip().lower() == "world":
        actions.append(
            Node(
                package="amr_sweeper_object_detection",
                executable="world_prompt_sync_node.py",
                name="world_prompt_sync_node",
                namespace=namespace,
                output="screen",
                parameters=[
                    params_file,
                    {
                        "use_sim_time": LaunchConfiguration("use_sim_time"),
                        "set_classes_service": set_classes_service,
                    },
                ],
            )
        )

    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "namespace",
                default_value="amr_sweeper",
                description="Namespace for object-detection nodes.",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use ROS simulation time when true.",
            ),
            DeclareLaunchArgument(
                "params_file",
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare("amr_sweeper_object_detection"),
                        "config",
                        "amr_sweeper_object_detection.yaml",
                    ]
                ),
                description="Parameter file for the adapter node.",
            ),
            DeclareLaunchArgument(
                "start_yolo_backend",
                default_value="true",
                description="Start the internal YOLO backend from this wrapper.",
            ),
            DeclareLaunchArgument(
                "start_adapter",
                default_value="true",
                description="Start the AMR-specific detection adapter node.",
            ),
            DeclareLaunchArgument(
                "start_world_prompt_sync",
                default_value="true",
                description=(
                    "Push world_class_prompts into the YOLO set_classes service when using "
                    "YOLO-World."
                ),
            ),
            DeclareLaunchArgument(
                "input_rgb_image_topic",
                default_value="",
                description=(
                    "RGB image topic consumed by the internal YOLO backend for inference. Leave empty to use "
                    "<namespace>/depth_camera/color/image_raw."
                ),
            ),
            DeclareLaunchArgument(
                "input_depth_image_topic",
                default_value="",
                description=(
                    "Depth image topic used for optional 3D detections. Leave empty to use "
                    "<namespace>/depth_camera/depth/image_rect_raw."
                ),
            ),
            DeclareLaunchArgument(
                "input_depth_info_topic",
                default_value="",
                description=(
                    "Depth camera-info topic used for optional 3D detections. Leave empty to "
                    "use <namespace>/depth_camera/depth/camera_info."
                ),
            ),
            DeclareLaunchArgument(
                "yolo_backend_namespace",
                default_value="",
                description=(
                    "Namespace passed to the internal YOLO backend. Leave empty to use "
                    "<namespace>/yolo."
                ),
            ),
            DeclareLaunchArgument(
                "yolo_model_type",
                default_value="World",
                description="Ultralytics model family for the internal YOLO backend.",
            ),
            DeclareLaunchArgument(
                "yolo_model",
                default_value="yolov8s-world.pt",
                description="Ultralytics model name or path.",
            ),
            DeclareLaunchArgument(
                "yolo_device",
                default_value="cuda:0",
                description="Inference device passed to the internal YOLO backend.",
            ),
            DeclareLaunchArgument(
                "yolo_encoding",
                default_value="rgb8",
                description="Encoding of the RGB image topic consumed by the internal YOLO backend.",
            ),
            DeclareLaunchArgument(
                "yolo_threshold",
                default_value="0.35",
                description="Detection confidence threshold passed to the internal YOLO backend.",
            ),
            DeclareLaunchArgument(
                "yolo_use_tracking",
                default_value="false",
                description="Whether to enable backend tracking.",
            ),
            DeclareLaunchArgument(
                "yolo_use_3d",
                default_value="false",
                description="Whether to enable backend 3D detections from depth.",
            ),
            DeclareLaunchArgument(
                "backend_launch_package",
                default_value="yolo_bringup",
                description="Compatibility field retained for older bringup flows.",
            ),
            DeclareLaunchArgument(
                "backend_launch_file",
                default_value="yolo.launch.py",
                description="Compatibility field retained for older bringup flows.",
            ),
            DeclareLaunchArgument(
                "backend_launch_arguments_json",
                default_value="{}",
                description=(
                    "JSON object of compatibility arguments mapped into the internal backend."
                ),
            ),
            DeclareLaunchArgument(
                "set_classes_service",
                default_value="yolo/set_classes",
                description=(
                    "Relative or absolute service name used to push YOLO-World class prompts."
                ),
            ),
            OpaqueFunction(function=_build_nodes),
        ]
    )
