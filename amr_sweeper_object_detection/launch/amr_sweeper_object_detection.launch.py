#!/usr/bin/env python3

import json
import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def _safe_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _normalize_namespace(namespace: str) -> str:
    return namespace.strip().strip("/")


def _qualify_topic(namespace: str, relative_topic: str) -> str:
    cleaned_namespace = _normalize_namespace(namespace)
    cleaned_topic = relative_topic.strip().strip("/")
    if not cleaned_namespace:
        return f"/{cleaned_topic}"
    return f"/{cleaned_namespace}/{cleaned_topic}"


def _parse_backend_launch_arguments(raw_json: str) -> dict[str, str]:
    if not raw_json.strip():
        return {}
    parsed = json.loads(raw_json)
    if not isinstance(parsed, dict):
        raise ValueError("backend_launch_arguments_json must decode to a JSON object")
    return {str(key): str(value) for key, value in parsed.items()}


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
            backend_share = get_package_share_directory(backend_launch_package)
            backend_launch_arguments = {
                "namespace": yolo_backend_namespace,
                "model_type": yolo_model_type,
                "model": yolo_model,
                "device": yolo_device,
                "yolo_encoding": yolo_encoding,
                "threshold": yolo_threshold,
                "use_tracking": yolo_use_tracking,
                "use_3d": yolo_use_3d,
                "input_image_topic": input_rgb_image_topic,
                "input_depth_topic": input_depth_image_topic,
                "input_depth_info_topic": input_depth_info_topic,
                "image_reliability": "2",
                "depth_image_reliability": "2",
                "depth_info_reliability": "2",
                "use_debug": "True",
            }
            backend_launch_arguments.update(
                _parse_backend_launch_arguments(backend_launch_arguments_json)
            )
            actions.append(
                LogInfo(
                    msg=(
                        "[amr_sweeper_object_detection] Starting upstream backend "
                        f"{backend_launch_package}/{backend_launch_file} "
                        f"on rgb={input_rgb_image_topic}"
                    )
                )
            )
            actions.append(
                IncludeLaunchDescription(
                    PythonLaunchDescriptionSource(
                        os.path.join(backend_share, "launch", backend_launch_file)
                    ),
                    launch_arguments=backend_launch_arguments.items(),
                )
            )
        except PackageNotFoundError:
            actions.append(
                LogInfo(
                    msg=(
                        "[amr_sweeper_object_detection] Upstream package "
                        f"'{backend_launch_package}' is not available. Install yolo_ros or "
                        "launch with start_yolo_backend:=false."
                    )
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
                description="Start the upstream yolo_ros backend from this wrapper.",
            ),
            DeclareLaunchArgument(
                "start_adapter",
                default_value="true",
                description="Start the AMR-specific detection adapter node.",
            ),
            DeclareLaunchArgument(
                "input_rgb_image_topic",
                default_value="",
                description=(
                    "RGB image topic consumed by yolo_ros for inference. Leave empty to use "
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
                    "Namespace passed to the upstream yolo_ros launch. Leave empty to use "
                    "<namespace>/yolo."
                ),
            ),
            DeclareLaunchArgument(
                "yolo_model_type",
                default_value="World",
                description="Ultralytics model family for yolo_ros.",
            ),
            DeclareLaunchArgument(
                "yolo_model",
                default_value="yolov8s-world.pt",
                description="Ultralytics model name or path.",
            ),
            DeclareLaunchArgument(
                "yolo_device",
                default_value="cuda:0",
                description="Inference device passed to yolo_ros.",
            ),
            DeclareLaunchArgument(
                "yolo_encoding",
                default_value="rgb8",
                description="Encoding of the RGB image topic consumed by yolo_ros.",
            ),
            DeclareLaunchArgument(
                "yolo_threshold",
                default_value="0.35",
                description="Detection confidence threshold passed to yolo_ros.",
            ),
            DeclareLaunchArgument(
                "yolo_use_tracking",
                default_value="false",
                description="Whether to enable yolo_ros tracking.",
            ),
            DeclareLaunchArgument(
                "yolo_use_3d",
                default_value="false",
                description="Whether to enable yolo_ros 3D detections from depth.",
            ),
            DeclareLaunchArgument(
                "backend_launch_package",
                default_value="yolo_bringup",
                description="Upstream package that provides the YOLO backend launch.",
            ),
            DeclareLaunchArgument(
                "backend_launch_file",
                default_value="yolo.launch.py",
                description="Upstream YOLO launch filename.",
            ),
            DeclareLaunchArgument(
                "backend_launch_arguments_json",
                default_value="{}",
                description=(
                    "JSON object forwarded as launch arguments to the upstream YOLO launch."
                ),
            ),
            OpaqueFunction(function=_build_nodes),
        ]
    )
