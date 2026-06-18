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

    if start_yolo_backend:
        try:
            backend_share = get_package_share_directory(backend_launch_package)
            backend_launch_arguments = _parse_backend_launch_arguments(
                backend_launch_arguments_json
            )
            actions.append(
                LogInfo(
                    msg=(
                        "[amr_sweeper_object_detection] Starting upstream backend "
                        f"{backend_launch_package}/{backend_launch_file}"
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
                default_value="false",
                description="Start the upstream yolo_ros backend from this wrapper.",
            ),
            DeclareLaunchArgument(
                "start_adapter",
                default_value="true",
                description="Start the AMR-specific detection adapter node.",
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
