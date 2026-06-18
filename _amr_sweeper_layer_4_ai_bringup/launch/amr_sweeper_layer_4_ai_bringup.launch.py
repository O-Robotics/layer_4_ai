#!/usr/bin/env python3

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    object_detection_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [
                    FindPackageShare("amr_sweeper_object_detection"),
                    "launch",
                    "amr_sweeper_object_detection.launch.py",
                ]
            )
        ),
        condition=IfCondition(LaunchConfiguration("use_amr_sweeper_object_detection")),
        launch_arguments={
            "namespace": LaunchConfiguration("namespace"),
            "use_sim_time": LaunchConfiguration("use_sim_time"),
            "params_file": LaunchConfiguration("object_detection_params_file"),
            "start_yolo_backend": LaunchConfiguration("object_detection_start_yolo_backend"),
            "start_adapter": LaunchConfiguration("object_detection_start_adapter"),
            "backend_launch_package": LaunchConfiguration("object_detection_backend_launch_package"),
            "backend_launch_file": LaunchConfiguration("object_detection_backend_launch_file"),
            "backend_launch_arguments_json": LaunchConfiguration(
                "object_detection_backend_launch_arguments_json"
            ),
        }.items(),
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "namespace",
                default_value="amr_sweeper",
                description="Namespace for all layer 4 AI nodes.",
            ),
            DeclareLaunchArgument(
                "use_sim_time",
                default_value="false",
                description="Use ROS simulation time when true.",
            ),
            DeclareLaunchArgument(
                "use_amr_sweeper_object_detection",
                default_value="false",
                description="Enable the object-detection workload.",
            ),
            DeclareLaunchArgument(
                "object_detection_params_file",
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare("amr_sweeper_object_detection"),
                        "config",
                        "amr_sweeper_object_detection.yaml",
                    ]
                ),
                description="Parameter file passed into the object-detection wrapper.",
            ),
            DeclareLaunchArgument(
                "object_detection_start_yolo_backend",
                default_value="false",
                description=(
                    "Start the upstream yolo_ros backend from this launch. Keep false until "
                    "yolo_ros has been added to the workspace and its launch arguments are known."
                ),
            ),
            DeclareLaunchArgument(
                "object_detection_start_adapter",
                default_value="true",
                description="Start the AMR-specific detection adapter node.",
            ),
            DeclareLaunchArgument(
                "object_detection_backend_launch_package",
                default_value="yolo_bringup",
                description="Upstream package that provides the YOLO bringup launch.",
            ),
            DeclareLaunchArgument(
                "object_detection_backend_launch_file",
                default_value="yolo.launch.py",
                description="Upstream launch file that starts the YOLO backend.",
            ),
            DeclareLaunchArgument(
                "object_detection_backend_launch_arguments_json",
                default_value="{}",
                description=(
                    "JSON object of launch arguments forwarded verbatim into the upstream "
                    "YOLO launch include."
                ),
            ),
            object_detection_launch,
        ]
    )
