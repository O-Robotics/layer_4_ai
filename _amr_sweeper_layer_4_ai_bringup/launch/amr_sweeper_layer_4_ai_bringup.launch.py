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
            "start_world_prompt_sync": LaunchConfiguration(
                "object_detection_start_world_prompt_sync"
            ),
            "input_rgb_image_topic": LaunchConfiguration("object_detection_input_rgb_image_topic"),
            "input_depth_image_topic": LaunchConfiguration("object_detection_input_depth_image_topic"),
            "input_depth_info_topic": LaunchConfiguration("object_detection_input_depth_info_topic"),
            "yolo_backend_namespace": LaunchConfiguration("object_detection_backend_namespace"),
            "yolo_model_type": LaunchConfiguration("object_detection_yolo_model_type"),
            "yolo_model": LaunchConfiguration("object_detection_yolo_model"),
            "yolo_device": LaunchConfiguration("object_detection_yolo_device"),
            "yolo_encoding": LaunchConfiguration("object_detection_yolo_encoding"),
            "yolo_threshold": LaunchConfiguration("object_detection_yolo_threshold"),
            "yolo_use_tracking": LaunchConfiguration("object_detection_yolo_use_tracking"),
            "yolo_use_3d": LaunchConfiguration("object_detection_yolo_use_3d"),
            "backend_launch_package": LaunchConfiguration("object_detection_backend_launch_package"),
            "backend_launch_file": LaunchConfiguration("object_detection_backend_launch_file"),
            "backend_launch_arguments_json": LaunchConfiguration(
                "object_detection_backend_launch_arguments_json"
            ),
            "set_classes_service": LaunchConfiguration("object_detection_set_classes_service"),
        }.items(),
    )
    intent_fusion_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            PathJoinSubstitution(
                [
                    FindPackageShare("amr_sweeper_intent_fusion"),
                    "launch",
                    "amr_sweeper_intent_fusion.launch.py",
                ]
            )
        ),
        condition=IfCondition(LaunchConfiguration("use_amr_sweeper_intent_fusion")),
        launch_arguments={
            "namespace": LaunchConfiguration("namespace"),
            "use_sim_time": LaunchConfiguration("use_sim_time"),
            "params_file": LaunchConfiguration("intent_fusion_params_file"),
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
                "use_amr_sweeper_intent_fusion",
                default_value="false",
                description="Enable ARISE/HRI intent fusion.",
            ),
            DeclareLaunchArgument(
                "intent_fusion_params_file",
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare("amr_sweeper_intent_fusion"),
                        "config",
                        "amr_sweeper_intent_fusion.yaml",
                    ]
                ),
                description="Parameter file passed into the intent-fusion node.",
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
                default_value="true",
                description="Start the internal YOLO backend from this launch.",
            ),
            DeclareLaunchArgument(
                "object_detection_start_adapter",
                default_value="true",
                description="Start the AMR-specific detection adapter node.",
            ),
            DeclareLaunchArgument(
                "object_detection_start_world_prompt_sync",
                default_value="true",
                description=(
                    "Push world_class_prompts into the YOLO set_classes service when using "
                    "YOLO-World."
                ),
            ),
            DeclareLaunchArgument(
                "object_detection_input_rgb_image_topic",
                default_value="",
                description=(
                    "Depth-camera RGB topic used for object detection. Leave empty to derive "
                    "it from the selected namespace."
                ),
            ),
            DeclareLaunchArgument(
                "object_detection_input_depth_image_topic",
                default_value="",
                description=(
                    "Depth topic used for optional 3D detections. Leave empty to derive it "
                    "from the selected namespace."
                ),
            ),
            DeclareLaunchArgument(
                "object_detection_input_depth_info_topic",
                default_value="",
                description=(
                    "Depth camera-info topic used for optional 3D detections. Leave empty to "
                    "derive it from the selected namespace."
                ),
            ),
            DeclareLaunchArgument(
                "object_detection_backend_namespace",
                default_value="",
                description=(
                    "Namespace for the internal YOLO nodes. Leave empty to derive it from "
                    "the selected namespace."
                ),
            ),
            DeclareLaunchArgument(
                "object_detection_yolo_model_type",
                default_value="World",
                description="Ultralytics model family for object detection.",
            ),
            DeclareLaunchArgument(
                "object_detection_yolo_model",
                default_value="yolov8s-world.pt",
                description="Ultralytics model name or path.",
            ),
            DeclareLaunchArgument(
                "object_detection_yolo_device",
                default_value="cuda:0",
                description="Inference device passed to the internal YOLO backend.",
            ),
            DeclareLaunchArgument(
                "object_detection_yolo_encoding",
                default_value="rgb8",
                description="Encoding of the RGB topic fed into the internal YOLO backend.",
            ),
            DeclareLaunchArgument(
                "object_detection_yolo_threshold",
                default_value="0.35",
                description="Detection threshold passed to the internal YOLO backend.",
            ),
            DeclareLaunchArgument(
                "object_detection_yolo_use_tracking",
                default_value="false",
                description="Whether to enable backend tracking.",
            ),
            DeclareLaunchArgument(
                "object_detection_yolo_use_3d",
                default_value="false",
                description="Whether to enable backend 3D detections from depth.",
            ),
            DeclareLaunchArgument(
                "object_detection_backend_launch_package",
                default_value="yolo_bringup",
                description="Compatibility field retained for older bringup flows.",
            ),
            DeclareLaunchArgument(
                "object_detection_backend_launch_file",
                default_value="yolo.launch.py",
                description="Compatibility field retained for older bringup flows.",
            ),
            DeclareLaunchArgument(
                "object_detection_backend_launch_arguments_json",
                default_value="{}",
                description=(
                    "JSON object of compatibility arguments mapped into the internal backend."
                ),
            ),
            DeclareLaunchArgument(
                "object_detection_set_classes_service",
                default_value="yolo/set_classes",
                description=(
                    "Relative or absolute service name used to push YOLO-World class prompts."
                ),
            ),
            object_detection_launch,
            intent_fusion_launch,
        ]
    )
