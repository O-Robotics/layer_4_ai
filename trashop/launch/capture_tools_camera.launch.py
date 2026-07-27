#!/usr/bin/env python3

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "image_topic",
                default_value="/amr_sweeper/usb_cameras/tools_camera/image_raw/compressed",
                description="Compressed image topic to sample.",
            ),
            DeclareLaunchArgument(
                "capture_interval_sec",
                default_value="5.0",
                description="Minimum time between saved frames.",
            ),
            DeclareLaunchArgument(
                "output_directory",
                default_value="~/amr_sweeper_ws/src/layer_4_ai/trashop/captured_images",
                description="Directory where captured images are written.",
            ),
            Node(
                package="trashop",
                executable="tools_camera_capture_node.py",
                name="tools_camera_capture_node",
                output="screen",
                parameters=[
                    {
                        "image_topic": LaunchConfiguration("image_topic"),
                        "capture_interval_sec": LaunchConfiguration("capture_interval_sec"),
                        "output_directory": LaunchConfiguration("output_directory"),
                    }
                ],
            ),
        ]
    )
