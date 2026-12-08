"""Launch the ASURT CARLA skidpad path planner node."""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription  # type: ignore[attr-defined]
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:  # pylint: disable=invalid-name
    """Launch SkidPadPathPlannerNode with config/params.yaml."""
    default_config = os.path.join(
        get_package_share_directory("planning_skidpad"),
        "config",
        "params.yaml",
    )
    params_arg = DeclareLaunchArgument(
        "params_file",
        default_value=default_config,
        description="Path to the ROS 2 parameters file for SkidPadPathPlannerNode.",
    )
    skidpad_node = Node(
        package="planning_skidpad",
        executable="SkidPadPathPlannerNode",
        name="skidPadPathPlannerNode",
        output="screen",
        parameters=[LaunchConfiguration("params_file")],
    )
    return LaunchDescription([params_arg, skidpad_node])
