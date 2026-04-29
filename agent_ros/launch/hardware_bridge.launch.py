# Launch file to start the RL agent interface bridge for the OrpheusXR robot.
# Intended to be launched after the robot system boot.
#
# Created by Tomas on 24.04.2026
#

from launch import LaunchDescription, LaunchContext, LaunchDescriptionEntity
from launch.actions import (
    DeclareLaunchArgument,
    RegisterEventHandler,
    EmitEvent,
    OpaqueFunction,
)
from launch.substitutions import LaunchConfiguration
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown

from launch_ros.actions import Node

from typing import Optional, List


def launch_setup(context: LaunchContext) -> Optional[List[LaunchDescriptionEntity]]:
    # Create the launch configuration variables
    robot_model = LaunchConfiguration("robot_model")
    robot_name = LaunchConfiguration("robot_name")
    robot_number = LaunchConfiguration("robot_number")

    agent_path = LaunchConfiguration("agent_path")
    model_name = LaunchConfiguration("model_name")
    device = LaunchConfiguration("device")

    # Process launch variables
    indexed_robot_name = (
        [robot_name, "_", robot_number]
        if robot_number.perform(context)
        else [robot_name]
    )

    # Actions - nodes
    hardware_bridge_node = Node(
        package="agent_ros",
        namespace=indexed_robot_name + ["/chassis"],
        executable="hardware_bridge_node",
        name="hardware_bridge_node",
        parameters=[
            {"agent_path": agent_path},
            {"model_name": model_name},
            {"device": device},
        ],
        remappings=[
            ("imu", ["/"] + indexed_robot_name + ["/sensors/xsens_integrated/imu"]),
            (
                "odometry",
                ["/"] + indexed_robot_name + ["/localization/ekf/odometry/local"],
            ),
            ("reset", "drive/reset"),
            ("enable", "agent/enable"),
            ("action", "agent/action"),
            ("output_left_front_speed", "left_side/front_wheel_target_speed"),
            ("output_right_front_speed", "right_side/front_wheel_target_speed"),
            ("output_left_rear_speed", "left_side/rear_wheel_target_speed"),
            ("output_right_rear_speed", "right_side/rear_wheel_target_speed"),
        ],
    )

    # Actions - handlers
    hardware_bridge_exit_event_handler = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=hardware_bridge_node,
            on_exit=[
                EmitEvent(event=Shutdown(reason="robot state publisher node exited"))
            ],
        )
    )

    # Return description
    return [
        LaunchDescription(
            [
                hardware_bridge_node,
                hardware_bridge_exit_event_handler,
            ]
        )
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            # Declare the launch arguments
            DeclareLaunchArgument(
                name="robot_model",
                choices=["orpheusxr"],
                description="Robot model type, which defines its path in models.",
            ),
            DeclareLaunchArgument(
                name="robot_name",
                default_value=LaunchConfiguration("robot_model"),
                description='Robot name (ex: "robot", default is the robot model).',
            ),
            DeclareLaunchArgument(
                name="agent_path",
                description="Path to the agent data folder.",
            ),
            DeclareLaunchArgument(
                name="model_name",
                default_value="model",
                description="Model weights file name.",
            ),
            DeclareLaunchArgument(
                name="device",
                default_value="cpu",
                description="Inference device.",
            ),
            DeclareLaunchArgument(
                name="robot_number",
                default_value="",
                description='Robot number, which will be appended to the robot name if specified ("<name>_<number>").',
            ),
            # Perform the launch setup
            OpaqueFunction(function=launch_setup),
        ]
    )
