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
    agent_model_name = LaunchConfiguration("agent_model_name")
    device = LaunchConfiguration("device")

    # Process launch variables
    indexed_robot_name = (
        [robot_name, "_", robot_number]
        if robot_number.perform(context)
        else [robot_name]
    )
    front_left_wheel_name = indexed_robot_name + ["_front_left_wheel_joint"]
    rear_left_wheel_name = indexed_robot_name + ["_back_left_wheel_joint"]
    front_right_wheel_name = indexed_robot_name + ["_front_right_wheel_joint"]
    rear_right_wheel_name = indexed_robot_name + ["_back_right_wheel_joint"]

    # Actions - nodes
    hardware_bridge_node = Node(
        package="agent_ros",
        namespace=indexed_robot_name + ["/chassis"],
        executable="hardware_bridge_node",
        name="hardware_bridge_node",
        parameters=[
            {"agent_path": agent_path},
            {"model_name": agent_model_name},
            {"device": device},
            {"max_wheel_rps": 3.0},
            {
                "wheel_names": [
                    front_left_wheel_name,
                    front_right_wheel_name,
                    rear_left_wheel_name,
                    rear_right_wheel_name,
                ]
            },
            {"action_period_seconds": 0.05},
            {"action_ema_beta": 0.7},
            {"log_inference_time": False},
            {"override_action_ema": False},
            {"use_learned_mode_embedding": True},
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
            (
                ["output_"] + front_left_wheel_name + ["_speed"],
                "left_side/front_wheel_target_speed",
            ),
            (
                ["output_"] + front_right_wheel_name + ["_speed"],
                "right_side/front_wheel_target_speed",
            ),
            (
                ["output_"] + rear_left_wheel_name + ["_speed"],
                "left_side/rear_wheel_target_speed",
            ),
            (
                ["output_"] + rear_right_wheel_name + ["_speed"],
                "right_side/rear_wheel_target_speed",
            ),
        ],
    )
    static_odometry_node = Node(
        package="odometry_filter",
        namespace=indexed_robot_name + ["/chassis"],
        executable="static_odometry_node",
        name="static_odometry_node",
        parameters=[{"joint_velocity_threshold": 0.2}],
        remappings=[
            ("input_odometry", "odometry"),
            ("output_odometry", "odometry_static"),
        ],
    )

    # Actions - handlers
    hardware_bridge_exit_event_handler = RegisterEventHandler(
        event_handler=OnProcessExit(
            target_action=hardware_bridge_node,
            on_exit=[EmitEvent(event=Shutdown(reason="hardware bridge node exited"))],
        )
    )

    # Return description
    return [
        LaunchDescription(
            [
                hardware_bridge_node,
                static_odometry_node,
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
                name="robot_number",
                default_value="",
                description='Robot number, which will be appended to the robot name if specified ("<name>_<number>").',
            ),
            DeclareLaunchArgument(
                name="agent_path",
                description="Path to the agent data folder.",
            ),
            DeclareLaunchArgument(
                name="agent_model_name",
                default_value="model",
                description="Model weights file name.",
            ),
            DeclareLaunchArgument(
                name="device",
                default_value="cpu",
                description="Inference device.",
            ),
            # Perform the launch setup
            OpaqueFunction(function=launch_setup),
        ]
    )
