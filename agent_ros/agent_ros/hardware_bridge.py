import time
import rclpy
import torch
import os
import gymnasium as gym
import numpy as np
from collections import deque
from typing import Dict, Tuple, List
from scipy.spatial.transform import Rotation as R

from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

from std_msgs.msg import Bool
from std_msgs.msg import Float32
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu, JointState
from nav_msgs.msg import Odometry

from agent_ros_interfaces.msg import Action

from omegaconf import OmegaConf

from ddiffpg.utils.torch_util import add_embedding
from ddiffpg.utils.common import load_class_from_path, ObservationTracker
from ddiffpg.algo import alg_name_to_path

import diffusion_controller
from diffusion_controller.utils.model_util import load_model
from diffusion_controller.utils.action_util import EMA
from diffusion_controller.wrappers.env_wrapper import EnvWrapper


class HardwareBridge(Node):
    def __init__(self):
        super().__init__("hardware_bridge")

        self.declare_parameter("agent_path", "")
        self._agent_path: str = (
            self.get_parameter("agent_path").get_parameter_value().string_value
        )
        self.declare_parameter("model_name", "model")
        self._model_name: str = (
            self.get_parameter("model_name").get_parameter_value().string_value
        )
        self.declare_parameter("device", "cpu")
        self._device: str = (
            self.get_parameter("device").get_parameter_value().string_value
        )

        self.declare_parameter("max_wheel_rps", 0.1)
        self._max_wheel_rps: float = (
            self.get_parameter("max_wheel_rps").get_parameter_value().double_value
        )
        self.declare_parameter(
            "wheel_names", ["front_left", "front_right", "rear_left", "rear_right"]
        )
        self._wheel_names: List[str] = (
            self.get_parameter("wheel_names").get_parameter_value().string_array_value
        )
        # TODO(sanitize-names): filter out empty values and duplicates
        if not self._wheel_names:
            raise ValueError("Invalid parameter 'wheel_names', must not be empty.")
        if len(self._wheel_names) != 4:
            raise ValueError(
                f"Invalid size of parameter 'wheel_names': {len(self._wheel_names)}. Must contain 4 names according to the Orpheus chassis model."
            )

        self.declare_parameter("action_period_seconds", 0.05)
        self._action_period: float = (
            self.get_parameter("action_period_seconds")
            .get_parameter_value()
            .double_value
        )
        self.declare_parameter("action_ema_beta", 0.3)
        self._action_ema_beta: float = (
            self.get_parameter("action_ema_beta").get_parameter_value().double_value
        )
        self.declare_parameter("log_inference_time", False)
        self._log_inference_time: bool = (
            self.get_parameter("log_inference_time").get_parameter_value().bool_value
        )
        self.declare_parameter("override_action_ema", False)
        self._override_action_ema: bool = (
            self.get_parameter("override_action_ema").get_parameter_value().bool_value
        )
        self.declare_parameter("use_learned_mode_embedding", False)
        self._use_learned_mode_embedding: bool = (
            self.get_parameter("use_learned_mode_embedding")
            .get_parameter_value()
            .bool_value
        )

        self.get_logger().info(
            f"Configured params:\n\tagent: '{self._agent_path}/models/{self._model_name}.pth', inference device: {self._device}, "
            f"max wheel speed: {self._max_wheel_rps} RPS, wheel names: {self._wheel_names}, action period: {self._action_period} s, "
            f"action EMA beta override: {self._action_ema_beta if self._override_action_ema else None}, "
            f"learned mode embedding: {self._use_learned_mode_embedding}"
        )

        # TODO(multithreadding): do we need to explicitly mutex data shared between groups or is this guaranteed implicitly?
        data_cb_group = MutuallyExclusiveCallbackGroup()
        inference_cb_group = MutuallyExclusiveCallbackGroup()

        self.get_logger().info("Initializing observation subscribers.")
        self.joint_state_subscription = self.create_subscription(
            JointState,
            "joint_states",
            self.joint_states_callback,
            10,
            callback_group=data_cb_group,
        )
        self.imu_subscription = self.create_subscription(
            Imu, "imu", self.imu_callback, 10, callback_group=data_cb_group
        )
        self.cmd_vel_subscription = self.create_subscription(
            Twist, "cmd_vel", self.cmd_vel_callback, 10, callback_group=data_cb_group
        )
        self.odometry_subscription = self.create_subscription(
            Odometry,
            "odometry",
            self.odometry_callback,
            10,
            callback_group=data_cb_group,
        )

        self.get_logger().info("Initializing miscellaneous subscribers.")
        self.reset_subscription = self.create_subscription(
            Bool, "reset", self.reset_callback, 10, callback_group=data_cb_group
        )
        self.reset_subscription = self.create_subscription(
            Bool, "enable", self.enable_callback, 10, callback_group=data_cb_group
        )

        self.get_logger().info(
            "Initializing action and individual wheel speed publishers."
        )
        self.action_publisher = self.create_publisher(Action, "action", 10)
        self.wheel_publishers = dict()
        for name in self._wheel_names:
            self.wheel_publishers[name] = self.create_publisher(
                Float32, f"output_{name}_speed", 10
            )

        self.get_logger().info("Initializing inference timer.")
        self.inference_timer = self.create_timer(
            self._action_period,
            self.inference_callback,
            callback_group=inference_cb_group,
        )

        self._joint_states = JointState()
        self._imu = Imu()
        self._cmd_vel = Twist()
        self._odometry = Odometry()
        self._enable = Bool()

        self._last_action = np.zeros(4)

        self._inference_max: int = 0

        # FIXME(effort): Scaling value was roughly estimated experimentally to match the ctrl-limited data from simulation.
        # decide at which stage is the conversion actually going to be made (wrapper?,kinematics?,here?),
        # and what actual units/values we're going to use (current?, torque?).
        self._effort_current_max_inv: float = 1 / 160

        self._initialized: bool = False
        self._joint_states_initialized: bool = False
        self._imu_initialized: bool = False
        self._cmd_vel_initialized: bool = False
        self._odometry_initialized: bool = False
        self._last_received_enable = time.time_ns()
        self._enable_timeout_ns: int = int(1e9)

        self.get_logger().info("Initializing agent.")
        self.load_agent()
        self.get_logger().info("Agent initialized.")

    @property
    def initialized(self) -> bool:
        if not self._initialized:
            self._initialized = (
                self._joint_states_initialized
                and self._imu_initialized
                and self._cmd_vel_initialized
                and self._odometry_initialized
            )
            if self._initialized:
                obs, _, obs_valid = self.get_obs()
                self.obs_tracker.reset(
                    obs["observation"] if obs_valid else np.zeros(self.agent.obs_dim)
                )
        return self._initialized

    @property
    def enable(self) -> bool:
        if (time.time_ns() - self._last_received_enable) >= self._enable_timeout_ns:
            return False
        return self._enable.data

    @property
    def roll_pitch(self) -> Tuple[float, float]:
        roll, pitch, _ = (
            R.from_quat(
                [
                    self._imu.orientation.w,
                    self._imu.orientation.x,
                    self._imu.orientation.y,
                    self._imu.orientation.z,
                ],
                scalar_first=True,
            )
            .as_euler("xyz", degrees=False)
            .tolist()
        )
        return roll, pitch

    @property
    def angular_velocity(self) -> np.ndarray:
        return np.array(
            [
                self._imu.angular_velocity.x,
                self._imu.angular_velocity.y,
                self._imu.angular_velocity.z,
            ]
        )

    @property
    def joint_velocity(self) -> np.ndarray:
        return np.array(
            [
                self._joint_states.velocity[
                    self._joint_states.name.index(self._wheel_names[0])
                ],
                self._joint_states.velocity[
                    self._joint_states.name.index(self._wheel_names[1])
                ],
                self._joint_states.velocity[
                    self._joint_states.name.index(self._wheel_names[2])
                ],
                self._joint_states.velocity[
                    self._joint_states.name.index(self._wheel_names[3])
                ],
            ]
        )

    @property
    def joint_effort(self) -> np.ndarray:
        return np.array(
            [
                self._joint_states.effort[
                    self._joint_states.name.index(self._wheel_names[0])
                ],
                self._joint_states.effort[
                    self._joint_states.name.index(self._wheel_names[1])
                ],
                self._joint_states.effort[
                    self._joint_states.name.index(self._wheel_names[2])
                ],
                self._joint_states.effort[
                    self._joint_states.name.index(self._wheel_names[3])
                ],
            ]
        )

    @property
    def linear_acceleration(self) -> np.ndarray:
        return np.array(
            [
                self._imu.linear_acceleration.x,
                self._imu.linear_acceleration.y,
                self._imu.linear_acceleration.z,
            ]
        )

    @property
    def achieved_goal(self) -> np.ndarray:
        return np.array(
            [self._odometry.twist.twist.linear.x, self._odometry.twist.twist.angular.z]
        )

    @property
    def desired_goal(self) -> np.ndarray:
        return np.array([self._cmd_vel.linear.x, self._cmd_vel.angular.z])

    def joint_states_callback(self, msg):
        self._joint_states = msg
        self._joint_states_initialized = True

    def imu_callback(self, msg):
        self._imu = msg
        # NOTE: Make sure the input quaternion data is always valid.
        if (
            not self._imu.orientation.w
            and not self._imu.orientation.x
            and not self._imu.orientation.y
            and not self._imu.orientation.z
        ):
            self._imu.orientation.w = 1.0
        self._imu_initialized = True

    def cmd_vel_callback(self, msg):
        self._cmd_vel = msg
        self._cmd_vel_initialized = True

    def odometry_callback(self, msg):
        self._odometry = msg
        self._odometry_initialized = True

    def reset_callback(self, msg):
        if msg.data:
            self._inference_max = 0
            if self.initialized:
                obs, _, obs_valid = self.get_obs()
                self.obs_tracker.reset(
                    obs["observation"] if obs_valid else np.zeros(self.agent.obs_dim)
                )
            self.action_ema.reset()
            if self.is_transformer_policy():
                self._target_horizon_len = 0

    def enable_callback(self, msg):
        self._enable = msg
        self._last_received_enable = time.time_ns()

    def inference_callback(self):
        if not self.initialized:
            self.get_logger().warn(
                f"Some observation data has not yet been received: {self._joint_states_initialized=}, {self._imu_initialized=}, {self._cmd_vel_initialized=}, {self._odometry_initialized=}.",
                throttle_duration_sec=1.0,
            )
            return

        obs, obs_hist, obs_valid = self.get_obs()
        if not obs_valid:
            return

        if self.enable and np.any(obs["desired_goal"]):
            if self._log_inference_time:
                start = time.time_ns()
                action = self.agent_action(obs["observation"], obs_hist)
                inference_millis = int(round((time.time_ns() - start) * 1e-6))
                if inference_millis > self._inference_max:
                    self._inference_max = inference_millis
                self.get_logger().info(
                    f"inference time: {inference_millis} milliseconds (total max: {self._inference_max})"
                )
            else:
                action = self.agent_action(obs["observation"], obs_hist)
            action = self.action_ema.update(action)
        else:
            action = np.zeros_like(self._last_action)
            if self.is_transformer_policy():
                self._target_horizon_len = 0

        self._last_action = action

        action_msg = Action()
        action_msg.header.stamp = self.get_clock().now().to_msg()
        action_msg.name.append(self._wheel_names[0])
        action_msg.name.append(self._wheel_names[1])
        action_msg.name.append(self._wheel_names[2])
        action_msg.name.append(self._wheel_names[3])
        action_msg.value.append(action[0])
        action_msg.value.append(action[1])
        action_msg.value.append(action[2])
        action_msg.value.append(action[3])
        self.action_publisher.publish(action_msg)

        if self.enable:
            speed = np.clip(
                action * self._speed_limit, -self._max_wheel_rps, self._max_wheel_rps
            )
            speed_msg = Float32()
            for idx, name in enumerate(self._wheel_names):
                speed_msg.data = float(speed[idx])
                self.wheel_publishers[name].publish(speed_msg)

    def get_obs(self) -> Tuple[Dict[str, np.ndarray], np.ndarray, bool]:
        if any(n not in self._joint_states.name for n in self._wheel_names):
            self.get_logger().warn(
                "Could not acquire valid observation data.", throttle_duration_sec=1.0
            )
            return {}, np.array(0), False

        # TODO(deepcopy): check if we shouldn't make copies of all data here to avoid unexpected changes
        # TODO(obs-config): implement support for settings from the environment config as necessary
        position = self.roll_pitch
        velocity = np.concatenate([self.angular_velocity, self.joint_velocity])
        torque = np.clip(self.joint_effort * self._effort_current_max_inv, -1.0, 1.0)
        acceleration = self.linear_acceleration
        action = self._last_action
        goal_direction = self.desired_goal - self.achieved_goal
        goal = (
            goal_direction
            if self.agent.cfg.env.use_goal_direction_in_observation
            else self.desired_goal
        )

        if int(os.getenv("DEBUG", "0")) == 1:
            self.get_logger().info(
                f"\n\tpositions:      {[f'{p:.9f}' for p in position]}"
                f"\n\tvelocities:     {[f'{v:.9f}' for v in velocity]}"
                f"\n\ttorques:        {[f'{t:.9f}' for t in torque]}"
                f"\n\taccelerations:  {[f'{a:.9f}' for a in acceleration]}"
                f"\n\taction:         {[f'{a:.9f}' for a in action]}"
                f"\n\tgoal direction: {[f'{gd:.9f}' for gd in goal_direction]}"
                f"\n\tgoal achieved:  {[f'{v:.9f}' for v in self.achieved_goal]}"
                f"\n\tgoal desired:   {[f'{g:.9f}' for g in self.desired_goal]}"
            )

        obs = {
            "observation": np.concatenate(
                [position, velocity, torque, acceleration, action, goal]
            ),
            "achieved_goal": self.achieved_goal,
            "desired_goal": self.desired_goal,
        }
        return obs, self.obs_tracker.update(obs["observation"]), True

    def is_multimodal_policy(self) -> bool:
        return self.agent.cfg.algo.name in ["DDiffPG", "DTDiffPG"]

    def is_transformer_policy(self) -> bool:
        return self.agent.cfg.algo.name in ["DTDiffPG", "TDIPO"]

    def agent_action(self, obs, obs_hist) -> np.ndarray:
        obs = torch.tensor(
            obs, device=self.agent.cfg.device, dtype=torch.float32
        ).unsqueeze(0)
        obs_hist = (
            torch.tensor(obs_hist, device=self.agent.cfg.device, dtype=torch.float32)
            if self.agent.cfg.use_obs_history
            else None
        )
        if self.is_multimodal_policy():
            obs = add_embedding(
                obs,
                self.agent.embedder(obs).squeeze()
                if self.agent.cfg.algo.use_embedding
                and self.agent.cfg.eval_use_learned_embedding
                else torch.zeros(
                    self.agent.cfg.algo.embedding_dim, device=self.agent.cfg.device
                ),
            )
        if self.is_transformer_policy():
            if self._target_horizon_len <= 0:
                action = self.agent.get_actions(obs, obs_hist, sample=False).detach()
                # generate actions according to prediction type (as in diffusion_policy)
                if self.agent.cfg.algo.predict_only_future_actions:
                    # (B, T, action_dim) -> (T, B, action_dim)
                    self._actions.extend(action.transpose(0, 1))
                else:
                    start = self.agent.cfg.observation_history_len - 1
                    end = start + self.agent.cfg.algo.target_horizon_len
                    # (B, T, action_dim) -> (T, B, action_dim)
                    self._actions.extend(action[:, start:end].transpose(0, 1))
                self._target_horizon_len = self.agent.cfg.algo.target_horizon_len
            assert len(self._actions) != 0
            action = self._actions.popleft()
            self._target_horizon_len -= 1
        else:
            action = self.agent.get_actions(obs, obs_hist, sample=False).detach()
        return action.mean(dim=0).cpu().numpy()

    def load_agent(self) -> None:
        cfg = OmegaConf.load(f"{self._agent_path}/.hydra/config.yaml")
        cfg.artifact = f"{self._agent_path}/models/{self._model_name}.pth"
        cfg.device = self._device
        cfg.eval_use_learned_embedding = self._use_learned_mode_embedding
        if self._override_action_ema:
            cfg.eval_action_ema_beta = self._action_ema_beta
        self.get_logger().info(f"Using torch device: {cfg.device}")
        self.get_logger().info(
            f"Using learned mode embedding: {cfg.eval_use_learned_embedding}"
        )
        self.get_logger().info(f"Using action EMA beta: {cfg.eval_action_ema_beta}")

        # TODO(simulation): we should decouple the actual hardware deployment from simulation dependencies
        dummy_env = gym.make(cfg.env.name)
        self.obs_tracker = ObservationTracker(
            dummy_env.observation_space["observation"],
            cfg.observation_history_len,
            eval_mode=True,
        )
        self.action_ema = EMA(
            dummy_env.action_space,
            cfg.eval_action_ema_beta,
            horizon_steps=2 * cfg.observation_history_len,
        )

        algo_name = cfg.algo.name
        if "Agent" not in algo_name:
            algo_name = "Agent" + algo_name
        self.get_logger().info(f"Creating '{algo_name}' agent.")
        agent_class = load_class_from_path(algo_name, alg_name_to_path[algo_name])
        self.agent = agent_class(
            env=EnvWrapper(
                gym.make_vec(cfg.env.name, render_mode="rgb_array"),
                observation_history_len=cfg.observation_history_len,
                action_ema_beta=cfg.action_ema_beta,
                use_observation_history=cfg.use_obs_history,
                eval_mode=True,
                device=cfg.device,
            ),
            cfg=cfg,
        )
        load_model(self.agent.actor, "actor", cfg)
        if cfg.algo.obs_norm:
            load_model(self.agent.obs_rms, "obs_rms", cfg)
        if self.is_multimodal_policy() and cfg.algo.use_embedding:
            load_model(self.agent.embedder, "embedder", cfg)

        self._speed_limit: float = cfg.env.velocity_limit / (2.0 * np.pi)
        # NOTE: Additional helpers for transformer policies, we are working only with
        # a single env syntax here, so this is greatly simplified.
        # sequence of batched actions of shape (B, action_dim)
        self._actions = deque(
            [],
            maxlen=cfg.algo.target_horizon_len if self.is_transformer_policy() else 1,
        )
        self._target_horizon_len: int = 0

        self.get_logger().info("Inference warm-up - loading agent into memory.")
        self.agent_action(
            np.zeros(self.agent.obs_dim),
            np.expand_dims(np.zeros(self.agent.obs_hist_dim), axis=0),
        )


def main(args=None):
    rclpy.init(args=args)
    hardware_bridge = HardwareBridge()
    executor = MultiThreadedExecutor()
    executor.add_node(hardware_bridge)
    executor.spin()
    hardware_bridge.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
