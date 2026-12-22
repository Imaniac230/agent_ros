import time
import rclpy
import atomics
import torch
import gymnasium as gym
import numpy as np
from threading import Thread, Lock
from collections import deque
from rclpy.node import Node

from std_msgs.msg import Float32, Bool
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu

from omegaconf import OmegaConf

from ddiffpg.utils.torch_util import add_embedding
from ddiffpg.utils.common import load_class_from_path, ObservationTracker
from ddiffpg.algo import alg_name_to_path

import diffusion_controller
from diffusion_controller.utils.model_util import load_model
from diffusion_controller.utils.action_util import EMA
from diffusion_controller.wrappers.env_wrapper import EnvWrapper
from diffusion_controller.env.locomotion.goal_reaching_env import (
    differential_goal_sampler,
)

from spinningup_rl.sac import MLPActorCritic, ReplayBuffer
from spinningup_rl.gpt2 import GPTConfig

import matplotlib.pyplot as plt
from PIL import Image


class MujocoBridge(Node):
    def __init__(self):
        super().__init__("mujoco_bridge")

        self.declare_parameter("agent_path", "")
        self._agent_path: str = (
            self.get_parameter("agent_path").get_parameter_value().string_value
        )
        self.declare_parameter("model_name", "model")
        self._model_name: str = (
            self.get_parameter("model_name").get_parameter_value().string_value
        )
        self.declare_parameter("multi_env", True)
        self._multi_env: bool = (
            self.get_parameter("multi_env").get_parameter_value().bool_value
        )
        self.declare_parameter("observation_history", 1)
        self._observation_history: int = (
            self.get_parameter("observation_history")
            .get_parameter_value()
            .integer_value
        )
        self.declare_parameter("random_terrain_reset", False)
        self._random_terrain_reset: bool = (
            self.get_parameter("random_terrain_reset").get_parameter_value().bool_value
        )
        self.declare_parameter("device", "cpu")
        self._device: str = (
            self.get_parameter("device").get_parameter_value().string_value
        )
        self.declare_parameter("log_inference_time", False)
        self._log_inference_time: bool = (
            self.get_parameter("log_inference_time").get_parameter_value().bool_value
        )
        self.declare_parameter("debug_wheel_controller", False)
        self._debug_wheel_controller: bool = (
            self.get_parameter("debug_wheel_controller")
            .get_parameter_value()
            .bool_value
        )
        self.declare_parameter("override_velocity_limits", False)
        self._override_limits: bool = (
            self.get_parameter("override_velocity_limits")
            .get_parameter_value()
            .bool_value
        )
        self.declare_parameter("override_action_ema", False)
        self._override_action_ema: bool = (
            self.get_parameter("override_action_ema").get_parameter_value().bool_value
        )
        self.declare_parameter("velocity_limit", 3.0 * 2.0 * np.pi)
        self._velocity_limit: float = (
            self.get_parameter("velocity_limit").get_parameter_value().double_value
        )
        self.declare_parameter("velocity_ramp_step", 5.0 * 2.0 * np.pi)
        self._velocity_ramp_step: float = (
            self.get_parameter("velocity_ramp_step").get_parameter_value().double_value
        )
        self.declare_parameter("action_ema_beta", 0.3)
        self._action_ema_beta: float = (
            self.get_parameter("action_ema_beta").get_parameter_value().double_value
        )
        self.declare_parameter("use_learned_mode_embedding", False)
        self._use_learned_mode_embedding: bool = (
            self.get_parameter("use_learned_mode_embedding")
            .get_parameter_value()
            .bool_value
        )
        self.declare_parameter("visualize_velocities", False)
        self._visualize_velocities: bool = (
            self.get_parameter("visualize_velocities").get_parameter_value().bool_value
        )

        self._fl_lock = Lock()
        self._front_left_speed: float = 0.0
        self._fr_lock = Lock()
        self._front_right_speed: float = 0.0
        self._rl_lock = Lock()
        self._rear_left_speed: float = 0.0
        self._rr_lock = Lock()
        self._rear_right_speed: float = 0.0
        self._cmd_vel_lock = Lock()
        self._cmd_vel = Twist()

        self._reset_env: atomics.UINT = atomics.atomic(width=1, atype=atomics.UINT)
        self._reset_env.store(int(False))

        self._mj_imu_lock = Lock()
        self._mj_imu = Imu()

        self._mj_wheels_lock = Lock()
        self._mj_fl_spd = Float32()
        self._mj_fr_spd = Float32()
        self._mj_rl_spd = Float32()
        self._mj_rr_spd = Float32()
        self._mj_fl_trq = Float32()
        self._mj_fr_trq = Float32()
        self._mj_rl_trq = Float32()
        self._mj_rr_trq = Float32()

        self._controller_debug_lock = Lock()
        self._target_fl_spd = Float32()
        self._target_fr_spd = Float32()
        self._target_rl_spd = Float32()
        self._target_rr_spd = Float32()
        self._fl_spd_diff = Float32()
        self._fr_spd_diff = Float32()
        self._rl_spd_diff = Float32()
        self._rr_spd_diff = Float32()

        self._goal_diff_lock = Lock()
        self._goal_diff = Twist()

        self.get_logger().info(
            "Initializing target wheel speed subscribers from analytical kinematics."
        )
        self.front_left_subscription = self.create_subscription(
            Float32,
            "chassis/left_side/front_wheel_target_speed",
            self.front_left_callback,
            10,
        )
        self.front_right_subscription = self.create_subscription(
            Float32,
            "chassis/right_side/front_wheel_target_speed",
            self.front_right_callback,
            10,
        )
        self.rear_left_subscription = self.create_subscription(
            Float32,
            "chassis/left_side/rear_wheel_target_speed",
            self.rear_left_callback,
            10,
        )
        self.rear_right_subscription = self.create_subscription(
            Float32,
            "chassis/right_side/rear_wheel_target_speed",
            self.rear_right_callback,
            10,
        )
        self.get_logger().info("Initializing twist subscriber for agent kinematics.")
        self.cmd_vel_subscription = self.create_subscription(
            Twist, "chassis/cmd_vel", self.cmd_vel_callback, 10
        )

        self.get_logger().info(
            "Initializing bool subscriber for environment resetting."
        )
        self.reset_subscription = self.create_subscription(
            Bool, "chassis/drive/reset", self.reset_callback, 10
        )

        self.get_logger().info("Initializing IMU publisher from MuJoCo data.")
        self.mj_imu_publisher = self.create_publisher(Imu, "sensors/mujoco/imu", 10)
        self.mj_imu_timer = self.create_timer(0.0025, self.mj_imu_callback)

        self.get_logger().info("Initializing wheels publishers from MuJoCo data.")
        self.mj_fl_spd_publisher = self.create_publisher(
            Float32, "mujoco/left_side/front_wheel_speed", 10
        )
        self.mj_fr_spd_publisher = self.create_publisher(
            Float32, "mujoco/right_side/front_wheel_speed", 10
        )
        self.mj_rl_spd_publisher = self.create_publisher(
            Float32, "mujoco/left_side/rear_wheel_speed", 10
        )
        self.mj_rr_spd_publisher = self.create_publisher(
            Float32, "mujoco/right_side/rear_wheel_speed", 10
        )
        self.mj_fl_trq_publisher = self.create_publisher(
            Float32, "mujoco/left_side/front_wheel_torque", 10
        )
        self.mj_fr_trq_publisher = self.create_publisher(
            Float32, "mujoco/right_side/front_wheel_torque", 10
        )
        self.mj_rl_trq_publisher = self.create_publisher(
            Float32, "mujoco/left_side/rear_wheel_torque", 10
        )
        self.mj_rr_trq_publisher = self.create_publisher(
            Float32, "mujoco/right_side/rear_wheel_torque", 10
        )
        self.mj_wheels_timer = self.create_timer(0.05, self.mj_wheels_callback)

        self.target_fl_spd_publisher = self.create_publisher(
            Float32, "mujoco/left_side/front_wheel_target_speed", 10
        )
        self.target_fr_spd_publisher = self.create_publisher(
            Float32, "mujoco/right_side/front_wheel_target_speed", 10
        )
        self.target_rl_spd_publisher = self.create_publisher(
            Float32, "mujoco/left_side/rear_wheel_target_speed", 10
        )
        self.target_rr_spd_publisher = self.create_publisher(
            Float32, "mujoco/right_side/rear_wheel_target_speed", 10
        )
        self.fl_spd_diff_publisher = self.create_publisher(
            Float32, "mujoco/left_side/front_wheel_speed_diff", 10
        )
        self.fr_spd_diff_publisher = self.create_publisher(
            Float32, "mujoco/right_side/front_wheel_speed_diff", 10
        )
        self.rl_spd_diff_publisher = self.create_publisher(
            Float32, "mujoco/left_side/rear_wheel_speed_diff", 10
        )
        self.rr_spd_diff_publisher = self.create_publisher(
            Float32, "mujoco/right_side/rear_wheel_speed_diff", 10
        )
        self.controller_debug_timer = self.create_timer(
            0.1, self.controller_debug_callback
        )

        self.goal_diff_publisher = self.create_publisher(Twist, "mujoco/goal_diff", 10)
        self.goal_diff_timer = self.create_timer(0.1, self.goal_diff_callback)

        self._mujoco_running: atomics.UINT = atomics.atomic(width=1, atype=atomics.UINT)
        self._mujoco_running.store(int(True))
        self._mujoco_thread = Thread(target=self.run_mujoco)
        self._mujoco_thread.start()

        self._inference_max: int = 0

        self._icr: float = 1 / 0.655

        # NOTE: Additional helpers for transformer policies, we are working only with
        # a single env here, so this is greatly simplified.
        # sequence of batched actions of shape (B, action_dim)
        self._actions = deque([], maxlen=1)
        self._target_horizon_len: int = 0

    def __del__(self):
        self._mujoco_running.store(int(False))
        self._mujoco_thread.join()

    def front_left_callback(self, msg):
        with self._fl_lock:
            self._front_left_speed = msg.data

    def front_right_callback(self, msg):
        with self._fr_lock:
            self._front_right_speed = msg.data

    def rear_left_callback(self, msg):
        with self._rl_lock:
            self._rear_left_speed = msg.data

    def rear_right_callback(self, msg):
        with self._rr_lock:
            self._rear_right_speed = msg.data

    def cmd_vel_callback(self, msg):
        with self._cmd_vel_lock:
            self._cmd_vel = msg

    def reset_callback(self, msg):
        self._inference_max = 0
        self._reset_env.store(int(msg.data))

    def mj_imu_callback(self):
        with self._mj_imu_lock:
            self.mj_imu_publisher.publish(self._mj_imu)

    def mj_wheels_callback(self):
        with self._mj_wheels_lock:
            self.mj_fl_spd_publisher.publish(self._mj_fl_spd)
            self.mj_fr_spd_publisher.publish(self._mj_fr_spd)
            self.mj_rl_spd_publisher.publish(self._mj_rl_spd)
            self.mj_rr_spd_publisher.publish(self._mj_rr_spd)
            self.mj_fl_trq_publisher.publish(self._mj_fl_trq)
            self.mj_fr_trq_publisher.publish(self._mj_fr_trq)
            self.mj_rl_trq_publisher.publish(self._mj_rl_trq)
            self.mj_rr_trq_publisher.publish(self._mj_rr_trq)

    def controller_debug_callback(self):
        if self._debug_wheel_controller:
            with self._controller_debug_lock:
                self.target_fl_spd_publisher.publish(self._target_fl_spd)
                self.target_fr_spd_publisher.publish(self._target_fr_spd)
                self.target_rl_spd_publisher.publish(self._target_rl_spd)
                self.target_rr_spd_publisher.publish(self._target_rr_spd)
                self.fl_spd_diff_publisher.publish(self._fl_spd_diff)
                self.fr_spd_diff_publisher.publish(self._fr_spd_diff)
                self.rl_spd_diff_publisher.publish(self._rl_spd_diff)
                self.rr_spd_diff_publisher.publish(self._rr_spd_diff)

    def goal_diff_callback(self):
        with self._goal_diff_lock:
            self.goal_diff_publisher.publish(self._goal_diff)

    def is_multimodal_policy(self, cfg) -> bool:
        return cfg.algo.name in ["DDiffPG", "DTDiffPG"]

    def is_transformer_policy(self, cfg) -> bool:
        return cfg.algo.name in ["DTDiffPG", "TDIPO"]

    def kinematic_action(self, env) -> np.ndarray:
        with self._fl_lock:
            fl = self._front_left_speed
        with self._fr_lock:
            fr = self._front_right_speed
        with self._rl_lock:
            rl = self._rear_left_speed
        with self._rr_lock:
            rr = self._rear_right_speed
        return np.clip(
            2.0 * np.pi * np.array([fl, fr, rl, rr]) / env.unwrapped._velocity_limit,
            -1.0,
            1.0,
        )

    def agent_action(self, cfg, obs, obs_hist, agent) -> np.ndarray:
        obs = torch.tensor(obs, device=cfg.device, dtype=torch.float32).unsqueeze(0)
        obs_hist = (
            torch.tensor(obs_hist, device=cfg.device, dtype=torch.float32)
            if cfg.use_obs_history
            else None
        )
        if self.is_multimodal_policy(cfg):
            obs = add_embedding(
                obs,
                agent.embedder(obs).squeeze()
                if cfg.algo.use_embedding and self._use_learned_mode_embedding
                else torch.zeros(cfg.algo.embedding_dim, device=cfg.device),
            )
        if self.is_transformer_policy(cfg):
            if self._target_horizon_len <= 0:
                action = agent.get_actions(obs, obs_hist, sample=False).detach()
                # generate actions according to prediction type (as in diffusion_policy)
                if cfg.algo.predict_only_future_actions:
                    # (B, T, action_dim) -> (T, B, action_dim)
                    self._actions.extend(action.transpose(0, 1))
                else:
                    start = cfg.observation_history_len - 1
                    end = start + cfg.algo.target_horizon_len
                    # (B, T, action_dim) -> (T, B, action_dim)
                    self._actions.extend(action[:, start:end].transpose(0, 1))
                self._target_horizon_len = cfg.algo.target_horizon_len
            assert len(self._actions) != 0
            action = self._actions.popleft()
            self._target_horizon_len -= 1
        else:
            action = agent.get_actions(obs, obs_hist, sample=False).detach()
        return action.mean(dim=0).cpu().numpy()

    def set_target_observation(self, obs, cfg):
        with self._cmd_vel_lock:
            obs["desired_goal"] = [
                self._cmd_vel.linear.x,
                self._cmd_vel.angular.z,
            ]
        if cfg is None or cfg.env.use_goal_direction_in_observation:
            obs["observation"][-2:] = obs["desired_goal"] - obs["achieved_goal"]
        else:
            obs["observation"][-2:] = obs["desired_goal"]

    def set_imu_data(self, env):
        position = env.unwrapped.data.qpos.flat.copy()[3:-4]
        # position = env.unwrapped.data.xquat.copy()[1]

        velocity = env.unwrapped.data.qvel.flat.copy()[3:-4]
        # velocity = env.unwrapped.data.cvel.copy()[1][:3]

        # without gravity (and other external forces?)
        # acceleration = env.unwrapped.data.qacc.flat.copy()[:3]
        # including gravity (and other external forces?)
        acceleration = env.unwrapped.data.cacc.copy()[1][-3:]
        acceleration = env.unwrapped.base_transform[0:3, 0:3].T @ acceleration

        # overwrite raw mujoco data with noised observations
        # obs = env.unwrapped._get_obs(np.zeros(4))["observation"]
        # position = obs[0:2]
        # velocity = obs[2:5]
        # acceleration = obs[13:16]

        with self._mj_imu_lock:
            self._mj_imu.orientation.w = position[0]
            self._mj_imu.orientation.x = position[1]
            self._mj_imu.orientation.y = position[2]
            self._mj_imu.orientation.z = position[3]
            self._mj_imu.angular_velocity.x = velocity[0]
            self._mj_imu.angular_velocity.y = velocity[1]
            self._mj_imu.angular_velocity.z = velocity[2]
            self._mj_imu.linear_acceleration.x = acceleration[0]
            self._mj_imu.linear_acceleration.y = acceleration[1]
            self._mj_imu.linear_acceleration.z = acceleration[2]

    def set_wheels_data(self, env):
        speed = env.unwrapped.data.qvel.flat.copy()[-4:] / (2.0 * np.pi)

        # clamped ctrlrange before gearing
        torque = env.unwrapped.data.actuator_force.flat.copy()
        # full after gearing
        # torque = self.data.qfrc_actuator.flat.copy()
        # exclude torques of base
        # torque = torque[6:]

        # overwrite raw mujoco data with noised observations
        # obs = env.unwrapped._get_obs(np.zeros(4))["observation"]
        # speed = obs[5:9] / (2.0 * np.pi)
        # torque = obs[9:13]

        with self._mj_wheels_lock:
            self._mj_fl_spd.data = speed[0]
            self._mj_fr_spd.data = speed[1]
            self._mj_rl_spd.data = speed[2]
            self._mj_rr_spd.data = speed[3]
            self._mj_fl_trq.data = torque[0]
            self._mj_fr_trq.data = torque[1]
            self._mj_rl_trq.data = torque[2]
            self._mj_rr_trq.data = torque[3]

    def set_debug_vel_data(self, env, action):
        if self._debug_wheel_controller:
            actual = env.unwrapped.data.qvel.flat.copy()[-4:] / (2.0 * np.pi)
            desired = action * env.unwrapped._velocity_limit / (2.0 * np.pi)
            diff = desired - actual
            print(f"desired: {[f'{a:.6f}' for a in desired]}")
            print(f"actual : {[f'{v:.6f}' for v in actual]}")
            print(f"diff   : {[f'{d:.6f}' for d in diff]}")
            with self._controller_debug_lock:
                self._target_fl_spd.data = desired[0]
                self._target_fr_spd.data = desired[1]
                self._target_rl_spd.data = desired[2]
                self._target_rr_spd.data = desired[3]
                self._fl_spd_diff.data = diff[0]
                self._fr_spd_diff.data = diff[1]
                self._rl_spd_diff.data = diff[2]
                self._rr_spd_diff.data = diff[3]

    def set_goal_diff_data(self, diff):
        with self._goal_diff_lock:
            self._goal_diff.linear.x = diff[0]
            self._goal_diff.angular.z = diff[1]

    def run_mujoco(self):
        def manual_goal_sampler(
            np_random=None,
            max_linear: float = 1.0,
            max_angular: float = 2.0,
            lower_bound: float = 0.1,
        ):
            return (np.array([1.0, 0.0]), [True, False, False, False, False, True])

        cfg = None
        if self._agent_path != "" and self._multi_env:
            cfg = OmegaConf.load(f"{self._agent_path}/.hydra/config.yaml")
            cfg.artifact = f"{self._agent_path}/models/{self._model_name}.pth"
            cfg.device = self._device
            self._observation_history = cfg.observation_history_len
            if not self._override_limits:
                self._velocity_limit = cfg.env.velocity_limit
                self._velocity_ramp_step = cfg.env.velocity_ramp_step
            if not self._override_action_ema:
                self._action_ema_beta = cfg.eval_action_ema_beta
        self.get_logger().info(f"Using torch device: {self._device}")

        env = gym.make(
            cfg.env.name if cfg is not None else "OrpheusLocomotion-v0",
            goal_sampler=manual_goal_sampler,
            random_terrain_reset=self._random_terrain_reset,
            velocity_limit=self._velocity_limit,
            velocity_ramp_step=self._velocity_ramp_step,
            random_model_init=False,
            obs_add_random_noise=cfg.env.obs_add_random_noise
            if cfg is not None
            else True,
            render_mode="human",
        )
        observation_space = env.observation_space["observation"]
        obs, _ = env.reset()
        self.set_target_observation(obs, cfg)
        obs_tracker = ObservationTracker(
            observation_space,
            self._observation_history,
            eval_mode=True,
        )
        obs_hist = obs_tracker.reset(obs["observation"])
        action_ema = EMA(
            env.action_space,
            self._action_ema_beta,
            horizon_steps=2 * self._observation_history,
        )

        agent = None
        if self._agent_path != "":
            if cfg is not None:
                # Multi environment models (DDiffPG, SAC, TD3, DIPO, DiffusionQL, ConsistencyAC, DTDiffPG, TDIPO)
                algo_name = cfg.algo.name
                if "Agent" not in algo_name:
                    algo_name = "Agent" + algo_name
                self.get_logger().info(f"Creating '{algo_name}' agent.")
                agent_class = load_class_from_path(
                    algo_name, alg_name_to_path[algo_name]
                )
                agent = agent_class(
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
                load_model(agent.actor, "actor", cfg)
                if cfg.algo.obs_norm:
                    load_model(agent.obs_rms, "obs_rms", cfg)
                if self.is_multimodal_policy(cfg) and cfg.algo.use_embedding:
                    load_model(agent.embedder, "embedder", cfg)
                if self.is_transformer_policy(cfg):
                    self._actions = deque([], maxlen=cfg.algo.target_horizon_len)
            else:
                # Single environment SAC model
                torch.set_float32_matmul_precision("high")
                checkpoint = torch.load(
                    f"{self._agent_path}/models/{self._model_name}.pt",
                    weights_only=False,
                )
                agent = MLPActorCritic(
                    observation_space,
                    env.action_space,
                    gpt_config=GPTConfig(block_size=self._observation_history),
                )
                agent = torch.compile(agent)
                agent.load_state_dict(checkpoint["ac"])
                agent.eval()

        if self._visualize_velocities:
            self.setup_plot(
                cfg.algo.target_horizon_len
                if cfg is not None and self.is_transformer_policy(cfg)
                else 1
            )
            single_step_count: int = 0
            single_step_target_horizon_len: int = 4

        while bool(self._mujoco_running.load()):
            if agent is not None:
                start = time.time_ns()
                if cfg is not None:
                    action = self.agent_action(cfg, obs["observation"], obs_hist, agent)
                else:
                    action = agent.act(
                        torch.tensor(obs["observation"], dtype=torch.float32),
                        torch.tensor(obs_hist, dtype=torch.float32),
                    )
                inference_millis = int(round((time.time_ns() - start) * 1e-6))
                if inference_millis > self._inference_max:
                    self._inference_max = inference_millis
                if self._log_inference_time:
                    print(
                        f"inference time: {inference_millis} milliseconds (total max: {self._inference_max})"
                    )
                if not np.any(obs["desired_goal"]):
                    action = np.zeros_like(action)
            else:
                action = self.kinematic_action(env)
                # NOTE: Scale-up the kinematic action to compensate for the wheel skid losses.
                # This would be implicitly learned by the agent.
                # FIXME(icr): this is only approximate and not completely correct - should be performed
                # directly at the kinematics calculation, since only the angular velocity goal component
                # is scaled
                # action *= self._icr
            action = action_ema.update(action)

            if self._visualize_velocities:
                if cfg is not None and self.is_transformer_policy(cfg):
                    # plot only the full target prediction - first selected action + 3 actions in queue
                    if len(self._actions) == (cfg.algo.target_horizon_len - 1):
                        self.update_plot(
                            np.stack(
                                [action]
                                + [a.squeeze().cpu().numpy() for a in self._actions]
                            )
                            * env.unwrapped._velocity_limit
                            / (2.0 * np.pi)
                        )
                else:
                    if single_step_count == 0:
                        self.update_plot(action[None, :])
                    single_step_count = (
                        single_step_count + 1
                    ) % single_step_target_horizon_len

            # print(f"{[f'{a:.6f}' for a in env.data.qacc.flat.copy()[-4:]]}")
            obs, _, _, _, _ = env.step(action)
            obs_hist = obs_tracker.update(obs["observation"])
            self.set_target_observation(obs, cfg)

            self.set_imu_data(env)
            self.set_wheels_data(env)

            self.set_debug_vel_data(env, action)

            self.set_goal_diff_data(obs["desired_goal"] - obs["achieved_goal"])

            if self._reset_env.load():
                obs, _ = env.reset()
                obs_hist = obs_tracker.reset(obs["observation"])
                action_ema.reset()
                self.set_target_observation(obs, cfg)
                if cfg is not None and self.is_transformer_policy(cfg):
                    self._target_horizon_len = 0

                # if agent is not None
                #     agent.env.env.call("set_target_goal")
                #     goals = np.stack(agent.env.env.call("goal"))
                #     print(f"min linear:  {goals[np.abs(goals[:, 0]).argmin()]}")
                #     print(f"min angular: {goals[np.abs(goals[:, 1]).argmin()]}")
                #     print(
                #         f"below bound: {goals[(np.abs(goals) < 0.1).any(axis=1)].shape[0]}"
                #     )

            # position_q = env.unwrapped.data.qpos.flat.copy()[:-4]
            # position_x = np.concatenate(
            #     [env.unwrapped.data.xpos.copy()[1], env.unwrapped.data.xquat.copy()[1]]
            # )
            # position_diff = np.abs(position_q - position_x)
            # print(f"qpos: {[f'{p:.9f}' for p in position_q]}")
            # print(f"xpos: {[f'{p:.9f}' for p in position_x]}")
            # print(f"pos: {[f'{p:.9f}' for p in position_diff]}")
            # print()
            # velocity_q = env.unwrapped.data.qvel.flat.copy()[:-4]
            # velocity_c = np.concatenate(
            #     [
            #         env.unwrapped.data.cvel.copy()[1][-3:],
            #         env.unwrapped.data.cvel.copy()[1][:3],
            #     ]
            # )
            # velocity_diff = np.abs(velocity_q - velocity_c)
            # print(f"qvel: {[f'{v:.9f}' for v in velocity_q]}")
            # print(f"cvel: {[f'{v:.9f}' for v in velocity_c]}")
            # print(f"vel: {[f'{v:.9f}' for v in velocity_diff]}")
            # print()
            # acceleration_q = env.unwrapped.data.qacc.flat.copy()[:-4]
            # acceleration_c = np.concatenate(
            #     [
            #         env.unwrapped.data.cacc.copy()[1][-3:],
            #         env.unwrapped.data.cacc.copy()[1][:3],
            #     ]
            # )
            # acceleration_diff = np.abs(acceleration_q - acceleration_c)
            # print(f"qacc: {[f'{a:.9f}' for a in acceleration_q]}")
            # print(f"cacc: {[f'{a:.9f}' for a in acceleration_c]}")
            # print(f"acc: {[f'{a:.9f}' for a in acceleration_diff]}")
            # print()
            # print()

            # vel = env.unwrapped.data.qvel.flat.copy()[:3]
            # vel = env.unwrapped.base_transform[0:3, 0:3].T @ vel
            # print(f"x: {vel[0]:.9f}")
            # print(f"y: {vel[1]:.9f}")
            # print(f"z: {vel[2]:.9f}")
            # print()

            time.sleep(env.unwrapped.dt)

    def setup_plot(self, num_points: int):
        import seaborn as sns

        self.fig, self.ax = plt.subplots(2, 1)
        self.p_front = self.ax[0].scatter(
            np.zeros((num_points,)),
            np.zeros((num_points,)),
            s=50.0,
            c=sns.color_palette("magma", n_colors=num_points),
        )
        self.ax[0].set_title("Front Axle")
        self.ax[0].set_ylabel(r"$\omega_{left}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]")
        self.ax[0].set_aspect("equal", "box")
        self.ax[0].grid(True, which="both", axis="both")
        self.ax[0].minorticks_on()
        self.ax[0].set_ylim([-2, 2])
        self.ax[0].set_xlim([-2, 2])
        self.p_rear = self.ax[1].scatter(
            np.zeros((num_points,)),
            np.zeros((num_points,)),
            s=50.0,
            c=sns.color_palette("magma", n_colors=num_points),
        )
        self.ax[1].set_title("Rear Axle")
        self.ax[1].set_xlabel(r"$\omega_{right}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]")
        self.ax[1].set_ylabel(r"$\omega_{left}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]")
        self.ax[1].set_aspect("equal", "box")
        self.ax[1].grid(True, which="both", axis="both")
        self.ax[1].minorticks_on()
        self.ax[1].set_ylim([-2, 2])
        self.ax[1].set_xlim([-2, 2])
        self.fig.tight_layout(pad=0)

    def update_plot(self, velocities):
        self.p_front.set_offsets(np.column_stack((velocities[:, 1], velocities[:, 0])))
        self.p_rear.set_offsets(np.column_stack((velocities[:, 3], velocities[:, 2])))
        self.fig.canvas.draw()
        image_flat = np.asarray(self.fig.canvas.renderer.buffer_rgba())[:, :, :3]
        image = image_flat.reshape(*reversed(self.fig.canvas.get_width_height()), 3)
        Image.fromarray(image).save("velocities.png")


def main(args=None):
    rclpy.init(args=args)
    mujoco_bridge = MujocoBridge()
    rclpy.spin(mujoco_bridge)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
