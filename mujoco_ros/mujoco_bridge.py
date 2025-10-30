import time
import rclpy
import math
import atomics
import gymnasium as gym
import numpy as np
from threading import Thread, Lock
from rclpy.node import Node

from std_msgs.msg import Float32
from sensor_msgs.msg import Imu

import diffusion_controller


class MujocoBridge(Node):
    def __init__(self):
        super().__init__("mujoco_bridge")

        self._namespace = "/orpheusxr_1/"

        self._fl_lock = Lock()
        self._front_left_speed: float = 0.0
        self._fr_lock = Lock()
        self._front_right_speed: float = 0.0
        self._rl_lock = Lock()
        self._rear_left_speed: float = 0.0
        self._rr_lock = Lock()
        self._rear_right_speed: float = 0.0

        self._mj_imu_lock = Lock()
        self._mj_imu = Imu()

        self.front_left_subscription = self.create_subscription(
            Float32,
            self._namespace + "chassis/left_side/front_wheel_target_speed",
            self.front_left_callback,
            10,
        )
        self.front_right_subscription = self.create_subscription(
            Float32,
            self._namespace + "chassis/right_side/front_wheel_target_speed",
            self.front_right_callback,
            10,
        )
        self.rear_left_subscription = self.create_subscription(
            Float32,
            self._namespace + "chassis/left_side/rear_wheel_target_speed",
            self.rear_left_callback,
            10,
        )
        self.rear_right_subscription = self.create_subscription(
            Float32,
            self._namespace + "chassis/right_side/rear_wheel_target_speed",
            self.rear_right_callback,
            10,
        )

        self.mj_imu_publisher = self.create_publisher(
            Imu, self._namespace + "sensors/mujoco/imu", 10
        )
        self.mj_imu_timer = self.create_timer(0.0025, self.mj_imu_callback)

        self._mujoco_running: atomics.UINT = atomics.atomic(width=1, atype=atomics.UINT)
        self._mujoco_running.store(int(True))
        self._mujoco_thread = Thread(target=self.run_mujoco)
        self._mujoco_thread.start()

    def __del__(self):
        self._mujoco_running.store(int(False))
        self._mujoco_thread.join()

    def front_left_callback(self, msg):
        with self._fl_lock:
            self._front_left_speed = 2 * math.pi * msg.data

    def front_right_callback(self, msg):
        with self._fr_lock:
            self._front_right_speed = 2 * math.pi * msg.data

    def rear_left_callback(self, msg):
        with self._rl_lock:
            self._rear_left_speed = 2 * math.pi * msg.data

    def rear_right_callback(self, msg):
        with self._rr_lock:
            self._rear_right_speed = 2 * math.pi * msg.data

    def mj_imu_callback(self):
        with self._mj_imu_lock:
            self.mj_imu_publisher.publish(self._mj_imu)

    def run_mujoco(self):
        env = gym.make("OrpheusLocomotion", render_mode="human")
        env.reset()
        while bool(self._mujoco_running.load()):
            with self._fl_lock:
                fl = self._front_left_speed
            with self._fr_lock:
                fr = self._front_right_speed
            with self._rl_lock:
                rl = self._rear_left_speed
            with self._rr_lock:
                rr = self._rear_right_speed

            env.step([fl, fr, rl, rr])

            position = env.unwrapped.data.qpos.flat.copy()[3:-4]
            # position = env.unwrapped.data.xquat.copy()[1]

            velocity = env.unwrapped.data.qvel.flat.copy()[3:-4]
            # velocity = env.unwrapped.data.cvel.copy()[1][:3]

            # clamped ctrlrange before gearing
            # torque = self.data.actuator_force.flat.copy()
            # full after gearing
            # torque = self.data.qfrc_actuator.flat.copy()
            # exclude torques of base
            # torque = torque[6:]

            # without gravity (and other external forces?)
            # acceleration = env.unwrapped.data.qacc.flat.copy()[:3]
            # including gravity (and other external forces?)
            acceleration = env.unwrapped.data.cacc.copy()[1][-3:]
            acceleration = env.unwrapped.base_transform[0:3, 0:3].T @ acceleration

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


def main(args=None):
    rclpy.init(args=args)
    mujoco_bridge = MujocoBridge()
    rclpy.spin(mujoco_bridge)
    rclpy.shutdown()


if __name__ == "__main__":
    main()
