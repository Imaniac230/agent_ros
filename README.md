# Diffusion Transformer Locomotion Controller (DiTLoCo)

## ROS Bridge Package

This repository contains ROS nodes for running the trained [DiTLoCo](https://Imaniac230.github.io/ditloco/) agent in MuJoCo and real hardware through ROS.

---

- [Requirements](#requirements)
- [Installation](#installation)
    - [Build the ROS bridge](#install_agent_ros)
- [Usage](#usage)
    - [Run the agent in MuJoCo](#usage_mujoco)
    - [Hardware deployment notes](#hardware_deployment)


## Requirements <a name="requirements"></a>

Developed on `Ubuntu 22.04`.


## Installation <a name="installation"></a>

### Build the ROS bridge <a name="install_agent_ros"></a>

1. Clone the package:

    ```bash
    git clone https://github.com/Imaniac230/agent_ros.git -b master
    cd agent_ros
    ```

2. Install [ROS](https://docs.ros.org/en/humble/Installation.html).

3. Install the core [DDiffPG](https://github.com/Imaniac230/ddiffpg/tree/diffusion_transformer).

4. Install the [locomotion environment](https://github.com/Imaniac230/diffusion_controller/tree/master).

5. Build the ROS bridge.

     ```bash
    . /opt/ros/humble/setup.bash && colcon build
    ```


## Usage <a name="usage"></a>

Configuration layouts used for data visualization in plotjuggler and rviz are provided in the `visualization/` folder.

### Run the agent in MuJoCo <a name="usage_mujoco"></a>

```bash
. install/setup.bash && ros2 run agent_ros mujoco_bridge_node --ros-args -p device:="cpu" -p random_terrain_reset:=True -p use_learned_mode_embedding:=True -p agent_path:=<path-to-training-folder>
```

### Hardware deployment notes <a name="hardware_deployment"></a>

The extra [odometry_filter](https://github.com/Imaniac230/odometry_filter) package and EKF node in hardware launch were only used for additional feedback variant experiments and are not required for the main DiTLoCo implementation.
