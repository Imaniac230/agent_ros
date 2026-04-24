import os
from glob import glob
from setuptools import find_packages, setup

package_name = "agent_ros"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            os.path.join("share", package_name, "launch"),
            glob(os.path.join("launch", "*launch.[pxy][yma]*")),
        ),
        # (
        #     os.path.join("share", package_name, "params"),
        #     glob(os.path.join("params", "*.yaml")),
        # ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ubuntu",
    maintainer_email="ubuntu@todo.todo",
    description="TODO: Package description",
    license="Apache-2.0",
    extras_require={
        "test": [
            "pytest",
        ],
    },
    entry_points={
        "console_scripts": [
            "mujoco_bridge_node = agent_ros.mujoco_bridge:main",
            "hardware_bridge_node = agent_ros.hardware_bridge:main",
        ],
    },
)
