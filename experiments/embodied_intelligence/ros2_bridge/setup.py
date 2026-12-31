from setuptools import find_packages, setup

package_name = "matrixflow_daisy_ros2"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", ["launch/daisy_image_bridge.launch.py"]),
    ],
    install_requires=["setuptools", "Pillow>=10", "websockets==12.0"],
    zip_safe=True,
    maintainer="MatrixFlow contributors",
    maintainer_email="maintainers@example.invalid",
    description="ROS 2 Image adapter for the MatrixFlow Daisy Agent Fabric.",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "daisy_image_bridge = matrixflow_daisy_ros2.image_bridge_node:main",
        ],
    },
)
