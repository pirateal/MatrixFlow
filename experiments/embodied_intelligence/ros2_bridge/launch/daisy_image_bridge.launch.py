from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("image_topic", default_value="/camera/image"),
        DeclareLaunchArgument("camera_info_topic", default_value=""),
        DeclareLaunchArgument("max_fps", default_value="2.0"),
        DeclareLaunchArgument("max_width", default_value="1280"),
        Node(
            package="matrixflow_daisy_ros2",
            executable="daisy_image_bridge",
            name="daisy_image_bridge",
            output="screen",
            parameters=[{
                "image_topic": LaunchConfiguration("image_topic"),
                "camera_info_topic": LaunchConfiguration("camera_info_topic"),
                "max_fps": LaunchConfiguration("max_fps"),
                "max_width": LaunchConfiguration("max_width"),
            }],
        ),
    ])
