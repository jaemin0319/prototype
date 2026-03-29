from launch import LaunchDescription
from launch.substitutions import Command, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

def generate_launch_description():
    desc_pkg = FindPackageShare('assembly_proto_2_description')
    model_path = PathJoinSubstitution([desc_pkg, 'urdf', 'assembly_proto_2.xacro'])
    rviz_config = PathJoinSubstitution([desc_pkg, 'rviz', 'proto_rviz.rviz'])

    robot_description = {
        'robot_description': Command(['xacro', ' ', model_path])
    }

    return LaunchDescription([
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            output='screen',
            parameters=[robot_description],
        ),
        Node(
            package='assembly_proto_2_cartesian_teleop',
            executable='mini_arm_rod_approach',
            output='screen',
        ),
        Node(
            package='assembly_proto_2_cartesian_teleop',
            executable='joint_state_to_dxl',
            output='screen',
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', rviz_config],
            output='screen',
        ),
    ])
