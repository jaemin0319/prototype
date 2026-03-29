from setuptools import setup

package_name = 'assembly_proto_2_cartesian_teleop'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (
            'share/' + package_name + '/launch',
            [
                'launch/cartesian_rviz.launch.py',
                'launch/mini_arm_rod_approach.launch.py',
                'launch/mini_arm_rod_approach_real.launch.py',
                'launch/mini_arm_rod_approach_with_dxl.launch.py',
            ],
        ),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='kimjaemin',
    maintainer_email='kimjaemin@example.com',
    description='Interactive Cartesian teleop for assembly_proto_2 in RViz2',
    license='MIT',
    entry_points={
        'console_scripts': [
            'cartesian_marker = assembly_proto_2_cartesian_teleop.cartesian_marker:main',
            'mini_arm_rod_approach = assembly_proto_2_cartesian_teleop.mini_arm_rod_approach:main',
            'mini_arm_rod_approach_real = assembly_proto_2_cartesian_teleop.mini_arm_rod_approach_real:main',
            'joint_state_to_dxl = assembly_proto_2_cartesian_teleop.joint_state_to_dxl:main',
        ],
    },
)
