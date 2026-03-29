#!/usr/bin/env python3
import math
import random
from dataclasses import dataclass
from typing import List

import numpy as np

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import JointState
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Quaternion, Point

from dynamixel_sdk import PortHandler, PacketHandler


# =========================
# AX-12A / Protocol 1.0
# =========================
PROTOCOL_VERSION = 1.0

ADDR_TORQUE_ENABLE = 24
ADDR_GOAL_POSITION = 30
ADDR_MOVING_SPEED = 32
ADDR_PRESENT_POSITION = 36

TORQUE_ENABLE = 1
TORQUE_DISABLE = 0

DXL_MIN = 0
DXL_MAX = 1023

# AX-12A: 0~1023 ~= 0~300 deg
TICK_PER_DEG = 1023.0 / 300.0
DEG_PER_TICK = 300.0 / 1023.0


@dataclass
class RevoluteJoint:
    name: str
    axis: np.ndarray
    offset_to_joint: np.ndarray


def skew(v: np.ndarray) -> np.ndarray:
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ])


def rot_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    n = np.linalg.norm(axis)
    if n < 1e-12:
        return np.eye(3)
    axis = axis / n
    K = skew(axis)
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


class MiniArmRodApproachReal(Node):
    def __init__(self):
        super().__init__('mini_arm_rod_approach_real')

        # =========================
        # 실기용 설정
        # =========================
        self.DEVICENAME = '/dev/ttyUSB0'
        self.BAUDRATE = 1000000
        self.DXL_IDS = [1, 2, 3, 4, 5, 6]
        self.MOVING_SPEED = 80

        # 각 조인트 영점 보정
        # joint_4, joint_5는 +90도 보정 반영
        # 만약 반대 방향이면 819 대신 205로 바꿔라.
        self.center_ticks = [512, 512, 512, 819, 819, 512]

        # 각도 부호
        self.signs = [1, 1, 1, 1, 1, 1]
        # =========================

        self.joint_names = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']

        self.joints: List[RevoluteJoint] = [
            RevoluteJoint('joint_1', np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0454])),
            RevoluteJoint('joint_2', np.array([0.0, -1.0, 0.0]), np.array([0.0, -0.0164, 0.05434])),
            RevoluteJoint('joint_3', np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.1440])),
            RevoluteJoint('joint_4', np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 0.1440])),
            RevoluteJoint('joint_5', np.array([0.0, 0.0, 1.0]), np.array([0.0, -0.05434, 0.0164])),
            RevoluteJoint('joint_6', np.array([0.0, -1.0, 0.0]), np.array([0.000018, -0.0164, 0.05434])),
        ]

        # 시작 자세는 단순하게 둔다.
        self.current_joints = np.deg2rad(np.array([0.0, -35.0, 60.0, 0.0, 0.0, 0.0], dtype=float))

        # 관절 제한 (deg)
        self.JOINT_LIMITS_DEG = [
            (-150.0, 150.0),   # joint_1
            (-95.0,   70.0),   # joint_2
            (-10.0,  135.0),   # joint_3
            (-120.0, 120.0),   # joint_4
            (-100.0, 100.0),   # joint_5
            (-150.0, 150.0),   # joint_6
        ]

        self.cycle_duration = 5.0
        self.approach_ratio = 0.58
        self.descend_ratio = 0.27
        self.timer_period = 0.03
        self.phase_start_time = None

        self.pos_gain = 1.4
        self.ori_gain = 0.22

        # adaptive DLS
        self.base_damping = 0.08
        self.max_damping = 0.55
        self.singularity_sigma_threshold = 0.08

        self.max_joint_step = 0.020
        self.joint_blend = 0.45
        self.target_blend = 0.18

        self.rod_center = [0.20, 0.00, 0.15]
        self.rod_axis = [1.0, 0.0, 0.0]
        self.rod_length = 0.10
        self.rod_radius = 0.008
        self.approach_radius = 0.09

        self.start_xyz = None
        self.start_tool_x = None
        self.start_tool_y = None
        self.approach_point = [0.20, 0.00, 0.24]

        self.filtered_target_xyz = None
        self.filtered_target_x_dir = None
        self.filtered_target_y_dir = None

        self.js_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.marker_pub = self.create_publisher(Marker, '/visualization_marker', 10)
        self.ee_axes_pub = self.create_publisher(MarkerArray, '/ee_axes', 10)

        self.portHandler = PortHandler(self.DEVICENAME)
        self.packetHandler = PacketHandler(PROTOCOL_VERSION)

        if not self.portHandler.openPort():
            raise RuntimeError(f'포트 오픈 실패: {self.DEVICENAME}')
        if not self.portHandler.setBaudRate(self.BAUDRATE):
            raise RuntimeError(f'baudrate 설정 실패: {self.BAUDRATE}')

        self.enable_all_torque()
        self.set_all_speed(self.MOVING_SPEED)

        self.timer = self.create_timer(self.timer_period, self.update)
        self.get_logger().info('mini_arm_rod_approach_real started.')

    def destroy_node(self):
        try:
            self.disable_all_torque()
            self.portHandler.closePort()
        except Exception:
            pass
        super().destroy_node()

    def now_sec(self):
        return self.get_clock().now().nanoseconds / 1e9

    def clamp(self, x, lo, hi):
        return max(lo, min(hi, x))

    def wrap_to_pi(self, a):
        while a > math.pi:
            a -= 2.0 * math.pi
        while a < -math.pi:
            a += 2.0 * math.pi
        return a

    def dot(self, a, b):
        return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]

    def norm(self, v):
        return math.sqrt(self.dot(v, v))

    def normalize(self, v):
        n = self.norm(v)
        if n < 1e-9:
            return [0.0, 0.0, 0.0]
        return [v[0]/n, v[1]/n, v[2]/n]

    def cross(self, a, b):
        return [
            a[1]*b[2] - a[2]*b[1],
            a[2]*b[0] - a[0]*b[2],
            a[0]*b[1] - a[1]*b[0],
        ]

    def add(self, a, b):
        return [a[0]+b[0], a[1]+b[1], a[2]+b[2]]

    def sub(self, a, b):
        return [a[0]-b[0], a[1]-b[1], a[2]-b[2]]

    def scale(self, s, v):
        return [s*v[0], s*v[1], s*v[2]]

    def lerp(self, a, b, t):
        return a + (b - a) * t

    def vec_lerp(self, a, b, t):
        return [self.lerp(a[i], b[i], t) for i in range(3)]

    def smootherstep(self, t):
        t = max(0.0, min(1.0, t))
        return 6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3

    def project_to_plane(self, v, n):
        return self.sub(v, self.scale(self.dot(v, n), n))

    def make_grasp_x(self, rod_axis, desired_y):
        x = self.project_to_plane(rod_axis, desired_y)
        if self.norm(x) < 1e-6:
            x = self.cross([1.0, 0.0, 0.0], desired_y)
            if self.norm(x) < 1e-6:
                x = self.cross([0.0, 1.0, 0.0], desired_y)
        return self.normalize(x)

    def orthonormalize_xy(self, x, y):
        y = self.normalize(y)
        x = self.project_to_plane(x, y)
        if self.norm(x) < 1e-6:
            x = self.make_grasp_x([1.0, 0.0, 0.0], y)
        x = self.normalize(x)
        return x, y

    def joint_limits(self):
        return [
            (math.radians(lo), math.radians(hi))
            for (lo, hi) in self.JOINT_LIMITS_DEG
        ]

    def forward(self, q: np.ndarray):
        R = np.eye(3)
        p = np.zeros(3)
        joint_positions_world = []
        joint_axes_world = []

        for i, joint in enumerate(self.joints):
            p = p + R @ joint.offset_to_joint
            joint_positions_world.append(p.copy())
            axis_world = R @ joint.axis
            joint_axes_world.append(axis_world.copy())
            R = R @ rot_from_axis_angle(joint.axis, q[i])

        return p, R, joint_positions_world, joint_axes_world

    def fk_position(self, q):
        p, _, _, _ = self.forward(q)
        return [float(p[0]), float(p[1]), float(p[2])]

    def fk_axes(self, q):
        _, R, _, _ = self.forward(q)
        x_axis = [float(R[0, 0]), float(R[1, 0]), float(R[2, 0])]
        y_axis = [float(R[0, 1]), float(R[1, 1]), float(R[2, 1])]
        z_axis = [float(R[0, 2]), float(R[1, 2]), float(R[2, 2])]
        return x_axis, y_axis, z_axis

    def task_vector(self, q):
        p = self.fk_position(q)
        x_axis, y_axis, _ = self.fk_axes(q)
        return np.array([
            p[0], p[1], p[2],
            x_axis[0], x_axis[1], x_axis[2],
            y_axis[0], y_axis[1], y_axis[2]
        ], dtype=float)

    def numerical_task_jacobian(self, q, eps=1e-4):
        base = self.task_vector(q)
        J = np.zeros((9, 6), dtype=float)
        for i in range(6):
            q2 = np.array(q, dtype=float)
            q2[i] += eps
            t2 = self.task_vector(q2)
            J[:, i] = (t2 - base) / eps
        return J

    def align_error(self, desired_dir, current_dir):
        e_same = np.array(self.sub(desired_dir, current_dir), dtype=float)
        e_opp = np.array(self.add(desired_dir, current_dir), dtype=float)
        return e_same if np.linalg.norm(e_same) <= np.linalg.norm(e_opp) else e_opp

    def adaptive_damping(self, J: np.ndarray) -> float:
        try:
            s = np.linalg.svd(J, compute_uv=False)
            sigma_min = float(np.min(s))
        except np.linalg.LinAlgError:
            return self.max_damping

        if sigma_min >= self.singularity_sigma_threshold:
            return self.base_damping

        ratio = 1.0 - (sigma_min / self.singularity_sigma_threshold)
        ratio = max(0.0, min(1.0, ratio))
        return self.base_damping + (self.max_damping - self.base_damping) * (ratio ** 2)

    def servo_step(self, q, target_xyz, target_x, target_y, ori_scale):
        p = self.fk_position(q)
        x_axis, y_axis, _ = self.fk_axes(q)

        pos_err = np.array(self.sub(target_xyz, p), dtype=float)
        x_err = self.align_error(target_x, x_axis)
        y_err = self.align_error(target_y, y_axis)

        err = np.concatenate([
            self.pos_gain * pos_err,
            (self.ori_gain * 0.9 * ori_scale) * x_err,
            (self.ori_gain * 1.1 * ori_scale) * y_err
        ])

        J = self.numerical_task_jacobian(q)
        lam = self.adaptive_damping(J)
        A = J @ J.T + (lam ** 2) * np.eye(9)

        try:
            dq = J.T @ np.linalg.solve(A, err)
        except np.linalg.LinAlgError:
            dq = J.T @ np.linalg.pinv(A) @ err

        step_scale = max(0.35, 1.0 - lam / max(self.max_damping, 1e-6))
        dq = np.clip(dq, -self.max_joint_step * step_scale, self.max_joint_step * step_scale)

        limits = self.joint_limits()
        q_raw = np.array(q, dtype=float)
        for i in range(6):
            q_raw[i] = self.wrap_to_pi(q_raw[i] + float(dq[i]))
            q_raw[i] = self.clamp(q_raw[i], limits[i][0], limits[i][1])

        blend = self.joint_blend * (0.75 + 0.25 * step_scale)
        q_next = []
        for i in range(6):
            q_next.append((1.0 - blend) * q[i] + blend * q_raw[i])

        return np.array(q_next, dtype=float), lam

    def rad_to_tick(self, idx: int, rad: float) -> int:
        deg = math.degrees(rad)
        tick = int(round(self.center_ticks[idx] + self.signs[idx] * deg * TICK_PER_DEG))
        return int(self.clamp(tick, DXL_MIN, DXL_MAX))

    def tick_to_rad(self, idx: int, tick: int) -> float:
        deg = (tick - self.center_ticks[idx]) * self.signs[idx] * DEG_PER_TICK
        return math.radians(deg)

    def enable_all_torque(self):
        for dxl_id in self.DXL_IDS:
            self.packetHandler.write1ByteTxRx(self.portHandler, dxl_id, ADDR_TORQUE_ENABLE, TORQUE_ENABLE)

    def disable_all_torque(self):
        for dxl_id in self.DXL_IDS:
            self.packetHandler.write1ByteTxRx(self.portHandler, dxl_id, ADDR_TORQUE_ENABLE, TORQUE_DISABLE)

    def set_all_speed(self, speed_value: int):
        speed_value = int(self.clamp(speed_value, 0, 1023))
        for dxl_id in self.DXL_IDS:
            self.packetHandler.write2ByteTxRx(self.portHandler, dxl_id, ADDR_MOVING_SPEED, speed_value)

    def write_goal_positions(self, joints_rad: np.ndarray):
        for i, dxl_id in enumerate(self.DXL_IDS):
            goal = self.rad_to_tick(i, float(joints_rad[i]))
            self.packetHandler.write2ByteTxRx(self.portHandler, dxl_id, ADDR_GOAL_POSITION, goal)

    def read_present_positions(self) -> np.ndarray:
        actual = []
        for i, dxl_id in enumerate(self.DXL_IDS):
            pos, _, _ = self.packetHandler.read2ByteTxRx(self.portHandler, dxl_id, ADDR_PRESENT_POSITION)
            actual.append(self.tick_to_rad(i, int(pos)))
        return np.array(actual, dtype=float)

    def sample_random_rod(self):
        center = [
            random.uniform(0.10, 0.26),
            random.uniform(-0.12, 0.12),
            random.uniform(0.05, 0.20)
        ]
        rod_yaw = random.uniform(-math.pi, math.pi)
        rod_pitch = random.uniform(-0.35, 0.35)
        axis = [
            math.cos(rod_pitch) * math.cos(rod_yaw),
            math.cos(rod_pitch) * math.sin(rod_yaw),
            math.sin(rod_pitch),
        ]
        return center, self.normalize(axis)

    def highest_z_offset_dir(self, rod_axis):
        world_z = [0.0, 0.0, 1.0]
        proj = self.sub(world_z, self.scale(self.dot(world_z, rod_axis), rod_axis))
        if self.norm(proj) < 1e-6:
            trial = self.cross(rod_axis, [1.0, 0.0, 0.0])
            if self.norm(trial) < 1e-6:
                trial = self.cross(rod_axis, [0.0, 1.0, 0.0])
            proj = trial
        return self.normalize(proj)

    def start_new_cycle(self):
        center, axis = self.sample_random_rod()
        offset_dir = self.highest_z_offset_dir(axis)

        approach_xyz = self.add(center, self.scale(self.approach_radius, offset_dir))

        self.rod_center = center
        self.rod_axis = axis
        self.approach_point = approach_xyz

        self.start_xyz = self.fk_position(self.current_joints)
        x0, y0, _ = self.fk_axes(self.current_joints)
        self.start_tool_x = list(x0)
        self.start_tool_y = list(y0)

        self.filtered_target_xyz = list(self.start_xyz)
        self.filtered_target_x_dir = list(self.start_tool_x)
        self.filtered_target_y_dir = list(self.start_tool_y)

        self.phase_start_time = self.now_sec()
        self.publish_rod_marker()
        self.publish_ee_axes()

    def desired_pose_on_cycle(self, t_norm):
        a = self.approach_ratio
        d = self.descend_ratio
        desired_y = [0.0, 0.0, 1.0]
        desired_x_base = self.make_grasp_x(self.rod_axis, desired_y)

        if t_norm <= a:
            u = self.smootherstep(t_norm / a)
            pos = self.vec_lerp(self.start_xyz, self.approach_point, u)
            raw_x = self.vec_lerp(self.start_tool_x, desired_x_base, u)
            desired_x, desired_y = self.orthonormalize_xy(raw_x, desired_y)
            ori_scale = 0.15 + 0.35 * u
            return pos, desired_x, desired_y, ori_scale

        if t_norm <= a + d:
            u = self.smootherstep((t_norm - a) / d)
            pos = self.vec_lerp(self.approach_point, self.rod_center, u)
            desired_x, desired_y = self.orthonormalize_xy(desired_x_base, desired_y)
            ori_scale = 0.60 + 0.35 * u
            return pos, desired_x, desired_y, ori_scale

        desired_x, desired_y = self.orthonormalize_xy(desired_x_base, desired_y)
        return list(self.rod_center), desired_x, desired_y, 1.0

    def quaternion_from_two_vectors(self, a, b):
        a = self.normalize(a)
        b = self.normalize(b)
        dot_ab = self.dot(a, b)

        if dot_ab < -0.999999:
            axis = self.cross([1.0, 0.0, 0.0], a)
            if self.norm(axis) < 1e-6:
                axis = self.cross([0.0, 1.0, 0.0], a)
            axis = self.normalize(axis)
            return Quaternion(x=axis[0], y=axis[1], z=axis[2], w=0.0)

        cross_ab = self.cross(a, b)
        s = math.sqrt((1.0 + dot_ab) * 2.0)
        invs = 1.0 / s
        return Quaternion(
            x=cross_ab[0] * invs,
            y=cross_ab[1] * invs,
            z=cross_ab[2] * invs,
            w=0.5 * s
        )

    def publish_rod_marker(self):
        rod = Marker()
        rod.header.frame_id = 'base_link'
        rod.header.stamp = self.get_clock().now().to_msg()
        rod.ns = 'rod_target'
        rod.id = 0
        rod.type = Marker.CYLINDER
        rod.action = Marker.ADD

        rod.pose.position.x = float(self.rod_center[0])
        rod.pose.position.y = float(self.rod_center[1])
        rod.pose.position.z = float(self.rod_center[2])
        rod.pose.orientation = self.quaternion_from_two_vectors([0.0, 0.0, 1.0], self.rod_axis)

        rod.scale.x = 2.0 * self.rod_radius
        rod.scale.y = 2.0 * self.rod_radius
        rod.scale.z = self.rod_length

        rod.color.r = 1.0
        rod.color.g = 0.0
        rod.color.b = 0.0
        rod.color.a = 1.0
        self.marker_pub.publish(rod)

    def publish_ee_axes(self):
        p = self.fk_position(self.current_joints)
        x_axis, y_axis, z_axis = self.fk_axes(self.current_joints)

        origin = Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
        axis_length = 0.06

        def end_point(axis):
            return Point(
                x=float(p[0] + axis_length * axis[0]),
                y=float(p[1] + axis_length * axis[1]),
                z=float(p[2] + axis_length * axis[2]),
            )

        x_end = end_point(x_axis)
        y_end = end_point(y_axis)
        z_end = end_point(z_axis)

        def make_arrow(marker_id: int, end_point: Point, r: float, g: float, b: float):
            m = Marker()
            m.header.frame_id = 'base_link'
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns = 'ee_axes'
            m.id = marker_id
            m.type = Marker.ARROW
            m.action = Marker.ADD
            m.points = [origin, end_point]
            m.scale.x = 0.006
            m.scale.y = 0.012
            m.scale.z = 0.0
            m.color.r = r
            m.color.g = g
            m.color.b = b
            m.color.a = 1.0
            return m

        arr = MarkerArray()
        arr.markers.append(make_arrow(0, x_end, 1.0, 0.0, 0.0))
        arr.markers.append(make_arrow(1, y_end, 0.0, 1.0, 0.0))
        arr.markers.append(make_arrow(2, z_end, 0.0, 0.0, 1.0))
        self.ee_axes_pub.publish(arr)

    def publish_joint_state(self, joints):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(self.joint_names)
        msg.position = list(joints)
        msg.velocity = [0.0] * 6
        self.js_pub.publish(msg)

    def update(self):
        now = self.now_sec()

        if self.phase_start_time is None:
            self.start_new_cycle()
            self.publish_joint_state(self.current_joints)
            self.publish_rod_marker()
            self.publish_ee_axes()
            self.write_goal_positions(self.current_joints)
            return

        elapsed = now - self.phase_start_time

        if elapsed >= self.cycle_duration:
            self.start_new_cycle()

        t_norm = max(0.0, min((now - self.phase_start_time) / self.cycle_duration, 1.0))
        desired_xyz, desired_x, desired_y, ori_scale = self.desired_pose_on_cycle(t_norm)

        self.filtered_target_xyz = self.vec_lerp(self.filtered_target_xyz, desired_xyz, self.target_blend)
        raw_x = self.vec_lerp(self.filtered_target_x_dir, desired_x, self.target_blend)
        raw_y = self.vec_lerp(self.filtered_target_y_dir, desired_y, self.target_blend)
        self.filtered_target_x_dir, self.filtered_target_y_dir = self.orthonormalize_xy(raw_x, raw_y)

        commanded_joints, lam = self.servo_step(
            self.current_joints,
            self.filtered_target_xyz,
            self.filtered_target_x_dir,
            self.filtered_target_y_dir,
            ori_scale
        )

        self.write_goal_positions(commanded_joints)

        # 실제 피드백 기반 상태 갱신
        self.current_joints = self.read_present_positions()

        self.publish_joint_state(self.current_joints)
        self.publish_rod_marker()
        self.publish_ee_axes()


def main(args=None):
    rclpy.init(args=args)
    node = MiniArmRodApproachReal()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
