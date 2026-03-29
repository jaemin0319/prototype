import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, Point
from sensor_msgs.msg import JointState
from visualization_msgs.msg import (
    InteractiveMarker,
    InteractiveMarkerControl,
    InteractiveMarkerFeedback,
    Marker,
    MarkerArray,
)
from interactive_markers.interactive_marker_server import InteractiveMarkerServer


@dataclass
class RevoluteJoint:
    name: str
    axis: np.ndarray
    offset_to_joint: np.ndarray
    home: float = 0.0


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


class SerialManipulator:
    def __init__(self):
        self.joints: List[RevoluteJoint] = [
            RevoluteJoint('joint_1', np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0454])),
            RevoluteJoint('joint_2', np.array([0.0, -1.0, 0.0]), np.array([0.0, -0.0164, 0.05434])),
            RevoluteJoint('joint_3', np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.1440])),
            RevoluteJoint('joint_4', np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 0.1440])),
            RevoluteJoint('joint_5', np.array([0.0, 0.0, 1.0]), np.array([0.0, -0.05434, 0.0164])),
            RevoluteJoint('joint_6', np.array([0.0, -1.0, 0.0]), np.array([0.000018, -0.0164, 0.05434])),
        ]

        INITIAL_DEG = [0, -35, 60, -25, 0, 0]
        self.q = np.deg2rad(np.array(INITIAL_DEG, dtype=float))

    @property
    def joint_names(self) -> List[str]:
        return [j.name for j in self.joints]

    def forward(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], List[np.ndarray]]:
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

    def jacobian_position(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        p_ee, _, joint_positions, joint_axes = self.forward(q)
        J = np.zeros((3, len(self.joints)))
        for i in range(len(self.joints)):
            J[:, i] = np.cross(joint_axes[i], p_ee - joint_positions[i])
        return J, p_ee

    def solve_position_ik(self, target_xyz: np.ndarray, max_iters: int = 120, damping: float = 0.04) -> Tuple[np.ndarray, bool, float]:
        q = self.q.copy()

        for _ in range(max_iters):
            J, p = self.jacobian_position(q)
            err = target_xyz - p
            err_norm = float(np.linalg.norm(err))

            if err_norm < 0.002:
                return q, True, err_norm

            JT = J.T
            dq = JT @ np.linalg.solve(J @ JT + (damping ** 2) * np.eye(3), err)
            dq = np.clip(dq, -0.12, 0.12)
            q = q + dq
            q = (q + np.pi) % (2.0 * np.pi) - np.pi

        _, p = self.jacobian_position(q)
        final_err = float(np.linalg.norm(target_xyz - p))
        return q, final_err < 0.008, final_err


class CartesianMarkerNode(Node):
    def __init__(self):
        super().__init__('assembly_proto_2_cartesian_marker')

        self.arm = SerialManipulator()
        self.joint_pub = self.create_publisher(JointState, '/joint_states', 10)
        self.axes_pub = self.create_publisher(MarkerArray, '/ee_axes', 10)
        self.server = InteractiveMarkerServer(self, 'ee_marker')

        self.timer = self.create_timer(0.05, self.publish_all)
        self.last_valid_xyz = None

        self.create_interactive_marker()
        self.publish_all()
        self.get_logger().info('Cartesian marker ready. No constraint. EE axes published on /ee_axes')

    def publish_joint_state(self):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.arm.joint_names
        msg.position = self.arm.q.tolist()
        self.joint_pub.publish(msg)

    def publish_ee_axes(self):
        p, R, _, _ = self.arm.forward(self.arm.q)

        origin = Point()
        origin.x = float(p[0])
        origin.y = float(p[1])
        origin.z = float(p[2])

        axis_length = 0.06

        x_end = Point()
        x_end.x = float(p[0] + axis_length * R[0, 0])
        x_end.y = float(p[1] + axis_length * R[1, 0])
        x_end.z = float(p[2] + axis_length * R[2, 0])

        y_end = Point()
        y_end.x = float(p[0] + axis_length * R[0, 1])
        y_end.y = float(p[1] + axis_length * R[1, 1])
        y_end.z = float(p[2] + axis_length * R[2, 1])

        z_end = Point()
        z_end.x = float(p[0] + axis_length * R[0, 2])
        z_end.y = float(p[1] + axis_length * R[1, 2])
        z_end.z = float(p[2] + axis_length * R[2, 2])

        marker_array = MarkerArray()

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

        marker_array.markers.append(make_arrow(0, x_end, 1.0, 0.0, 0.0))  # X = red
        marker_array.markers.append(make_arrow(1, y_end, 0.0, 1.0, 0.0))  # Y = green
        marker_array.markers.append(make_arrow(2, z_end, 0.0, 0.0, 1.0))  # Z = blue

        self.axes_pub.publish(marker_array)

    def publish_all(self):
        self.publish_joint_state()
        self.publish_ee_axes()

    def ee_pose_from_current_q(self) -> Pose:
        p, _, _, _ = self.arm.forward(self.arm.q)
        pose = Pose()
        pose.position.x = float(p[0])
        pose.position.y = float(p[1])
        pose.position.z = float(p[2])
        pose.orientation.w = 1.0
        return pose

    def create_interactive_marker(self):
        int_marker = InteractiveMarker()
        int_marker.header.frame_id = 'base_link'
        int_marker.name = 'ee_goal'
        int_marker.description = 'EE XYZ drag'
        int_marker.scale = 0.12
        int_marker.pose = self.ee_pose_from_current_q()

        self.last_valid_xyz = np.array([
            int_marker.pose.position.x,
            int_marker.pose.position.y,
            int_marker.pose.position.z,
        ], dtype=float)

        sphere = Marker()
        sphere.type = Marker.SPHERE
        sphere.scale.x = 0.035
        sphere.scale.y = 0.035
        sphere.scale.z = 0.035
        sphere.color.r = 0.1
        sphere.color.g = 0.8
        sphere.color.b = 0.2
        sphere.color.a = 0.9

        display_control = InteractiveMarkerControl()
        display_control.always_visible = True
        display_control.markers.append(sphere)
        int_marker.controls.append(display_control)

        controls = [
            ('move_x', (1.0, 1.0, 0.0, 0.0)),
            ('move_y', (1.0, 0.0, 1.0, 0.0)),
            ('move_z', (1.0, 0.0, 0.0, 1.0)),
        ]

        for name, quat in controls:
            control = InteractiveMarkerControl()
            control.name = name
            control.orientation.w = quat[0]
            control.orientation.x = quat[1]
            control.orientation.y = quat[2]
            control.orientation.z = quat[3]
            control.interaction_mode = InteractiveMarkerControl.MOVE_AXIS
            int_marker.controls.append(control)

        plane_xy = InteractiveMarkerControl()
        plane_xy.name = 'move_xy'
        plane_xy.orientation.w = 1.0
        plane_xy.orientation.x = 0.0
        plane_xy.orientation.y = 1.0
        plane_xy.orientation.z = 0.0
        plane_xy.interaction_mode = InteractiveMarkerControl.MOVE_PLANE
        int_marker.controls.append(plane_xy)

        self.server.insert(int_marker, feedback_callback=self.process_feedback)
        self.server.applyChanges()

    def set_marker_pose(self, xyz: np.ndarray):
        pose = Pose()
        pose.position.x = float(xyz[0])
        pose.position.y = float(xyz[1])
        pose.position.z = float(xyz[2])
        pose.orientation.w = 1.0
        self.server.setPose('ee_goal', pose)
        self.server.applyChanges()

    def process_feedback(self, feedback: InteractiveMarkerFeedback):
        target = np.array([
            feedback.pose.position.x,
            feedback.pose.position.y,
            feedback.pose.position.z,
        ], dtype=float)

        if feedback.event_type == InteractiveMarkerFeedback.MOUSE_DOWN:
            return

        if feedback.event_type == InteractiveMarkerFeedback.POSE_UPDATE:
            q_new, ok, err = self.arm.solve_position_ik(target)
            if ok:
                self.arm.q = q_new
                self.publish_all()
            return

        if feedback.event_type == InteractiveMarkerFeedback.MOUSE_UP:
            q_new, ok, err = self.arm.solve_position_ik(target)

            if ok:
                self.arm.q = q_new
                self.publish_all()
                achieved_pose = self.ee_pose_from_current_q()
                achieved_xyz = np.array([
                    achieved_pose.position.x,
                    achieved_pose.position.y,
                    achieved_pose.position.z,
                ], dtype=float)
                self.last_valid_xyz = achieved_xyz
                self.set_marker_pose(achieved_xyz)
            else:
                self.get_logger().warn(f'IK failed or target out of reach. error={err:.4f} m')
                if self.last_valid_xyz is not None:
                    self.set_marker_pose(self.last_valid_xyz)


def main():
    rclpy.init()
    node = CartesianMarkerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
