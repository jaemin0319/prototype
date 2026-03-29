#!/usr/bin/env python3
import math

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from dynamixel_sdk import PortHandler, PacketHandler


PROTOCOL_VERSION = 1.0

ADDR_TORQUE_ENABLE = 24
ADDR_GOAL_POSITION = 30
ADDR_MOVING_SPEED = 32

TORQUE_ENABLE = 1
TORQUE_DISABLE = 0

DXL_MIN = 0
DXL_MAX = 1023
TICK_PER_DEG = 1023.0 / 300.0


class JointStateToDXL(Node):
    def __init__(self):
        super().__init__('joint_state_to_dxl')

        # ===== 여기 반드시 네 환경에 맞게 수정 =====
        self.DEVICENAME = '/dev/ttyUSB0'
        self.BAUDRATE = 1000000
        self.DXL_IDS = [1, 2, 3, 4, 5, 6]
        self.JOINT_NAMES = ['joint_1', 'joint_2', 'joint_3', 'joint_4', 'joint_5', 'joint_6']
        self.center_ticks = [512, 512, 512, 512, 512, 512]
        self.signs = [1, 1, 1, 1, 1, 1]
        self.MOVING_SPEED = 60
        # ======================================

        self.last_goal = [None] * len(self.DXL_IDS)

        self.portHandler = PortHandler(self.DEVICENAME)
        self.packetHandler = PacketHandler(PROTOCOL_VERSION)

        if not self.portHandler.openPort():
            raise RuntimeError(f'포트 오픈 실패: {self.DEVICENAME}')
        if not self.portHandler.setBaudRate(self.BAUDRATE):
            raise RuntimeError(f'baudrate 설정 실패: {self.BAUDRATE}')

        self.enable_all_torque()
        self.set_all_speed(self.MOVING_SPEED)

        self.sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            10
        )

        self.get_logger().info('joint_state_to_dxl started.')

    def destroy_node(self):
        try:
            self.disable_all_torque()
            self.portHandler.closePort()
        except Exception:
            pass
        super().destroy_node()

    def enable_all_torque(self):
        for dxl_id in self.DXL_IDS:
            self.packetHandler.write1ByteTxRx(
                self.portHandler, dxl_id, ADDR_TORQUE_ENABLE, TORQUE_ENABLE
            )

    def disable_all_torque(self):
        for dxl_id in self.DXL_IDS:
            self.packetHandler.write1ByteTxRx(
                self.portHandler, dxl_id, ADDR_TORQUE_ENABLE, TORQUE_DISABLE
            )

    def set_all_speed(self, speed_value: int):
        speed_value = max(0, min(1023, int(speed_value)))
        for dxl_id in self.DXL_IDS:
            self.packetHandler.write2ByteTxRx(
                self.portHandler, dxl_id, ADDR_MOVING_SPEED, speed_value
            )

    def rad_to_tick(self, idx: int, rad: float) -> int:
        deg = math.degrees(rad)
        tick = int(round(self.center_ticks[idx] + self.signs[idx] * deg * TICK_PER_DEG))
        return max(DXL_MIN, min(DXL_MAX, tick))

    def joint_state_callback(self, msg: JointState):
        name_to_pos = {n: p for n, p in zip(msg.name, msg.position)}

        for i, joint_name in enumerate(self.JOINT_NAMES):
            if joint_name not in name_to_pos:
                continue

            goal_tick = self.rad_to_tick(i, float(name_to_pos[joint_name]))

            # 같은 값 계속 쓰는 것 조금 줄임
            if self.last_goal[i] is not None and abs(goal_tick - self.last_goal[i]) < 2:
                continue

            self.packetHandler.write2ByteTxRx(
                self.portHandler,
                self.DXL_IDS[i],
                ADDR_GOAL_POSITION,
                goal_tick
            )
            self.last_goal[i] = goal_tick


def main(args=None):
    rclpy.init(args=args)
    node = JointStateToDXL()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
