import os
from typing import List, Optional, Tuple, Union
import numpy as np
import meshcat.transformations as tf

# 引入 X5 的 SDK
import arx_x5_python as arx

class ARXX5Interface:
    """
    ARX X5 机械臂的硬件接口封装
    """

    def __init__(
        self,
        urdf_path: str,
        can_port: str = "can0",
        dt: float = 0.01,
        robot_type: int = 0  # 0 for slave/arm, 1 for master
    ):
        self.dt = dt
        
        if not os.path.exists(urdf_path):
            raise FileNotFoundError(f"URDF not found at: {urdf_path}")

        # 初始化 X5 接口
        # 这里的参数顺序参考了你提供的 single_arm.py
        self.arm = arx.InterfacesPy(urdf_path, can_port, robot_type)
        
        # 初始化控制参数 (Kp, Kd, etc. 根据 SDK 默认值)
        self.arm.arx_x(500, 2000, 10)

    def go_home(self) -> bool:
        self.arm.set_arm_status(1)
        return True

    def gravity_compensation(self) -> bool:
        self.arm.set_arm_status(3)
        return True

    def protect_mode(self) -> bool:
        self.arm.set_arm_status(2)
        return True

    def set_joint_positions(
        self,
        positions: Union[float, List[float], np.ndarray],
        **kwargs,
    ) -> bool:
        self.arm.set_joint_positions(positions)
        self.arm.set_arm_status(5) # 5 = Joint Control Mode

    def set_ee_pose(
        self,
        pos: Optional[Union[List[float], np.ndarray]] = None,
        quat: Optional[Union[List[float], np.ndarray]] = None,
        **kwargs,
    ) -> bool:
        # SDK 期望格式: [x, y, z, w, x, y, z]
        self.arm.set_ee_pose([pos[0], pos[1], pos[2], quat[0], quat[1], quat[2], quat[3]])
        self.arm.set_arm_status(4) # 4 = End-Effector Control Mode

    def set_catch_pos(self, pos: float):
        """控制夹爪"""
        self.arm.set_catch(pos)
        # 注意：在 R5 代码中这里也设置了 status 5，X5 SDK 中可能需要保持 status 不变或跟随主控制模式
        # 如果这是唯一的控制指令，可以取消注释下面这行，但在 teleop 中通常是混合控制
        # self.arm.set_arm_status(5) 

    def get_joint_positions(self) -> Union[float, List[float]]:
        return self.arm.get_joint_positions()

    def get_joint_velocities(self) -> Union[float, List[float]]:
        return self.arm.get_joint_velocities()

    def get_joint_currents(self) -> Union[float, List[float]]:
        return self.arm.get_joint_currents()

    def get_ee_pose(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # 返回格式通常是 [x, y, z, w, x, y, z]
        xyzwxyz = self.arm.get_ee_pose()
        return xyzwxyz
    
    def __del__(self):
        print("ARXX5Interface is being deleted")