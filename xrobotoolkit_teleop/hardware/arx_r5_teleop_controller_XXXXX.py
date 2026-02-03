import os
import time
from typing import Dict

import numpy as np

from xrobotoolkit_teleop.common.base_hardware_teleop_controller import (
    HardwareTeleopController,
)

# --- 修改点 1: 导入你的 X5 驱动 ---
# 假设你的 single_arm.py 就在当前目录下
try:
    from single_arm import SingleArm as ARXInterface  # 别名设为 ARXInterface 方便后续调用
except ImportError:
    # 如果是在同一级目录直接运行，可能不需要 .
    from single_arm import SingleArm as ARXInterface

from xrobotoolkit_teleop.hardware.interface.realsense import RealSenseCameraInterface
from xrobotoolkit_teleop.utils.geometry import R_HEADSET_TO_WORLD

# --- 修改点 2: 更新默认路径 ---
# 注意：single_arm.py 内部也会读取 URDF，这里主要给 IK 求解器(Placo)使用
# 请修改为你的 x5.urdf 的绝对路径，或者相对于运行目录的路径
DEFAULT_ARX_R5_URDF_PATH = "/home/xyz/ARX_X5-main/py/arx_x5_python/bimanual/script/nomesh.urdf" 
DEFAULT_SCALE_FACTOR = 1.0
CONTROLLER_DEADZONE = 0.1

# 默认相机配置 (可按需保留或留空)
CAM_SERIAL_DICT = {}

# --- 修改点 3: 修改默认 CAN 口 ---
# 根据你提供的 test_single_arm.py，X5 单臂通常是 can1 
DEFAULT_CAN_PORTS = {
    "right_arm": "can1", 
}

# --- 修改点 4: 修改抓手配置 ---
# X5 的抓手关节名称和开闭数值可能与 R5 不同，需根据 URDF 确认
DEFAULT_ARX_R5_MANIPULATOR_CONFIG = {
    "right_arm": {
        "link_name": "link6",  # 确保与 X5 URDF 末端 link 名称一致
        "pose_source": "right_controller",
        "control_trigger": "right_grip",
        "gripper_config": {
            "type": "parallel",
            "gripper_trigger": "right_trigger",
            "joint_names": ["joint7"], # X5 抓手关节通常叫 joint7
            "open_pos": [5.0],  # 根据实际测试修改
            "close_pos": [0.0],
        },
    },
}

class ARXR5TeleopController(HardwareTeleopController):
    def __init__(
        self,
        robot_urdf_path: str = DEFAULT_ARX_R5_URDF_PATH,
        manipulator_config: dict = DEFAULT_ARX_R5_MANIPULATOR_CONFIG,
        can_ports: Dict[str, str] = DEFAULT_CAN_PORTS,
        R_headset_world: np.ndarray = R_HEADSET_TO_WORLD,
        scale_factor: float = DEFAULT_SCALE_FACTOR,
        visualize_placo: bool = False,
        control_rate_hz: int = 50,
        enable_log_data: bool = True,
        log_dir: str = "logs/arx_x5", # 修改日志目录名
        log_freq: float = 50,
        enable_camera: bool = False, # 默认关闭相机
        camera_serial_dict: Dict[str, str] = CAM_SERIAL_DICT,
        camera_width: int = 424,
        camera_height: int = 240,
        camera_fps: int = 60,
        enable_camera_depth: bool = False,
        enable_camera_compression: bool = True,
        camera_jpg_quality: int = 85,
    ):
        self.can_ports = can_ports
        # ... (相机参数保持不变) ...
        self.camera_serial_dict = camera_serial_dict
        self.camera_serial_to_name = {serial: name for name, serial in camera_serial_dict.items()}
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.camera_fps = camera_fps
        self.enable_camera_depth = enable_camera_depth
        self.enable_camera_compression = enable_camera_compression
        self.camera_jpg_quality = camera_jpg_quality
        
        super().__init__(
            robot_urdf_path=robot_urdf_path,
            manipulator_config=manipulator_config,
            R_headset_world=R_headset_world,
            floating_base=False,
            scale_factor=scale_factor,
            visualize_placo=visualize_placo,
            control_rate_hz=control_rate_hz,
            enable_log_data=enable_log_data,
            log_dir=log_dir,
            log_freq=log_freq,
            enable_camera=enable_camera,
            camera_fps=camera_fps,
        )

    def _placo_setup(self):
        super()._placo_setup()
        self.placo_arm_joint_slice: Dict[str, slice] = {}
        for arm_name, config in self.manipulator_config.items():
            # 这里假设 X5 关节命名是 joint1 ~ joint6
            # 如果是双臂，可能需要在 URDF 里区分前缀，如 right_joint1
            arm_joint_names = [f"joint{i}" for i in range(1, 7)]
            
            try:
                self.placo_arm_joint_slice[arm_name] = slice(
                    self.placo_robot.get_joint_offset(arm_joint_names[0]),
                    self.placo_robot.get_joint_offset(arm_joint_names[-1]) + 1,
                )
            except Exception as e:
                print(f"Error finding joints {arm_joint_names} in URDF. Check your URDF file.")
                raise e

    def _robot_setup(self):
        """Initializes the ARX X5 hardware interfaces."""
        # 类型注解修改为通用的
        self.arm_controllers = {} 
        
        for arm_name, can_port in self.can_ports.items():
            print(f"Setting up ARX X5 {arm_name} on CAN port: {can_port}")
            
            # --- 修改点 5: 适配 SingleArm 的初始化参数 ---
            # SingleArm 接收一个 config 字典，而不是直接接收参数
            arm_config = {
                "can_port": can_port,
                "dt": self.dt,
                "type": 0, # 0 for slave
                # 注意：SingleArm 内部通过 os.path 找 URDF，所以这里不需要传 path
                # 如果你想传 path，得去修改 single_arm.py
            }
            arm = ARXInterface(arm_config)
            
            self.arm_controllers[arm_name] = arm

        print("Going to home position...")
        for arm in self.arm_controllers.values():
            arm.go_home()

        time.sleep(1)
        print("Arms are at home.")

    # 下面的方法基本不需要动，因为接口方法名一致 (get_joint_positions, set_joint_positions 等)

    def _initialize_camera(self):
        if self.enable_camera:
            print("Initializing camera...")
            try:
                self.camera_interface = RealSenseCameraInterface(
                    width=self.camera_width,
                    height=self.camera_height,
                    fps=self.camera_fps,
                    serial_numbers=list(self.camera_serial_dict.values()),
                    enable_depth=self.enable_camera_depth,
                    enable_compression=self.enable_camera_compression,
                    jpg_quality=self.camera_jpg_quality,
                )
                self.camera_interface.start()
                print("Camera initialized successfully.")
            except Exception as e:
                print(f"Error initializing camera: {e}")
                self.camera_interface = None

    def _update_robot_state(self):
        for arm_name, controller in self.arm_controllers.items():
            q_slice = self.placo_arm_joint_slice[arm_name]
            # 确保只取前6个关节角度 (X5 有7个自由度，第7个是夹爪)
            joint_pos = controller.get_joint_positions()
            self.placo_robot.state.q[q_slice] = np.array(joint_pos)[:6]

    def _send_command(self):
        for arm_name, controller in self.arm_controllers.items():
            if self.active.get(arm_name, False):
                q_des = self.placo_robot.state.q[self.placo_arm_joint_slice[arm_name]].copy()
                # 发送前6个关节的控制指令
                # 注意：如果 SingleArm.set_joint_positions 期望包含夹爪的完整数组，
                # 可能需要在这里 append 夹爪的当前状态或目标值。
                # 通常 ARX 接口会自动处理或只控制前6个，这里直接传 6 维数组即可。
                controller.set_joint_positions(q_des)

            if "gripper_config" in self.manipulator_config[arm_name]:
                gripper_config = self.manipulator_config[arm_name]["gripper_config"]
                joint_name = gripper_config["joint_names"][0]
                gripper_target = self.gripper_pos_target[arm_name][joint_name]
                controller.set_catch_pos(gripper_target)

    def _get_robot_state_for_logging(self) -> Dict:
        return {
            "qpos": {arm: c.get_joint_positions() for arm, c in self.arm_controllers.items()},
            "qvel": {arm: c.get_joint_velocities() for arm, c in self.arm_controllers.items()},
            "qpos_des": {
                arm: self.placo_robot.state.q[self.placo_arm_joint_slice[arm]].copy()
                for arm in self.arm_controllers
            },
            "gripper_target": {
                arm: (
                    self.gripper_pos_target[arm].copy()
                    if "gripper_config" in self.manipulator_config[arm]
                    else None
                )
                for arm in self.arm_controllers
            },
        }

    def _get_camera_frame_for_logging(self) -> Dict:
        if not self.camera_interface:
            return {}
        if self.camera_interface.enable_compression:
            frames_by_serial = self.camera_interface.get_compressed_frames()
        else:
            frames_by_serial = self.camera_interface.get_frames()
        if not frames_by_serial:
            return {}
        frames_by_name = {}
        for serial, frames in frames_by_serial.items():
            camera_name = self.camera_serial_to_name.get(serial, serial)
            frames_by_name[camera_name] = frames
        return frames_by_name

    def _shutdown_robot(self):
        for _, controller in self.arm_controllers.items():
            controller.go_home()
        time.sleep(1)