# /home/xyz/ARX_X5-main/ARX_CAN/arx_can/arx_can1.sh
# source /home/xyz/ARX_X5-main/py/arx_x5_python/setup.sh
# python teleop_arx_x5_multiThread.py 2> /dev/null


import time
import numpy as np
import sys
import os
import threading
import ctypes
import subprocess
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

# ================= 路径与库配置 =================
arx_path = "/home/xyz/ARX_X5-main/py/arx_x5_python"
if arx_path not in sys.path:
    sys.path.append(arx_path)

ARX_ROOT = "/home/xyz/ARX_X5-main/py/arx_x5_python"
LIB_DIR = os.path.join(ARX_ROOT, "bimanual/lib/arx_x5_src")
LIB_PATH = os.path.join(LIB_DIR, "libarx_x5_src.so")

# 预加载 C++ 库
try:
    ctypes.CDLL(LIB_PATH, mode=ctypes.RTLD_GLOBAL)
    print("✅ 预加载底层驱动库")
except Exception as e:
    print(f"⚠️ 预加载驱动失败: {e}")

# ================= 导入模块 =================
try:
    from bimanual.script.single_arm import SingleArm
    from xrobotoolkit_teleop.common.xr_client import XrClient
    print("✅ 成功导入 SingleArm 和 XrClient")
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)

# ================= 参数配置 =================
ARM_CONFIG = {"can_port": "can1", "type": 0}
SCALE_FACTOR = 0.7    #位移比例系数
GRIPPER_OPEN_VAL = 4.9
GRIPPER_CLOSE_VAL = 0.0
POS_FILTER_ALPHA = 0.2  
ROT_FILTER_ALPHA = 0.15 

# VR 软件绝对路径
VR_APP_PATH = "/opt/apps/roboticsservice/SDKDemo/RobotUnityDemo/RobotLinuxDemo.x86_64"

class PoseFilter:
    def __init__(self, init_pos, init_rpy):
        self.curr_pos = np.array(init_pos, dtype=np.float64)
        self.curr_quat = R.from_euler('xyz', init_rpy).as_quat()
        
    def update(self, target_pos, target_rpy):
        self.curr_pos = self.curr_pos * (1 - POS_FILTER_ALPHA) + np.array(target_pos) * POS_FILTER_ALPHA
        target_quat = R.from_euler('xyz', target_rpy).as_quat()
        key_times = [0, 1]
        key_rots = R.from_quat([self.curr_quat, target_quat])
        slerp = Slerp(key_times, key_rots)
        interp_rot = slerp([ROT_FILTER_ALPHA])
        self.curr_quat = interp_rot.as_quat()[0]
        return self.curr_pos, interp_rot.as_euler('xyz')[0]

class ARXTeleop:
    def __init__(self):
        # 1. 优先重启 VR 软件
        self._restart_vr_software()

        print(">>> 正在初始化 ARX X5 机械臂...")
        self.arm = SingleArm(ARM_CONFIG)
        self.arm.gravity_compensation()
        self.arm.set_catch_pos(pos=GRIPPER_OPEN_VAL)
        print(">>> 机械臂初始化完成")

        print(">>> 正在连接 VR 服务...")
        self.vr = None
        for i in range(10): # 增加尝试次数，Unity 启动较慢
            try:
                self.vr = XrClient()
                print("✅ VR 服务连接成功")
                break
            except Exception:
                print(f"等待 VR 软件就绪... ({i+1}/10)")
                time.sleep(2)
        
        if self.vr is None:
            print("❌ 错误：无法连接到 VR 软件服务，请检查软件是否闪退")
            sys.exit(1)

        # --- 线程控制与共享变量 ---
        self.is_running = True
        self.vr_lock = threading.Lock()
        self.vr_data = {'pos': None, 'quat': None, 'grip': False, 'trigger': 0.0, 'reset': False, 'valid': False}
        self.cmd_lock = threading.Lock()
        self.robot_cmd = {'pose_xyzrpy': None, 'gripper': GRIPPER_OPEN_VAL}
        self.filter = None 

        # --- 启动多线程 ---
        self.thread_vr = threading.Thread(target=self._thread_vr_poll, daemon=True)
        self.thread_calc = threading.Thread(target=self._thread_calculate, daemon=True)
        self.thread_hw = threading.Thread(target=self._thread_hardware_control, daemon=True)

        self.thread_vr.start()
        self.thread_calc.start()
        self.thread_hw.start()

    def _restart_vr_software(self):
        """强制清理并重启 RobotLinuxDemo"""
        app_name = os.path.basename(VR_APP_PATH)
        app_dir = os.path.dirname(VR_APP_PATH)
        
        print(f"\n>>> [System] 正在重启配套软件: {app_name}")
        
        # 杀掉所有相关进程
        subprocess.run(["pkill", "-9", "-f", "RobotLinuxDemo"], stderr=subprocess.DEVNULL)
        time.sleep(1.5)

        # 启动软件
        try:
            # Unity 程序必须在它自己的目录下运行，否则找不到资源文件
            subprocess.Popen(
                [VR_APP_PATH],
                cwd=app_dir,
                preexec_fn=os.setsid,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
            print(f"✅ [System] 软件已在后台启动，路径: {app_dir}")
            print(">>> [System] 等待软件加载 (3秒)...")
            time.sleep(3) 
        except Exception as e:
            print(f"❌ [System] 启动失败: {e}")
            sys.exit(1)

    def _thread_vr_poll(self):
        print(">>> [Thread 1] VR 轮询线程启动")
        while self.is_running:
            try:
                pose_data = self.vr.get_pose_by_name("right_controller")
                grip_val = self.vr.get_key_value_by_name("right_grip")
                trigger_val = self.vr.get_key_value_by_name("right_trigger")
                btn_A = self.vr.get_button_state_by_name("A")
                
                if pose_data:
                    with self.vr_lock:
                        self.vr_data['pos'] = np.array(pose_data[:3])
                        self.vr_data['quat'] = pose_data[3:]
                        self.vr_data['grip'] = grip_val > 0.8
                        self.vr_data['trigger'] = trigger_val
                        self.vr_data['reset'] = btn_A
                        self.vr_data['valid'] = True
                time.sleep(0.001) 
            except Exception:
                time.sleep(0.01)

    def _thread_hardware_control(self):
        print(">>> [Thread 3] 硬件控制线程启动 (100Hz)")
        last_gripper = -1
        frequency = 100.0
        period = 1.0 / frequency
        next_wakeup = time.perf_counter()

        while self.is_running:
            cmd_pose = None
            cmd_gripper = GRIPPER_OPEN_VAL
            with self.cmd_lock:
                if self.robot_cmd['pose_xyzrpy'] is not None:
                    cmd_pose = self.robot_cmd['pose_xyzrpy']
                    cmd_gripper = self.robot_cmd['gripper']

            if cmd_pose is not None:
                self.arm.set_ee_pose_xyzrpy(xyzrpy=cmd_pose)

            if abs(cmd_gripper - last_gripper) > 0.05:
                self.arm.set_catch_pos(pos=float(cmd_gripper))
                last_gripper = cmd_gripper

            next_wakeup += period
            sleep_time = next_wakeup - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                next_wakeup = time.perf_counter()

    def map_vr_delta_to_robot(self, d_pos, d_euler):
        dx_vr, dy_vr, dz_vr = d_pos
        d_arm_x, d_arm_y, d_arm_z = -dz_vr, -dx_vr, dy_vr  
        vr_rot_x, vr_rot_y, vr_rot_z = d_euler
        d_arm_roll, d_arm_pitch, d_arm_yaw = -vr_rot_z, -vr_rot_x, vr_rot_y    
        return np.array([d_arm_x, d_arm_y, d_arm_z]), np.array([d_arm_roll, d_arm_pitch, d_arm_yaw])

    def _thread_calculate(self):
        print(">>> [Thread 2] 逻辑解算线程启动")
        clutch_active = False
        ref_vr_pos, ref_vr_rot = None, None
        ref_arm_pos, ref_arm_rpy = None, None
        
        time.sleep(1.0) 
        raw_pose = self.arm.get_ee_pose_xyzrpy()
        self.filter = PoseFilter(raw_pose[:3], raw_pose[3:])

        while self.is_running:
            with self.vr_lock:
                if not self.vr_data['valid']:
                    time.sleep(0.01)
                    continue
                vr_snapshot = self.vr_data.copy()

            if vr_snapshot['reset']:
                self.arm.go_home()
                self.arm.set_catch_pos(pos=GRIPPER_OPEN_VAL)
                time.sleep(0.5)
                clutch_active = False
                raw_pose = self.arm.get_ee_pose_xyzrpy()
                self.filter = PoseFilter(raw_pose[:3], raw_pose[3:])
                with self.cmd_lock:
                    self.robot_cmd['pose_xyzrpy'] = None
                continue

            target_grip = GRIPPER_OPEN_VAL - (GRIPPER_OPEN_VAL - GRIPPER_CLOSE_VAL) * vr_snapshot['trigger']
            final_pose_cmd = None
            
            if vr_snapshot['grip']: 
                curr_vr_rot_obj = R.from_quat(vr_snapshot['quat'])
                if not clutch_active:
                    clutch_active = True
                    ref_vr_pos = vr_snapshot['pos']
                    ref_vr_rot = curr_vr_rot_obj
                    raw_pose = self.arm.get_ee_pose_xyzrpy()
                    ref_arm_pos, ref_arm_rpy = np.array(raw_pose[:3]), np.array(raw_pose[3:])
                    self.filter = PoseFilter(ref_arm_pos, ref_arm_rpy)
                    print("-> Clutch ENGAGED")
                
                delta_vr_pos = vr_snapshot['pos'] - ref_vr_pos
                delta_rot_obj = ref_vr_rot.inv() * curr_vr_rot_obj
                delta_vr_euler = delta_rot_obj.as_euler('xyz', degrees=False)
                d_arm_pos, d_arm_rpy = self.map_vr_delta_to_robot(delta_vr_pos, delta_vr_euler)

                raw_target_xyz = ref_arm_pos + (d_arm_pos * SCALE_FACTOR)
                raw_target_rpy = ref_arm_rpy + d_arm_rpy
                smooth_xyz, smooth_rpy = self.filter.update(raw_target_xyz, raw_target_rpy)
                final_pose_cmd = list(smooth_xyz) + list(smooth_rpy)
            else:
                if clutch_active:
                    clutch_active = False
                    with self.cmd_lock:
                        self.robot_cmd['pose_xyzrpy'] = None
                    print("<- Clutch RELEASED")

            with self.cmd_lock:
                if final_pose_cmd is not None:
                    self.robot_cmd['pose_xyzrpy'] = final_pose_cmd
                self.robot_cmd['gripper'] = target_grip
            
            time.sleep(0.005) 

    def run(self):
        print("\n" + "="*40)
        print(" ARX X5 High-Performance Teleop Running...")
        print("="*40)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping...")
            self.is_running = False
            self.thread_hw.join()
            self.thread_vr.join()
            self.thread_calc.join()
            if self.vr: self.vr.close()
            print("Done.")

if __name__ == "__main__":
    app = ARXTeleop()
    app.run()