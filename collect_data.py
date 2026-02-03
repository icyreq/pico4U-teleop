
# /home/xyz/ARX_X5-main/ARX_CAN/arx_can/arx_can1.sh
# source /home/xyz/ARX_X5-main/py/arx_x5_python/setup.sh
# python collect_data.py 2> /dev/null

import time
import numpy as np
import sys
import os
import threading
import ctypes
import subprocess
import cv2
import json
import curses
import queue
import shutil
import pandas as pd
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

# ================= 路径与库配置 =================
arx_path = "/home/xyz/ARX_X5-main/py/arx_x5_python"
if arx_path not in sys.path:
    sys.path.append(arx_path)

ARX_ROOT = "/home/xyz/ARX_X5-main/py/arx_x5_python"
LIB_DIR = os.path.join(ARX_ROOT, "bimanual/lib/arx_x5_src")
LIB_PATH = os.path.join(LIB_DIR, "libarx_x5_src.so")
VR_APP_PATH = "/opt/apps/roboticsservice/SDKDemo/RobotUnityDemo/RobotLinuxDemo.x86_64"

# ================= 预加载 C++ 库 =================
try:
    ctypes.CDLL(LIB_PATH, mode=ctypes.RTLD_GLOBAL)
except Exception as e:
    print(f"⚠️ 预加载驱动失败: {e}")

# ================= 导入模块 =================
try:
    import pyrealsense2 as rs
    from bimanual.script.single_arm import SingleArm
    from xrobotoolkit_teleop.common.xr_client import XrClient
except ImportError as e:
    print(f"❌ 导入失败: {e}")
    sys.exit(1)

# ================= 配置 =================
DATASET_ROOT = Path("lerobot_dataset_v2")
FPS = 30
Control_DT = 1.0 / FPS

class AsyncRealSense:
    """ 异步相机：零阻塞读取 """
    def __init__(self, width=640, height=480, fps=30):
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        self.profile = self.pipeline.start(self.config)
        self.align = rs.align(rs.stream.color)
        self.frame = None
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _update(self):
        while self.running:
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=1000)
                aligned_frames = self.align.process(frames)
                color_frame = aligned_frames.get_color_frame()
                if color_frame:
                    img = np.asanyarray(color_frame.get_data())
                    with self.lock:
                        self.frame = img
            except:
                time.sleep(0.01)

    def get_frame(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running = False
        self.thread.join()
        self.pipeline.stop()

class LeRobotV2Writer:
    """
    专门用于处理 LeRobot V2.0 格式的数据写入器。
    包含增量统计更新，后台 Parquet/MP4 写入。
    """
    def __init__(self, root_dir: Path):
        self.root_dir = root_dir
        self.data_dir = root_dir / "data/chunk-000"
        self.video_dir = root_dir / "videos/chunk-000/observation.images.main"
        self.meta_dir = root_dir / "meta"
        
        # 创建目录结构
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.meta_dir.mkdir(parents=True, exist_ok=True)

        # 内存 Buffer (Recording 时使用)
        self.reset_buffer()
        
        # 扫描现有 Episode ID
        existing = list(self.data_dir.glob("episode_*.parquet"))
        if existing:
            ids = [int(p.stem.split('_')[1]) for p in existing]
            self.episode_count = max(ids) + 1
        else:
            self.episode_count = 0

        # 全局帧索引计数器 (用于 global index)
        self.global_frame_counter = 0
        # 如果是继续录制，需要计算之前的总帧数
        if self.episode_count > 0 and (self.meta_dir / "info.json").exists():
            with open(self.meta_dir / "info.json", 'r') as f:
                info = json.load(f)
                self.global_frame_counter = info.get("total_frames", 0)

        # 统计数据缓存 (Mean, Min, Max, Count, Sum, SumSq)
        self.stats_cache = self._load_or_init_stats()

        # 后台保存队列
        self.save_queue = queue.Queue()
        self.is_saving = False
        self.save_thread = threading.Thread(target=self._worker_save, daemon=True)
        self.save_thread.start()

    def _load_or_init_stats(self):
        # 初始化用于增量计算的结构
        return {
            "count": 0,
            "observation.state": {"min": None, "max": None, "sum": None, "sq_sum": None},
            "action": {"min": None, "max": None, "sum": None, "sq_sum": None}
            # 图像通常不需要手动算 stats，LeRobot 加载器会处理，或者使用 ImageNet 标准
        }

    def reset_buffer(self):
        self.buffer_imgs = []   # List of H,W,C uint8
        self.buffer_states = [] # List of (7,) float
        self.buffer_time = []   # List of float (timestamp)

    def add_frame(self, img, state):
        # 极速写入内存，避免卡顿
        self.buffer_imgs.append(img)
        self.buffer_states.append(state)
        # 记录相对时间戳 (从 0 开始)
        if not self.buffer_time:
            self.start_time = time.time()
            self.buffer_time.append(0.0)
        else:
            self.buffer_time.append(time.time() - self.start_time)

    def finish_episode(self):
        # 将内存数据打包放入队列，主线程立即返回
        if len(self.buffer_imgs) < 10:
            print("[Writer] Episode too short, discarded.")
            self.reset_buffer()
            return

        packet = {
            "id": self.episode_count,
            "imgs": list(self.buffer_imgs),
            "states": np.array(self.buffer_states, dtype=np.float32),
            "times": np.array(self.buffer_time, dtype=np.float32)
        }
        self.episode_count += 1
        self.save_queue.put(packet)
        self.reset_buffer()

    def _worker_save(self):
        while True:
            packet = self.save_queue.get()
            self.is_saving = True
            try:
                self._save_to_disk(packet)
            except Exception as e:
                print(f"❌ Save Error: {e}")
            finally:
                self.is_saving = False
                self.save_queue.task_done()

    def _save_to_disk(self, packet):
        ep_id = packet['id']
        imgs = packet['imgs']
        states = packet['states'] # (T, 7)
        times = packet['times']
        length = len(imgs)
        
        # 1. 保存视频 (MP4)
        video_path = self.video_dir / f"episode_{ep_id:06d}.mp4"
        h, w, c = imgs[0].shape
        # LeRobot 推荐 mp4v 或者 avc1
        out = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*'mp4v'), FPS, (w, h))
        for img in imgs:
            out.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        out.release()

        # 2. 构建 Action 和 DataFrame
        # LeRobot 惯例: Action[t] = State[t+1]
        # 最后一帧 Action 通常复制上一帧或设为0，这里我们复制最后一帧状态
        actions = np.zeros_like(states)
        actions[:-1] = states[1:]
        actions[-1] = states[-1]

        # 构建数据字典
        data = {
            "observation.state": list(states),
            "action": list(actions),
            "episode_index": [ep_id] * length,
            "frame_index": list(range(length)),
            "timestamp": list(times),
            "next.done": [False] * length,
            "index": list(range(self.global_frame_counter, self.global_frame_counter + length))
        }
        data["next.done"][-1] = True # 最后一帧 done=True
        
        self.global_frame_counter += length

        # 保存 Parquet
        df = pd.DataFrame(data)
        parquet_path = self.data_dir / f"episode_{ep_id:06d}.parquet"
        df.to_parquet(parquet_path)

        # 3. 更新统计数据 (Incremental Update)
        self._update_stats(states, actions)
        
        # 4. 写入 meta/info.json
        self._write_info_json()
        
        # 5. 写入 meta/stats.json (V2.0 Requirement)
        self._write_stats_json()

        print(f"✅ Saved Episode {ep_id} (Frames: {length})")

    def _update_stats(self, states, actions):
        """ 使用增量方式更新全局 Min/Max/Sum/SumSq """
        for name, data in [("observation.state", states), ("action", actions)]:
            curr_min = np.min(data, axis=0)
            curr_max = np.max(data, axis=0)
            curr_sum = np.sum(data, axis=0)
            curr_sq_sum = np.sum(data**2, axis=0)
            count = len(data)

            s = self.stats_cache[name]
            
            # 初始化
            if s["min"] is None:
                s["min"] = curr_min
                s["max"] = curr_max
                s["sum"] = curr_sum
                s["sq_sum"] = curr_sq_sum
            else:
                s["min"] = np.minimum(s["min"], curr_min)
                s["max"] = np.maximum(s["max"], curr_max)
                s["sum"] += curr_sum
                s["sq_sum"] += curr_sq_sum
        
        self.stats_cache["count"] += len(states)

    def _write_stats_json(self):
        """ 生成 V2.0 stats.json: {key: {mean, std, min, max}} """
        total_count = self.stats_cache["count"]
        if total_count == 0: return

        final_stats = {}
        for key in ["observation.state", "action"]:
            s = self.stats_cache[key]
            mean = s["sum"] / total_count
            # Std = sqrt( E[x^2] - (E[x])^2 )
            variance = (s["sq_sum"] / total_count) - (mean ** 2)
            # 防止浮点误差导致负数
            variance = np.maximum(variance, 0)
            std = np.sqrt(variance)

            final_stats[key] = {
                "mean": mean.tolist(),
                "std": std.tolist(),
                "min": s["min"].tolist(),
                "max": s["max"].tolist()
            }
        
        with open(self.meta_dir / "stats.json", "w") as f:
            json.dump(final_stats, f, indent=4)

    def _write_info_json(self):
        info = {
            "codebase_version": "v2.0",
            "robot_type": "arx_x5",
            "fps": FPS,
            "total_episodes": self.episode_count,
            "total_frames": self.global_frame_counter,
            "total_videos": self.episode_count,
            "features": {
                "observation.state": {
                    "dtype": "float32",
                    "shape": [7],
                    "names": ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"]
                },
                "action": {
                    "dtype": "float32",
                    "shape": [7],
                    "names": ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"]
                },
                "observation.images.main": {
                    "dtype": "video",
                    "shape": [480, 640, 3],
                    "names": ["height", "width", "channel"],
                    "info": {"video.fps": FPS, "video.codec": "mp4v"}
                }
            }
        }
        with open(self.meta_dir / "info.json", "w") as f:
            json.dump(info, f, indent=4)

# ================= 逻辑控制 (Pose Filter) =================
class PoseFilter:
    def __init__(self, init_pos, init_rpy):
        self.curr_pos = np.array(init_pos, dtype=np.float64)
        self.curr_quat = R.from_euler('xyz', init_rpy).as_quat()
        self.alpha_pos = 0.2
        self.alpha_rot = 0.15

    def update(self, target_pos, target_rpy):
        self.curr_pos = self.curr_pos * (1 - self.alpha_pos) + np.array(target_pos) * self.alpha_pos
        target_quat = R.from_euler('xyz', target_rpy).as_quat()
        key_rots = R.from_quat([self.curr_quat, target_quat])
        slerp = Slerp([0, 1], key_rots)
        interp_rot = slerp([self.alpha_rot])
        self.curr_quat = interp_rot.as_quat()[0]
        return self.curr_pos, interp_rot.as_euler('xyz')[0]

# ================= 核心管理器 =================
class ARXTeleopManager:
    def __init__(self):
        self._restart_vr_software()
        
        print(">>> Init Arm...")
        self.arm = SingleArm({"can_port": "can1", "type": 0})
        self.arm.gravity_compensation()
        self.arm.set_catch_pos(pos=4.9)
        
        print(">>> Init VR...")
        self.vr = None
        for i in range(10):
            try:
                self.vr = XrClient()
                if self.vr: break
            except:
                time.sleep(1)
        if not self.vr: raise RuntimeError("VR Connect Fail")

        print(">>> Init Camera & Writer...")
        self.cam = AsyncRealSense(fps=FPS)
        self.writer = LeRobotV2Writer(DATASET_ROOT)

        self.running = True
        self.is_recording = False
        
        # 数据交换
        self.vr_data = {'pos': None, 'quat': None, 'grip': False, 'trigger': 0.0, 'reset': False, 'valid': False}
        self.robot_cmd = {'pose': None, 'gripper': 4.9}
        self.curr_ee_pose = None
        
        self.lock_vr = threading.Lock()
        self.lock_cmd = threading.Lock()

        # 启动线程
        self.threads = [
            threading.Thread(target=self._thread_vr, daemon=True),
            threading.Thread(target=self._thread_solver, daemon=True),
            threading.Thread(target=self._thread_hw, daemon=True)
        ]
        for t in self.threads: t.start()

    def _restart_vr_software(self):
        subprocess.run(["pkill", "-9", "-f", "RobotLinuxDemo"], stderr=subprocess.DEVNULL)
        time.sleep(0.5)
        app_dir = os.path.dirname(VR_APP_PATH)
        subprocess.Popen([VR_APP_PATH], cwd=app_dir, preexec_fn=os.setsid, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(3)

    def _thread_vr(self):
        while self.running:
            try:
                p = self.vr.get_pose_by_name("right_controller")
                g = self.vr.get_key_value_by_name("right_grip")
                t = self.vr.get_key_value_by_name("right_trigger")
                b = self.vr.get_button_state_by_name("A")
                if p:
                    with self.lock_vr:
                        self.vr_data.update({'pos': np.array(p[:3]), 'quat': p[3:], 'grip': g>0.8, 'trigger': t, 'reset': b, 'valid': True})
                time.sleep(0.002)
            except: time.sleep(0.01)

    def _thread_hw(self):
        """ 100Hz 硬件控制 """
        last_g = -1
        while self.running:
            start = time.perf_counter()
            c_p, c_g = None, 4.9
            with self.lock_cmd:
                c_p = self.robot_cmd['pose']
                c_g = self.robot_cmd['gripper']
            
            if c_p is not None:
                self.arm.set_ee_pose_xyzrpy(xyzrpy=c_p)
                self.curr_ee_pose = c_p
            if abs(c_g - last_g) > 0.05:
                self.arm.set_catch_pos(pos=float(c_g))
                last_g = c_g
            
            elapsed = time.perf_counter() - start
            if elapsed < 0.01: time.sleep(0.01 - elapsed)

    def _thread_solver(self):
        """ 坐标映射逻辑 """
        clutch = False
        ref_vr_p, ref_vr_r = None, None
        ref_arm_p, ref_arm_r = None, None
        p_filter = None
        scale = 0.7
        
        time.sleep(1)
        curr = self.arm.get_ee_pose_xyzrpy()
        p_filter = PoseFilter(curr[:3], curr[3:])

        while self.running:
            with self.lock_vr: vr = self.vr_data.copy()
            if not vr['valid']: 
                time.sleep(0.01)
                continue
            
            if vr['reset']:
                self.arm.go_home()
                self.arm.set_catch_pos(pos=4.9)
                time.sleep(1)
                clutch = False
                curr = self.arm.get_ee_pose_xyzrpy()
                p_filter = PoseFilter(curr[:3], curr[3:])
                with self.lock_cmd: self.robot_cmd['pose'] = None
                continue

            target_g = 4.9 - (4.9 * vr['trigger'])
            final_p = None

            if vr['grip']:
                cur_rot = R.from_quat(vr['quat'])
                if not clutch:
                    clutch = True
                    ref_vr_p = vr['pos']
                    ref_vr_r = cur_rot
                    raw = self.arm.get_ee_pose_xyzrpy()
                    ref_arm_p, ref_arm_r = np.array(raw[:3]), np.array(raw[3:])
                    p_filter = PoseFilter(ref_arm_p, ref_arm_r)
                
                d_pos = vr['pos'] - ref_vr_p
                d_rot = ref_vr_r.inv() * cur_rot
                d_eul = d_rot.as_euler('xyz', degrees=False)
                
                # Mapping: VR(x,y,z) -> Arm(-z, -x, y)
                d_arm = np.array([-d_pos[2], -d_pos[0], d_pos[1]]) * scale
                d_rpy = np.array([-d_eul[2], -d_eul[0], d_eul[1]])
                
                t_xyz = ref_arm_p + d_arm
                t_rpy = ref_arm_r + d_rpy
                s_xyz, s_rpy = p_filter.update(t_xyz, t_rpy)
                final_p = list(s_xyz) + list(s_rpy)
            else:
                clutch = False
                with self.lock_cmd: self.robot_cmd['pose'] = None
            
            with self.lock_cmd:
                if final_p: self.robot_cmd['pose'] = final_p
                self.robot_cmd['gripper'] = target_g
            time.sleep(0.005)

    def close(self):
        self.running = False
        self.cam.stop()
        if self.vr: self.vr.close()

# ================= UI Loop =================
def main(stdscr, mgr):
    curses.curs_set(0)
    stdscr.nodelay(True)
    curses.start_color()
    curses.init_pair(1, curses.COLOR_WHITE, curses.COLOR_BLACK)
    curses.init_pair(2, curses.COLOR_WHITE, curses.COLOR_RED) # Rec
    curses.init_pair(3, curses.COLOR_BLACK, curses.COLOR_GREEN) # Saving

    mgr.arm.go_home()
    
    while True:
        loop_start = time.time()
        img = mgr.cam.get_frame()
        
        # Display
        if img is not None:
            disp = cv2.resize(img, (640, 480))
            txt = "REC" if mgr.is_recording else "IDLE"
            col = (0,0,255) if mgr.is_recording else (0,255,0)
            cv2.putText(disp, txt, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, col, 2)
            cv2.imshow("VR Teleop", cv2.cvtColor(disp, cv2.COLOR_RGB2BGR))
            cv2.waitKey(1)

        # Input
        key = stdscr.getch()
        if key == ord('q'):
            break
        elif key == ord(' '):
            # 关键：这里只切换标志位，不涉及IO操作，解决卡顿
            if not mgr.is_recording:
                # Start
                mgr.is_recording = True
                mgr.writer.reset_buffer() # O(1) op
            else:
                # Stop
                mgr.is_recording = False
                mgr.writer.finish_episode() # Push to queue (Fast)

        # Recording (30Hz)
        if mgr.is_recording and img is not None:
            # 获取 7维 状态: [J1...J6, Gripper]
            # 必须保证 get_joint_positions 返回包含夹爪的列表
            j_pos = mgr.arm.get_joint_positions() 
            # 如果硬件接口返回6维，手动补上夹爪值
            if len(j_pos) == 6:
                with mgr.lock_cmd:
                    g_val = mgr.robot_cmd['gripper']
                j_pos = list(j_pos) + [g_val]
            
            mgr.writer.add_frame(img, np.array(j_pos))

        # UI Update
        stdscr.erase()
        stdscr.addstr(0,0, "ARX LeRobot V2 Recorder", curses.color_pair(1))
        if mgr.is_recording:
            stdscr.addstr(2,0, f"RECORDING... Frames: {len(mgr.writer.buffer_imgs)}", curses.color_pair(2))
        else:
            if mgr.writer.is_saving:
                q_sz = mgr.writer.save_queue.qsize()
                stdscr.addstr(2,0, f"SAVING to DISK... Queue: {q_sz}", curses.color_pair(3))
            else:
                stdscr.addstr(2,0, "IDLE. Press SPACE.", curses.color_pair(1))
        
        stdscr.addstr(4,0, f"Total Episodes: {mgr.writer.episode_count}")
        stdscr.refresh()

        elapsed = time.time() - loop_start
        if elapsed < Control_DT:
            time.sleep(Control_DT - elapsed)

if __name__ == "__main__":
    manager = ARXTeleopManager()
    try:
        curses.wrapper(main, manager)
    except KeyboardInterrupt:
        pass
    finally:
        manager.close()
        cv2.destroyAllWindows()