"""Joint mapping, bounded trajectories and the real-hand session.

Importing this module or constructing RealHand never connects to a device.
Only prepare_limits() writes soft limits; only arm() enables motor control.
"""
import math
import time
from datetime import datetime, timezone

import numpy as np

from wuji_sim import conventions, scene

JOINTS = tuple(conventions.JOINT_SUFFIXES)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
FINGER_LABELS = ("拇指", "食指", "中指", "无名指", "小指")
POSE_LABELS = {"open": "张开", "half_grip": "半握", "fist": "握拳", "pinch": "捏合"}
MAX_SPEED = 0.20  # rad/s, applied to the shared target, never raw simulated feedback.
FEEDBACK_TIMEOUT = 0.35
HEARTBEAT_TIMEOUT = 0.75
LOOP_TIMEOUT = 0.20
EFFORT_CAPS = np.array([.25, .15, .12, .08] + [.25, .08, .08, .08] * 4)


def vector(values):
    result = np.asarray(values, dtype=float)
    if result.shape != (20,) or not np.isfinite(result).all():
        raise ValueError("需要 20 个有限关节角度")
    return result.copy()


def check_limits(q, lower, upper):
    q, lower, upper = map(vector, (q, lower, upper))
    if np.any(lower >= upper):
        raise ValueError("关节限位无效")
    outside = np.flatnonzero((q < lower - 1e-6) | (q > upper + 1e-6))
    if outside.size:
        raise ValueError("超出关节限位：" + ", ".join(JOINTS[i] for i in outside))
    return q


class Motion:
    def __init__(self, lower, upper):
        self.lower, self.upper = vector(lower), vector(upper)
        self.q = check_limits(np.zeros(20), self.lower, self.upper)
        self.queue = []
        self.pose = "open"

    def align(self, q):
        self.q = check_limits(q, self.lower, self.upper)
        self.queue.clear()
        self.pose = "hold"

    def request(self, pose):
        if pose not in POSE_LABELS:
            raise ValueError("未知手势")
        target = np.array([scene.PRESET_POSES[pose][name] for name in JOINTS])
        check_limits(target, self.lower, self.upper)
        # The upstream poses validate straight paths via open, not arbitrary pose-to-pose paths.
        self.queue = [np.zeros(20)]
        if pose != "open":
            self.queue.append(target)
        self.pose = pose

    def tick(self, dt):
        if not math.isfinite(dt) or dt < 0:
            raise ValueError("时间步无效")
        if self.queue:
            delta = self.queue[0] - self.q
            # One common interpolation fraction preserves the upstream straight joint-space path.
            distance = float(np.max(np.abs(delta)))
            scale = min(1.0, MAX_SPEED * min(dt, .02) / distance) if distance else 1.0
            self.q += delta * scale
            if scale == 1.0:
                self.queue.pop(0)
        check_limits(self.q, self.lower, self.upper)
        return self.q.copy()


class RealHand:
    def __init__(self, sn, lower, upper, sdk=None, clock=time.monotonic):
        self.sn, self.lower, self.upper = sn, vector(lower), vector(upper)
        self.sdk, self.clock = sdk, clock
        self.manager = self.hand = self.publisher = None
        self.states = self.diagnostics = None
        self.q = None
        self.state_time = self.diagnostic_time = 0.0
        self.joint_status = []
        self.diagnostic_rows = []
        self.last_command = self.command_time = None
        self.arm_started = None
        self.active = False
        self.enable_attempted = False
        self.original = None
        self.firmware = ""
        self.limit_ready = False
        self.stop_error = ""
        self.tracking_bad_since = None
        self.last_fault = None

    @property
    def connected(self):
        return self.hand is not None

    def connect(self):
        if self.connected:
            raise RuntimeError("设备已经连接")
        if self.sdk is None:
            import wuji_sdk
            self.sdk = wuji_sdk
        self.manager = self.sdk.SdkManager.instance()
        try:
            device = self.manager.connect(
                sn=self.sn, device_name="preset_bridge",
                options=self.sdk.ConnectOptions(timeout_ms=1000, retry_count=1),
            )
            if not isinstance(device, self.sdk.WujiHand2):
                raise RuntimeError("设备不是 WUJI Hand 2")
            self.hand = device
            if str(device.handedness().get()).lower() not in ("right", "handedness.right"):
                raise RuntimeError("当前界面只适配右手")
            hw = device.hw_version().get()
            if (hw.major, hw.minor, hw.patch) != (0, 2, 0):
                raise RuntimeError("当前模型仅适配已核对的硬件 0.2.0")
            self.firmware = str(device.firmware_version().get())
            version = tuple(int(v) for v in self.firmware.lstrip("v").split(".")[:3])
            if version < (3, 0, 0):
                raise RuntimeError("位置控制需要固件至少 3.0.0")
            self.states = device.joint_states().subscribe()
            self.diagnostics = device.joint_diagnostics().subscribe()
            deadline = self.clock() + 3
            while self.q is None or not self.joint_status:
                self.poll()
                if self.clock() > deadline:
                    raise TimeoutError("未收到完整关节状态")
                time.sleep(.005)
            self.refresh_limits()
            return self.q.copy()
        except Exception:
            self.close()
            raise

    def poll(self):
        if not self.connected:
            return
        # Bound draining so a high-rate stream cannot starve stop/heartbeat checks.
        for _ in range(64):
            frame = self.states.recv()
            if frame is None:
                break
            positions, seen = [None] * 20, set()
            for joint in frame.joints:
                i = self.sdk.WujiHand2.nid_to_joint_index(joint.nid)
                if not 0 <= i < 20 or i in seen:
                    raise RuntimeError("关节状态映射异常")
                seen.add(i)
                positions[i] = joint.position
            if len(seen) == 20:
                self.q = vector(positions)
                self.state_time = self.clock()
        for _ in range(64):
            frame = self.diagnostics.recv()
            if frame is None:
                break
            status, rows = {}, {}
            for joint in frame.joints:
                i = self.sdk.WujiHand2.nid_to_joint_index(joint.nid)
                if not 0 <= i < 20 or i in status:
                    raise RuntimeError("关节诊断映射异常")
                status[i] = (joint.status_word.ext_state, joint.error_code_current)
                rows[i] = {"current": float(joint.current), "temperature": float(joint.mcu_temp_c_fb),
                           "error": int(joint.error_code_current)}
                if not math.isfinite(rows[i]["current"]) or not math.isfinite(rows[i]["temperature"]):
                    raise RuntimeError("实体手诊断数据非有限值")
            if len(status) == 20:
                self.joint_status = [status[i] for i in range(20)]
                self.diagnostic_rows = [rows[i] for i in range(20)]
                self.diagnostic_time = self.clock()

    def healthy(self, ready=False):
        now = self.clock()
        if not self.connected or self.q is None or len(self.joint_status) != 20:
            raise RuntimeError("实体手未连接或关节不完整")
        if now - min(self.state_time, self.diagnostic_time) > FEEDBACK_TIMEOUT:
            raise RuntimeError("实体手反馈超时")
        faults = self.active_faults()
        if faults:
            self.last_fault = {
                "timestamp": datetime.now(timezone.utc).isoformat(), "source": "控制台诊断快照",
                "faults": faults, "positions": self.q.tolist(),
                "last_target": self.last_command.tolist() if self.last_command is not None else None,
            }
            level = "运行提示" if all(f["severity"] == "Info" for f in faults) else "关节异常"
            details = "；".join(f'{f["label"]}（NID {f["nid"]}）{f["hex"]} {f["name"]}' for f in faults)
            raise RuntimeError(f"{level}触发保护停止：{details}")
        if ready and any(state != 1 for state, _ in self.joint_status):
            raise RuntimeError("全部关节必须处于 Ready，不能有其他控制程序")
        check_limits(self.q, self.lower, self.upper)

    def active_faults(self):
        catalog = getattr(getattr(self.sdk, "WujiHand2", None), "describe_error", None)
        result = []
        for i, (_, code) in enumerate(self.joint_status):
            if not code:
                continue
            info = (catalog(code) if catalog else None) or {}
            result.append({
                "index": i, "nid": i // 4 * 5 + i % 4 + 1,
                "joint": f"{FINGERS[i // 4]}.S{i % 4 + 1}",
                "label": f"{FINGER_LABELS[i // 4]} S{i % 4 + 1}",
                "code": int(code), "hex": f"0x{code:04X}",
                "name": info.get("name", "未知代码"), "severity": info.get("severity", "Unknown"),
                "clear_policy": info.get("clear_policy", "Unknown"),
                "description": info.get("desc_zh") or info.get("desc", "SDK 未识别此代码"),
                "cause": info.get("cause_zh") or info.get("cause", ""),
                "resolution": info.get("resolution_zh") or info.get("resolution", "请核对设备日志"),
            })
        return result

    def refresh_limits(self):
        lower, upper, enabled = [], [], []
        for i in range(20):
            prefix = f"{FINGERS[i // 4]}.S{i % 4 + 1}"
            lower.append(self.hand.get(prefix + ".soft_pos_min"))
            upper.append(self.hand.get(prefix + ".soft_pos_max"))
            enabled.append(self.hand.get(prefix + ".soft_limit_enabled"))
        self.limit_ready = bool(
            all(flag == 1 for flag in enabled) and np.isfinite(lower).all() and np.isfinite(upper).all()
            and np.all(np.array(lower) < np.array(upper))
        )
        if self.limit_ready:
            self.effective_lower = np.maximum(self.lower, lower)
            self.effective_upper = np.minimum(self.upper, upper)
        else:
            self.effective_lower, self.effective_upper = self.lower.copy(), self.upper.copy()

    def prepare_limits(self):
        """Explicit, separate operator action. Never enables joints or broadens an active limit."""
        if self.active or self.enable_attempted:
            raise RuntimeError("先停止跟随，再设置限位")
        self.poll()
        self.healthy(ready=True)
        for i in range(20):
            prefix = f"{FINGERS[i // 4]}.S{i % 4 + 1}"
            enabled = self.hand.get(prefix + ".soft_limit_enabled")
            if enabled == 1:
                lo = float(self.hand.get(prefix + ".soft_pos_min"))
                hi = float(self.hand.get(prefix + ".soft_pos_max"))
                if not math.isfinite(lo + hi) or lo >= hi:
                    raise RuntimeError(f"{prefix} 现有限位无效，需要人工检查")
                # Keep existing device limits, even when narrower than the model.
                continue
            self.hand.set(prefix + ".soft_pos_min", float(self.lower[i]))
            self.hand.set(prefix + ".soft_pos_max", float(self.upper[i]))
            self.hand.set(prefix + ".soft_limit_enabled", 1)
        self.refresh_limits()
        if not self.limit_ready:
            raise RuntimeError("设备限位回读未通过，保持未使能")

    def arm(self, cancelled=lambda: False):
        if cancelled():
            raise RuntimeError("操作已取消，保持未使能")
        if self.stop_error or self.original is not None:
            raise RuntimeError("上次停止或参数恢复未完成，请检查终端和实体手后重新启动")
        if self.active or self.enable_attempted:
            raise RuntimeError("跟随已经开启或正在开启")
        self.poll()
        self.healthy(ready=True)
        self.refresh_limits()
        if not self.limit_ready:
            raise RuntimeError("实体软限位尚未启用，请先应用模型限位（不会运动）")
        self.poll()
        self.healthy(ready=True)
        initial = check_limits(self.q, self.effective_lower, self.effective_upper)
        self.original = {
            "mode": self.hand.control_mode().get(),
            "effort": vector(self.hand.effort_limit().get()).tolist(),
            "cutoff": self.hand.position_command_low_pass_cutoff_frequency().get(),
        }
        try:
            self.hand.control_mode().set(self.sdk.ControlMode.Position)
            # Read after selecting Position: the previous mode may express effort in other units.
            limits = vector(self.hand.effort_limit().get())
            if np.any(limits <= 0):
                raise RuntimeError("关节力矩上限必须大于 0")
            self.hand.effort_limit().set(np.minimum(limits, EFFORT_CAPS).tolist())
            reported = vector(self.hand.effort_limit().get())
            if not np.allclose(reported, np.minimum(limits, EFFORT_CAPS), rtol=1e-4, atol=1e-6):
                raise RuntimeError("力矩限制回读不一致")
            self.hand.position_command_low_pass_cutoff_frequency().set(40.0)
            # Re-read immediately before enabling; never jump to an old preview pose.
            self.poll()
            self.healthy(ready=True)
            initial = check_limits(self.q, self.effective_lower, self.effective_upper)
            self.publisher = self.hand.joint_command().publish()
            self.publisher.send([self.sdk.JointCommand(float(q), 0.0, 0.0) for q in initial])
            self.last_command, self.command_time = initial.copy(), self.clock()
            self.enable_attempted = True
            self.arm_started = self.clock()
            self.tracking_bad_since = None
            if cancelled():
                raise RuntimeError("操作已取消，保持未使能")
            self.hand.enable()
            return initial
        except Exception:
            self.stop()
            raise

    def send(self, q, heartbeat, loop_dt):
        try:
            self._send_checked(q, heartbeat, loop_dt)
        except Exception:
            self.stop()
            raise

    def _send_checked(self, q, heartbeat, loop_dt):
        if not self.enable_attempted:
            return
        self.healthy()
        now = self.clock()
        if now - heartbeat > HEARTBEAT_TIMEOUT or not math.isfinite(loop_dt) or loop_dt > LOOP_TIMEOUT:
            raise RuntimeError("界面心跳或控制循环超时，已停止实体跟随")
        q = check_limits(q, self.effective_lower, self.effective_upper)
        allowed = MAX_SPEED * min(now - self.command_time, .02) + 1e-6
        if np.max(np.abs(q - self.last_command)) > allowed:
            raise RuntimeError("目标变化超过限速，已停止实体跟随")
        if any(state not in (1, 2) for state, _ in self.joint_status):
            raise RuntimeError("关节离开可控状态")
        if not self.active:
            if all(state == 2 for state, _ in self.joint_status):
                self.active = True
            elif now - self.arm_started > 2:
                raise RuntimeError("关节使能超时")
            # Until every joint is Enabled, send the measured hold pose only.
            q = self.last_command.copy()
        elif any(state != 2 for state, _ in self.joint_status):
            raise RuntimeError("关节意外失能，停止跟随")
        if self.active and np.max(np.abs(q - self.q)) > .25:
            if self.tracking_bad_since is None:
                self.tracking_bad_since = now
            elif now - self.tracking_bad_since > .5:
                raise RuntimeError("实体手跟随偏差持续超过 0.25 rad，可能受阻或力矩不足，请现场检查")
        else:
            self.tracking_bad_since = None
        self.publisher.send([self.sdk.JointCommand(float(value), 0.0, 0.0) for value in q])
        self.last_command, self.command_time = q.copy(), now

    def stop(self):
        errors = []
        disabled = not self.enable_attempted
        if self.enable_attempted and self.hand is not None:
            try:
                self.hand.disable()
                disabled = True
            except Exception as exc:
                errors.append(f"失能失败：{exc}")
                try:
                    self.hand.emergency_stop()
                    disabled = True
                except Exception as emergency:
                    errors.append(f"急停发送失败：{emergency}；请直接检查实体手")
        if self.publisher is not None:
            try:
                self.publisher.close()
            except Exception as exc:
                errors.append(str(exc))
        self.publisher = None
        if self.original is not None and disabled:
            try:
                self.hand.control_mode().set(self.original["mode"])
                self.hand.effort_limit().set(self.original["effort"])
                self.hand.position_command_low_pass_cutoff_frequency().set(self.original["cutoff"])
                self.original = None
            except Exception as exc:
                errors.append(f"参数恢复失败：{exc}")
        self.active = False
        # Preserve the pending disable obligation if both stop requests failed.
        self.enable_attempted = not disabled
        self.stop_error = "；".join(errors)
        return self.stop_error

    def close(self):
        self.stop()
        if self.enable_attempted or self.original is not None:
            raise RuntimeError(self.stop_error)
        for sub in (self.states, self.diagnostics):
            if sub is not None:
                sub.close()
        if self.manager is not None:
            self.manager.disconnect_all()
        self.hand = self.manager = self.states = self.diagnostics = None
        self.q, self.joint_status, self.diagnostic_rows = None, [], []
        self.limit_ready = False
