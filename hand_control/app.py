"""Loopback-only preset control panel. Starting the server never moves hardware."""
import argparse
import io
import json
import queue
import secrets
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import mujoco
import numpy as np
from PIL import Image

from wuji_sim import assets, framing, scene
from wuji_sim.platforms import mujoco as platform

from .core import HEARTBEAT_TIMEOUT, JOINTS, LOOP_TIMEOUT, Motion, RealHand

EVENT_DIR = Path(__file__).resolve().parents[1] / "artifacts" / "hand-control"


def load_last_fault():
    try:
        record = json.loads((EVENT_DIR / "last-fault.json").read_text())
        return record if isinstance(record, dict) and isinstance(record.get("faults"), list) else None
    except (OSError, ValueError):
        return None


def save_fault(record):
    EVENT_DIR.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, ensure_ascii=False, allow_nan=False)
    with (EVENT_DIR / "events.jsonl").open("a") as file:
        file.write(text + "\n")
    temporary = EVENT_DIR / "last-fault.tmp"
    temporary.write_text(text + "\n")
    temporary.replace(EVENT_DIR / "last-fault.json")


class Panel:
    def __init__(self, allow_real=False, sn="WH2KA01261031012"):
        self.allow_real, self.sn = allow_real, sn
        self.lock = threading.Lock()
        self.commands = queue.Queue(maxsize=16)
        self.stop_requested = threading.Event()
        self.shutdown = threading.Event()
        self.ready = threading.Event()
        self.heartbeats = {}
        self.snapshot = {"ready": False, "message": "正在加载手部模型…", "allow_real": allow_real}
        self.image = b""
        self.initialization_error = None
        self.thread = None

    def heartbeat(self, client):
        with self.lock:
            now = time.monotonic()
            self.heartbeats = {key: value for key, value in self.heartbeats.items() if now - value < 5}
            if client not in self.heartbeats and len(self.heartbeats) >= 32:
                raise ValueError("打开的控制页面过多")
            self.heartbeats[client] = now

    def heartbeat_time(self, client):
        with self.lock:
            return self.heartbeats.get(client, 0.0)

    def start(self):
        self.thread = threading.Thread(target=self.run, name="hand-control", daemon=False)
        self.thread.start()

    def close(self):
        self.stop_requested.set()
        self.shutdown.set()
        if self.thread:
            self.thread.join(timeout=8)
            if self.thread.is_alive():
                print("WARNING: 控制线程未退出，请直接检查实体手。", flush=True)

    def run(self):
        real = renderer = None
        motion = None
        message, owner, failure = "仿真预览：请选择一个手势", None, ""
        recorded_fault = load_last_fault()
        try:
            asset = assets.resolve("right", strict=True)
            view = framing.view(asset.mjcf, "right", platform.PLATFORM, "tracking")
            loaded = platform.load(asset.mjcf, scene=lambda spec: scene.add_scene(spec, "right", view),
                                   description_version=asset.expected_version)
            model, data = loaded.model, loaded.data
            names = tuple("r_" + name for name in JOINTS)
            if set(loaded.joint_names) != set(names) or len(loaded.joint_names) != 20:
                raise RuntimeError("仿真关节表与 SDK 的 20 关节表不一致")
            qpos_adr = [int(model.jnt_qposadr[model.joint(name).id]) for name in names]
            actuators = [int(model.actuator(name + "_actuator").id) for name in names]
            ranges = np.array([model.jnt_range[model.joint(name).id] for name in names])
            motion = Motion(ranges[:, 0], ranges[:, 1])
            real = RealHand(self.sn, ranges[:, 0], ranges[:, 1])
            platform.set_mit_gains(loaded, np.ones(20), np.full(20, .03))
            # A low-resolution preview keeps rendering from delaying the 100 Hz command loop.
            model.vis.quality.offsamples = 2
            renderer = scene.SceneRenderer(model, 435, 480)
            last_tick = time.monotonic()
            next_image = 0.0
            camera = scene.PREVIEW_CAMERA
            self.ready.set()
            while not self.shutdown.is_set():
                started = time.monotonic()
                loop_dt = started - last_tick
                last_tick = started
                try:
                    if self.stop_requested.is_set():
                        self.stop_requested.clear()
                        failure = real.stop()
                        motion.align(motion.q)
                        owner = None
                        # Discard queued gestures and arm requests after an operator stop.
                        while True:
                            try:
                                self.commands.get_nowait()
                            except queue.Empty:
                                break
                        message = "已停止实体跟随，保持仿真当前姿态"
                    if real.connected:
                        real.poll()
                    if real.enable_attempted and (
                        loop_dt > LOOP_TIMEOUT or started - self.heartbeat_time(owner) > HEARTBEAT_TIMEOUT
                    ):
                        raise RuntimeError("控制页面或循环超时，已停止跟随；请手动重新开启")
                    try:
                        action = self.commands.get_nowait()
                    except queue.Empty:
                        action = None
                    if action is not None:
                        kind, client = action["action"], action["client"]
                        if owner and owner != client and kind != "camera":
                            raise ValueError("另一个页面正在控制实体手，请先停止跟随")
                        if kind == "pose":
                            pose = action.get("pose")
                            # Check BOTH endpoints before accepting any real-hand trajectory.
                            if real.enable_attempted:
                                if not real.active:
                                    raise ValueError("正在使能，请等待就绪后再选择手势")
                                from .core import check_limits
                                from wuji_sim.scene import PRESET_POSES
                                if pose not in PRESET_POSES:
                                    raise ValueError("未知手势")
                                for q in (np.zeros(20), [PRESET_POSES[pose][name] for name in JOINTS]):
                                    check_limits(q, real.effective_lower, real.effective_upper)
                            motion.request(pose)
                            message = "正在过渡：" + {"open": "张开", "half_grip": "半握", "fist": "握拳", "pinch": "捏合"}[pose]
                        elif kind == "connect":
                            initial = real.connect()
                            motion.align(initial)
                            data.qpos[qpos_adr] = initial
                            data.qvel[:] = 0
                            failure = ""
                            message = "实体手已连接（未使能），仿真已对齐实际姿态"
                        elif kind == "disconnect":
                            real.close()
                            owner = None
                            message = "实体手已断开，当前只做仿真预览"
                        elif kind == "limits":
                            if not self.allow_real:
                                raise ValueError("当前仅预览；以 --allow-real 启动才能设置限位或开启跟随")
                            real.prepare_limits()
                            message = "模型软限位已应用并回读验证，实体手仍未使能"
                        elif kind == "arm":
                            if not self.allow_real:
                                raise ValueError("当前仅预览；以 --allow-real 启动才能开启跟随")
                            if started - self.heartbeat_time(client) > HEARTBEAT_TIMEOUT:
                                raise ValueError("控制页面心跳未就绪")
                            initial = real.arm(cancelled=lambda: self.stop_requested.is_set()
                                or time.monotonic() - self.heartbeat_time(client) > HEARTBEAT_TIMEOUT)
                            motion.align(initial)
                            data.qpos[qpos_adr] = initial
                            data.qvel[:] = 0
                            owner = client
                            last_tick = time.monotonic()
                            loop_dt = 0.0
                            message = "正在使能并保持当前姿态；就绪后可点击手势"
                        elif kind == "camera":
                            camera = action.get("camera")
                            if camera not in (*scene.CAMERAS, scene.PREVIEW_CAMERA):
                                raise ValueError("未知相机")
                        else:
                            raise ValueError("未知操作")
                    was_moving = bool(motion.queue)
                    if real.connected and real.enable_attempted:
                        # Derive target dt from the last send, so scheduling/render jitter cannot increase slew.
                        dt = max(0.0, time.monotonic() - real.command_time)
                        q = motion.tick(dt) if real.active else motion.q.copy()
                        real.send(q, self.heartbeat_time(owner), loop_dt)
                    else:
                        q = motion.tick(loop_dt)
                    if was_moving and not motion.queue:
                        message = "目标过渡完成，正在保持当前手势"
                    data.ctrl[actuators] = q
                    for _ in range(2):
                        mujoco.mj_step(model, data)
                    if not np.isfinite(data.qpos).all():
                        raise RuntimeError("仿真状态异常，已停止跟随")
                    if real.active and message.startswith("正在使能"):
                        message = "实体跟随已开启，选择手势后实体手将缓慢运动"
                except Exception as exc:
                    was_armed = real.enable_attempted or real.original is not None
                    stop_error = real.stop() if was_armed else ""
                    owner = None
                    motion.align(motion.q)
                    failure = str(exc) + ("；" + stop_error if stop_error else "")
                    if real.last_fault is not None and real.last_fault != recorded_fault:
                        recorded_fault = real.last_fault
                        try:
                            save_fault(recorded_fault)
                        except OSError as log_error:
                            failure += f"；诊断记录写入失败：{log_error}"
                        print(failure, flush=True)
                    message = "操作未完成；实体跟随已停止" if was_armed else "操作未完成，保持未使能"
                if started >= next_image:
                    rgb = renderer.render(data, camera)
                    buffer = io.BytesIO()
                    Image.fromarray(rgb).save(buffer, format="JPEG", quality=85)
                    with self.lock:
                        self.image = buffer.getvalue()
                    next_image = time.monotonic() + .10
                state = {
                    "ready": True, "allow_real": self.allow_real, "connected": real.connected,
                    "armed": real.active, "arming": real.enable_attempted and not real.active,
                    "limits_ready": real.limit_ready, "sn": self.sn, "firmware": real.firmware,
                    "pose": motion.pose, "moving": bool(motion.queue), "message": message,
                    "error": failure or real.stop_error, "target": motion.q.tolist(),
                    "sim": data.qpos[qpos_adr].tolist(),
                    "real": real.q.tolist() if real.q is not None else None,
                    "diagnostics": real.diagnostic_rows,
                    "last_fault": recorded_fault,
                    "feedback_age": round(time.monotonic() - min(real.state_time, real.diagnostic_time), 3)
                        if real.connected else None,
                    "lower": ranges[:, 0].tolist(), "upper": ranges[:, 1].tolist(),
                }
                with self.lock:
                    self.snapshot = state
                self.shutdown.wait(max(0.0, .01 - (time.monotonic() - started)))
        except Exception as exc:
            self.initialization_error = str(exc)
            self.ready.set()
            print("Control stopped:", exc, flush=True)
        finally:
            if real is not None:
                try:
                    real.close()
                except Exception as exc:
                    print("WARNING: 实体手清理失败，请直接检查设备：", exc, flush=True)
            if renderer is not None:
                renderer.close()
            with self.lock:
                self.snapshot.update(ready=False, armed=False, arming=False, error=self.initialization_error or "控制服务已退出")


def make_handler(panel, token, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {"http://" + host for host in hosts}
    html = (Path(__file__).with_name("index.html").read_text()).replace("__TOKEN__", token).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def reply(self, code, body, content_type="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", f"default-src 'self'; script-src 'nonce-{token}'; style-src 'unsafe-inline'; img-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def valid_host(self):
            return self.headers.get("Host") in hosts

        def do_GET(self):
            if not self.valid_host():
                return self.reply(403, {"error": "invalid host"})
            path = urlsplit(self.path).path
            if path == "/":
                return self.reply(200, html, "text/html; charset=utf-8")
            if path == "/api/state":
                with panel.lock:
                    state = dict(panel.snapshot)
                return self.reply(200, state)
            if path == "/frame.jpg":
                with panel.lock:
                    frame = panel.image
                return self.reply(200 if frame else 503, frame, "image/jpeg")
            return self.reply(404, {"error": "not found"})

        def do_POST(self):
            if (not self.valid_host() or self.headers.get("Origin") not in origins
                    or not secrets.compare_digest(self.headers.get("X-Control-Token", ""), token)):
                return self.reply(403, {"error": "invalid origin or control token"})
            if urlsplit(self.path).path != "/api/action":
                return self.reply(404, {"error": "not found"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 2048 or not self.headers.get("Content-Type", "").startswith("application/json"):
                    raise ValueError("invalid request")
                action = json.loads(self.rfile.read(length))
                if not isinstance(action, dict):
                    raise ValueError("invalid action")
                client = action.get("client")
                if not isinstance(client, str) or not 1 <= len(client) <= 64:
                    raise ValueError("invalid client")
                if action.get("action") == "heartbeat":
                    panel.heartbeat(client)
                elif action.get("action") == "stop":
                    panel.stop_requested.set()
                else:
                    if action.get("action") not in {"pose", "connect", "disconnect", "limits", "arm", "camera"}:
                        raise ValueError("invalid action")
                    if action["action"] in {"limits", "arm"} and not panel.allow_real:
                        return self.reply(403, {"error": "当前仅预览；以 --allow-real 启动才允许实体控制"})
                    if action.get("action") == "pose" and action.get("pose") not in scene.POSES:
                        raise ValueError("invalid pose")
                    if action.get("action") == "camera" and action.get("camera") not in (*scene.CAMERAS, scene.PREVIEW_CAMERA):
                        raise ValueError("invalid camera")
                    panel.commands.put_nowait(action)
                return self.reply(202, {"ok": True})
            except (ValueError, TypeError, queue.Full) as exc:
                return self.reply(400, {"error": str(exc)})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--sn", default="WH2KA01261031012")
    parser.add_argument("--allow-real", action="store_true", help="permit explicit limit setup and follow actions in the UI")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("port must be between 1024 and 65535")
    panel = Panel(args.allow_real, args.sn)
    token = secrets.token_urlsafe(32)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(panel, token, args.port))
    server.daemon_threads = True
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, interrupt)
    panel.start()
    try:
        if not panel.ready.wait(timeout=30):
            raise RuntimeError("模型加载超时")
        if panel.initialization_error:
            raise RuntimeError(panel.initialization_error)
        print(f"WUJI Hand 控制面板：http://127.0.0.1:{args.port}", flush=True)
        print("实体控制入口已开放，需在页面中主动连接并开启跟随。" if args.allow_real else
              "当前仅仿真预览；需要实体跟随时以 --allow-real 重新启动。", flush=True)
        server.serve_forever(poll_interval=.2)
    except KeyboardInterrupt:
        pass
    finally:
        panel.close()
        server.server_close()


if __name__ == "__main__":
    main()
