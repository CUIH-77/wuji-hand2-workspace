#!/usr/bin/env python3
"""Run a guarded Hand 2 cube simulation using the existing CPU MuJoCo env.

This program never imports the hand SDK or connects to hardware. Training-only
EntityCfg wrappers are replaced by plain containers; the upstream MuJoCo scene,
observation builder and policy are reused; drive output and the
evaluation loop are guarded locally. Nothing here is approved for real control.
"""
from __future__ import annotations

import argparse
import ast
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import types
import zipfile

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT / "wuji-mjlab"
TASK = REPO / "src/wuji_mjlab/tasks/reorient"
ARCHIVE = Path.home() / ".cache/wuji-sim/wuji-mjlab-v2026.10.22-assets.zip"
ARCHIVE_SHA256 = "3a2cc3362a2aec1df6db8ec1b4007174d2ccbf7595c968e33e2b542548d53654"


def load_file(name, path, *, omit=None, namespace=None):
    """Import a checked-out source file without triggering task registration."""
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__dict__.update({k: v for k, v in (namespace or {}).items() if not k.startswith("__")})
    sys.modules[name] = module
    tree = ast.parse(path.read_text(), filename=str(path))
    if omit:
        tree.body = [node for node in tree.body if not omit(node)]
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module


def load_runtime():
    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(REPO / "deploy/reorient"))
    from wuji_mjlab.assets.robots.wuji_hand2.wuji_hand2_cfg import (
        _get_spec, wuji_hand2_xml_path,
    )
    from wuji_mjlab.assets.objects.inhand_object import object_cfg

    # These two declarations alone need the training framework. Their numeric
    # inputs are still imported, and used to construct equivalent plain configs.
    def omit_training(node):
        if isinstance(node, ast.ImportFrom):
            return bool(node.module and node.module.startswith(("mjlab", "wuji_mjlab")))
        if isinstance(node, ast.Assign):
            return any(isinstance(t, ast.Name) and t.id == "REORIENT_HAND2_ROBOT_INIT_STATE"
                       for t in node.targets)
        return isinstance(node, ast.FunctionDef) and node.name == "hand2_cube_init_state"

    constants = load_file("cube_task_constants", TASK / "config/wuji_hand2/hand2_constants.py",
                          omit=omit_training, namespace={
                              "WUJI_HAND2_JIG_TABLE_MESH": REPO / "src/wuji_mjlab/assets/robots/wuji_hand2/meshes/right/jig_table.STL",
                          })
    scene = load_file("cube_scene_helpers", TASK / "tooling/scene_builder.py")

    def profile(hand, side):
        if hand != "hand2" or side != "right":
            raise ValueError("This local runner supports Hand 2 right only")
        robot = types.SimpleNamespace(spec_fn=lambda: constants.get_hand2_reorient_spec(
            lambda: _get_spec(wuji_hand2_xml_path("right"))))
        initial = types.SimpleNamespace(pos=constants.REORIENT_HAND2_ROOT_POS,
                                        rot=constants.REORIENT_HAND2_ROOT_ROT,
                                        joint_pos=constants.REORIENT_HAND2_JOINT_POS)
        cube = types.SimpleNamespace(pos=constants.REORIENT_HAND2_CUBE_INIT_POS[side],
                                     rot=constants.REORIENT_HAND2_CUBE_INIT_ROT)
        return robot, initial, cube

    scene._resolve_hand_profile = profile
    object_cfg.get_inhand_object_cfg = lambda edge_m=None: types.SimpleNamespace(
        spec_fn=partial(object_cfg._get_spec, edge_m))
    display = load_file("cube_eval_display", TASK / "tooling/eval_display.py")

    def omit_eval_imports(node):
        return isinstance(node, ast.ImportFrom) and bool(
            node.module and node.module.startswith("wuji_mjlab.tasks.reorient.tooling"))

    evaluator = load_file("cube_official_eval", TASK / "tooling/eval_core.py",
                          omit=omit_eval_imports,
                          namespace={**scene.__dict__, "EvalDisplay": display.EvalDisplay})
    return evaluator, scene, object_cfg


def prepare_policy():
    if not ARCHIVE.is_file():
        raise FileNotFoundError(f"Expected the already-downloaded release: {ARCHIVE}")
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("Release archive checksum mismatch")
    dest = ROOT / "artifacts/cube-sim/assets/hand2"
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE) as z:
        for filename in ("policy.onnx", "config.json"):
            name = "wuji-mjlab-v2026.10.22-assets/reorient/checkpoints/hand2/" + filename
            content = z.read(name)
            path = dest / filename
            if not path.exists() or path.read_bytes() != content:
                path.write_bytes(content)
    return dest / "policy.onnx"


def camera_for(scene):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-0.075, 0.005, 0.59]
    cam.distance = 0.58
    cam.azimuth = 145
    cam.elevation = -38
    return cam


def export_video(scene, frames, output, edge_mm, mass_g):
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw

    # Hide collision overlays and axes, retain the actual textured object.
    opt = mujoco.MjvOption()
    opt.geomgroup[3:] = 0
    opt.geomgroup[1] = 1
    cam = camera_for(scene)
    scene.model.vis.global_.offwidth = 960
    scene.model.vis.global_.offheight = 720
    with mujoco.Renderer(scene.model, height=720, width=960) as renderer:
        with imageio.get_writer(str(output / "preview.mp4"), fps=25, codec="libx264",
                                quality=8, macro_block_size=None) as writer:
            spacing = np.median(np.diff([row['time'] for row in frames])) if len(frames)>1 else .02
            chosen = frames[::max(1, round(.04 / max(float(spacing), .0001)))]
            if chosen[-1] is not frames[-1]:
                chosen.append(frames[-1])
            for i, row in enumerate(chosen):
                scene.data.qpos[:] = row["qpos"]
                scene.data.mocap_pos[:] = row["mocap_pos"]
                scene.data.mocap_quat[:] = row["mocap_quat"]
                mujoco.mj_forward(scene.model, scene.data)
                renderer.update_scene(scene.data, camera=cam, scene_option=opt)
                picture = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(picture)
                draw.rectangle((0, 0, 960, 44), fill=(20, 25, 35))
                draw.text((15, 14), f"Hand 2 | cube {edge_mm:g} mm | assumed mass {mass_g:.2f} g | trial 1 | t={row['time']:.2f}s",
                          fill="white")
                pixels = np.asarray(picture)
                writer.append_data(pixels)
                if i in (0, len(chosen) // 2, len(chosen) - 1):
                    picture.save(output / f"frame-{i:04d}.png")


def replay(path, evaluator, playback_speed=.25):
    info = json.loads((path / "result.json").read_text())
    if not info.get('motion_safety'):
        raise ValueError('Unprotected historical trajectory: rerun the guarded simulation before replay')
    cfg = info["config"]
    if not np.isclose(cfg['cube_edge_m'], .054):
        raise ValueError('This workspace retains the 54 mm cube workflow only')
    scene = evaluator.build_reorient_scene(sim_dt=0.01, ctrl_dt=0.02,
                                          cube_edge_m=cfg["cube_edge_m"], hand="hand2")
    goal_geom = scene.model.body_geomadr[scene.model.body("goal").id]
    scene.model.geom_size[goal_geom] = cfg["cube_edge_m"] / 2
    data = np.load(path / "trajectory.npz")
    rows = np.flatnonzero(data["trial"] == 0)
    import mujoco.viewer
    print(f"Simulation replay only, {playback_speed:g}x visual speed, ONE pass; close window to exit.", flush=True)
    with mujoco.viewer.launch_passive(scene.model, scene.data) as viewer:
        print("MuJoCo replay window is open.", flush=True)
        cam = camera_for(scene)
        viewer.cam.lookat[:] = cam.lookat
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = cam.distance, cam.azimuth, cam.elevation
        viewer.opt.geomgroup[3:] = 0
        previous = float(data['time'][rows[0]])
        for i in rows:
            if not viewer.is_running():
                return
            stamp = float(data['time'][i])
            time.sleep(max(0, (stamp-previous)/playback_speed))
            previous = stamp
            scene.data.qpos[:] = data["qpos"][i]
            scene.data.time = stamp
            scene.data.mocap_pos[:] = data["mocap_pos"][i]
            scene.data.mocap_quat[:] = data["mocap_quat"][i]
            mujoco.mj_forward(scene.model, scene.data)
            viewer.sync()
        print('Replay ended. Holding final image; no automatic restart.', flush=True)
        while viewer.is_running():
            viewer.sync()
            time.sleep(.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge-mm", type=float, nargs="+", choices=[54.], default=[54.])
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--playback-speed", type=float, default=.25,
                        help="visual playback speed only; default 0.25, maximum 1")
    args = parser.parse_args()
    if args.trials < 1 or any(not np.isfinite(x) or x <= 0 for x in args.edge_mm):
        parser.error("Positive finite sizes and a positive trial count are required")
    if not np.isfinite(args.playback_speed) or not 0 < args.playback_speed <= 1:
        parser.error("Playback speed must be in (0, 1]")
    evaluator, helpers, object_cfg = load_runtime()
    if args.replay:
        try:
            replay(args.replay.resolve(), evaluator, args.playback_speed)
        except ValueError as error:
            parser.error(str(error))
        return 0
    ort = evaluator.ort
    original_session = ort.InferenceSession

    def single_thread_session(*a, **kw):
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        return original_session(*a, sess_options=options, **kw)

    ort.InferenceSession = single_thread_session
    from cube_sim_guarded import run_guarded
    return run_guarded(args, evaluator, ROOT, REPO, prepare_policy(), export_video)


if __name__ == "__main__":
    sys.exit(main())
