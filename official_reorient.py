#!/usr/bin/env python3
"""Official reorient evaluation plus observation-only recording. SIMULATION ONLY.

Uses the upstream run_eval, scene, gains, observations and action processing.
The recorder never changes controls or model parameters. No SDK is imported.
Saved trajectories are NOT hardware authorization or hardware-ready commands.
"""
import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import time

from cube_sim import ROOT, REPO, camera_for, export_video, load_runtime, prepare_policy
import mujoco
import numpy as np
from motion_safety import MotionLimits


def extrema(values, stamps, names):
    i, j = np.unravel_index(np.abs(values).argmax(), values.shape)
    return dict(value=float(values[i, j]), time_s=float(stamps[i]), joint=names[j])


class Recorder:
    def __init__(self):
        self.scene = None
        self.frames, self.controls = [], []
        self.trial = -1
        self.goal = None
        self.raw = np.zeros(20)

    def sample(self):
        s = self.scene
        d = s.data
        self.frames.append(dict(time=float(d.time), trial=self.trial,
            qpos=d.qpos.copy(), qvel=d.qvel.copy(), qacc=d.qacc.copy(),
            target=d.ctrl[s.ctrl_ids].copy(), raw_action=self.raw.copy(),
            effort=d.actuator_force[s.ctrl_ids].copy(),
            mocap_pos=d.mocap_pos.copy(), mocap_quat=d.mocap_quat.copy()))

    def save(self, output):
        np.savez_compressed(output / 'trajectory.npz', **{
            k: np.array([row[k] for row in self.frames]) for k in self.frames[0]})
        np.savez_compressed(output / 'control.npz', **{
            k: np.array([row[k] for row in self.controls]) for k in self.controls[0]})


def evaluate(evaluator, edge, trials, seed, output, viewer):
    recorder = Recorder()
    original_build = evaluator.build_reorient_scene
    original_obs = evaluator.ObsBuilder
    original_action = evaluator.apply_action
    original_step = mujoco.mj_step

    def build(*a, **kw):
        recorder.scene = original_build(*a, **kw)
        return recorder.scene

    class Observations(original_obs):
        def build(self, scene, prev_target, goal_quat, last_action):
            if recorder.goal is None or not np.array_equal(goal_quat, recorder.goal):
                recorder.goal = goal_quat.copy()
                recorder.trial += 1
                recorder.sample()
            obs = super().build(scene, prev_target, goal_quat, last_action)
            recorder.obs = obs.copy()
            return obs

    def action(scene, raw, previous, step, **kw):
        target = original_action(scene, raw, previous, step, **kw)
        recorder.raw = raw.copy()
        recorder.controls.append(dict(time=float(scene.data.time), trial=recorder.trial,
            observation=recorder.obs.copy(), raw_action=raw.copy(), target=target.copy(),
            goal_quat=recorder.goal.copy()))
        return target

    def step(model, data, *a, **kw):
        result = original_step(model, data, *a, **kw)
        if recorder.scene is not None and data is recorder.scene.data:
            recorder.sample()
        return result

    np.random.seed(seed)
    evaluator.build_reorient_scene = build
    evaluator.ObsBuilder = Observations
    evaluator.apply_action = action
    mujoco.mj_step = step
    policy = prepare_policy()
    try:
        result = evaluator.run_eval(evaluator.EvalConfig(
            onnx_path=policy, hand='hand2', hand_side='right',
            cube_edge_m=edge / 1000, num_trials=trials, no_viewer=not viewer,
            json_output=output / 'official-eval.json'))
    finally:
        evaluator.build_reorient_scene = original_build
        evaluator.ObsBuilder = original_obs
        evaluator.apply_action = original_action
        mujoco.mj_step = original_step
    recorder.save(output)
    scene = recorder.scene
    names = [scene.model.joint(int(np.flatnonzero(scene.model.jnt_qposadr == a)[0])).name
             for a in scene.joint_qpos_adr]
    q = np.array([r['qpos'][scene.joint_qpos_adr] for r in recorder.frames])
    v = np.array([r['qvel'][:20] for r in recorder.frames])
    t = np.array([r['time'] for r in recorder.frames])
    trial = np.array([r['trial'] for r in recorder.frames])
    pairs = (np.diff(t) > 0) & (np.diff(trial) == 0)
    accel = np.diff(v, axis=0)[pairs] / np.diff(t)[pairs, None]
    target = np.array([r['target'] for r in recorder.controls])
    ct = np.array([r['time'] for r in recorder.controls])
    ctr = np.array([r['trial'] for r in recorder.controls])
    cpairs = (np.diff(ct) > 0) & (np.diff(ctr) == 0)
    target_speed = np.diff(target, axis=0)[cpairs] / np.diff(ct)[cpairs, None]
    payload = result.to_json()
    payload.update(dict(mode='official_simulation_only', seed=seed,
        upstream_commit=subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
        policy_sha256=hashlib.sha256(policy.read_bytes()).hexdigest(),
        joint_order=names, recorder_physics_dt_s=float(scene.sim_dt),
        plant_parameters='Unchanged official scene and actuator gains; no local limiter',
        real_hardware_permitted=False,
        physical_limits=asdict(MotionLimits()),
        measurements=dict(
            peak_actual_speed=extrema(v, t, names),
            peak_actual_acceleration=extrema(accel, t[1:][pairs], names),
            peak_policy_target_speed=extrema(target_speed, ct[1:][cpairs], names),
            joint_range_rad=np.ptp(q, axis=0).tolist(),
            soft_bound_violation_samples=int(np.any((q < scene.soft_lower) | (q > scene.soft_upper), axis=1).sum())),
        recording_note='qpos/qvel are post-integration at time; qacc/effort belong to preceding dynamics evaluation. Every physics step retained. Trial resets are not physical transitions.'))
    (output / 'result.json').write_text(json.dumps(payload, indent=2, allow_nan=False))
    first = [r for r in recorder.frames if r['trial'] == 0]
    export_video(scene, first, output, edge, float(scene.model.body_mass[scene.cube_body_id] * 1000))
    print('RESULT_DIRECTORY=' + str(output), flush=True)
    print(json.dumps(dict(success_rate=result.success_rate, measurements=payload['measurements']), indent=2), flush=True)
    return payload


def replay(evaluator, path, speed, loop=False):
    meta = json.loads((path / 'result.json').read_text())
    if meta.get('mode') != 'official_simulation_only':
        raise ValueError('Expected a recorded official simulation')
    if not np.isclose(meta['config']['cube_edge_m'], .054):
        raise ValueError('This workspace retains the 54 mm cube workflow only')
    scene = evaluator.build_reorient_scene(sim_dt=.01, ctrl_dt=.02,
        cube_edge_m=meta['config']['cube_edge_m'], hand='hand2')
    with np.load(path / 'trajectory.npz') as trace:
        rows = np.flatnonzero(trace['trial'] == 0)
        controls = dict(paused=False, restart=False)
        def key(keycode):
            if keycode == 32:
                controls['paused'] = not controls['paused']
            elif keycode == 82:
                controls['restart'] = True
        with mujoco.viewer.launch_passive(scene.model, scene.data, key_callback=key) as view:
            cam = camera_for(scene)
            view.cam.lookat[:] = cam.lookat
            view.cam.distance, view.cam.azimuth, view.cam.elevation = cam.distance, cam.azimuth, cam.elevation
            view.opt.geomgroup[3:] = 0
            print('SIMULATION ONLY: complete original motion. Space: pause/resume; R: replay. No hardware connection.', flush=True)
            while view.is_running():
                controls['restart'] = False
                clock = time.monotonic()
                elapsed = 0.
                for i in rows:
                    due = (trace['time'][i] - trace['time'][rows[0]]) / speed
                    while view.is_running() and not controls['restart']:
                        now = time.monotonic()
                        if not controls['paused']:
                            elapsed += now - clock
                        clock = now
                        if elapsed >= due:
                            break
                        view.sync()
                        time.sleep(.005)
                    if not view.is_running():
                        return
                    if controls['restart']:
                        break
                    scene.data.qpos[:] = trace['qpos'][i]
                    scene.data.time = float(trace['time'][i])
                    scene.data.mocap_pos[:] = trace['mocap_pos'][i]
                    scene.data.mocap_quat[:] = trace['mocap_quat'][i]
                    mujoco.mj_forward(scene.model, scene.data)
                    view.sync()
                if not loop and not controls['restart']:
                    print('Replay finished; R to replay, or close window.', flush=True)
                    while view.is_running() and not controls['restart']:
                        view.sync()
                        time.sleep(.05)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edge-mm', type=float, nargs='+', choices=[54.], default=[54.])
    parser.add_argument('--trials', type=int, default=3)
    parser.add_argument('--seed', type=int, default=20261207)
    parser.add_argument('--viewer', action='store_true')
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--speed', type=float, default=1.)
    parser.add_argument('--loop', action='store_true', help='Repeat SIMULATION playback only')
    args = parser.parse_args()
    if args.trials < 1 or any(not np.isfinite(e) or e <= 0 for e in args.edge_mm):
        parser.error('Expected positive cube sizes and trial count')
    if not np.isfinite(args.speed) or not 0 < args.speed <= 1:
        parser.error('Speed must be in (0, 1]')
    evaluator, _, _ = load_runtime()
    if args.replay:
        replay(evaluator, args.replay.resolve(), args.speed, args.loop)
        return
    original_session = evaluator.ort.InferenceSession
    def session(*a, **kw):
        opt = evaluator.ort.SessionOptions()
        opt.intra_op_num_threads = opt.inter_op_num_threads = 1
        return original_session(*a, sess_options=opt, **kw)
    evaluator.ort.InferenceSession = session
    output = ROOT / 'artifacts/cube-sim' / (datetime.now().strftime('%Y%m%d-%H%M%S') + '-official')
    for edge in args.edge_mm:
        dest = output / f'{edge:g}mm'
        dest.mkdir(parents=True)
        evaluate(evaluator, edge, args.trials, args.seed, dest, args.viewer)


if __name__ == '__main__':
    main()
