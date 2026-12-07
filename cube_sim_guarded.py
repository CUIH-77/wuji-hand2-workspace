"""Simulation-only cube evaluation with bounded references and latched stops."""
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import time
import subprocess

import mujoco
import numpy as np

from motion_safety import BoundedTarget, DOCUMENTS, EFFORT_CAPS_NM, MotionGuard, MotionLimits, SafetyStop


def apply_output_caps(scene):
    """Keep position actuators, using explicit physical PD/output limits."""
    ids = scene.ctrl_ids
    kp = np.minimum(-scene.model.actuator_biasprm[ids, 1], 1.0)
    kd = np.clip(-scene.model.actuator_biasprm[ids, 2], .02, .05)
    caps = np.minimum(EFFORT_CAPS_NM, scene.model.actuator_forcerange[ids, 1])
    scene.model.actuator_gainprm[ids, 0] = kp
    scene.model.actuator_biasprm[ids, 1] = -kp
    scene.model.actuator_biasprm[ids, 2] = -kd
    scene.model.actuator_forcerange[ids] = np.column_stack((-caps, caps))
    scene.model.actuator_forcelimited[ids] = 1
    for i, address in enumerate(scene.joint_qpos_adr):
        joint = int(np.flatnonzero(scene.model.jnt_qposadr == address)[0])
        scene.model.jnt_actfrcrange[joint] = [-caps[i], caps[i]]
        scene.model.jnt_actfrclimited[joint] = 1
    return kp, kd, caps


def sample(scene, trial, target, velocity):
    return dict(qpos=scene.data.qpos.copy(), qvel=scene.data.qvel.copy(),
                time=float(scene.data.time), trial=trial, target=target.copy(),
                target_velocity=velocity.copy(), effort=scene.data.actuator_force[scene.ctrl_ids].copy(),
                mocap_pos=scene.data.mocap_pos.copy(), mocap_quat=scene.data.mocap_quat.copy())


def run_guarded(args, evaluator, root_dir, repo, policy_path, export_video):
    from wuji_reorient_deploy.constants import load_constants
    from wuji_reorient_deploy.onnx_policy import ONNXPolicy

    limits = MotionLimits()
    policy = ONNXPolicy(str(policy_path), load_constants(2, 'right'))
    config = policy.config
    dt = float(config['ctrl_dt'])
    if not np.isclose(dt, .02):
        raise ValueError("Expected the matched Hand 2 50 Hz policy")
    root = root_dir / 'artifacts/cube-sim' / (datetime.now().strftime('%Y%m%d-%H%M%S') + '-guarded')
    root.mkdir(parents=True)
    summary = []
    any_stop = False
    for edge_mm in args.edge_mm:
        output = root / f'{edge_mm:g}mm'
        output.mkdir()
        scene = evaluator.build_reorient_scene(sim_dt=.01, ctrl_dt=dt,
                                               cube_edge_m=edge_mm / 1000, hand='hand2')
        expected = np.asarray(config['default_joint_pos'])
        if not np.allclose(scene.default_joint_pos, expected):
            raise ValueError('Scene initial pose and model metadata disagree')
        for name in ('object/cube', 'object/cube_visual'):
            if not np.allclose(scene.model.geom(name).size, edge_mm / 2000):
                raise ValueError('Object geometry does not match requested size')
        goal_geom = scene.model.body_geomadr[scene.model.body('goal').id]
        scene.model.geom_size[goal_geom] = edge_mm / 2000
        kp, kd, caps = apply_output_caps(scene)
        joint_dofs = np.array([int(scene.model.jnt_dofadr[np.flatnonzero(
            scene.model.jnt_qposadr == address)[0]]) for address in scene.joint_qpos_adr])
        rng = np.random.default_rng(args.seed)
        frames, outcomes, references = [], [], []
        peak_velocity = peak_effort = peak_acceleration = 0.
        limiter_speed = limiter_acceleration = limiter_step = 0.
        stop_reason = None
        for trial in range(args.trials):
            # Explicit offline trials start from the same known scene. A safety
            # stop NEVER gets reset/retried; it aborts the entire invocation.
            evaluator.reset_scene(scene)
            mujoco.mj_forward(scene.model, scene.data)
            limiter = BoundedTarget(scene.joint_pos, scene.soft_lower, scene.soft_upper, limits)
            guard = MotionGuard(scene.soft_lower, scene.soft_upper, caps, limits,
                                require_diagnostics=False)
            obs_builder = evaluator.ObsBuilder(history_length=int(config['history_len']))
            last_raw = np.zeros(20)
            target = scene.joint_pos.copy()
            goal = rng.normal(size=4)
            goal /= np.linalg.norm(goal)
            while evaluator.quat_error_magnitude(goal, scene.cube_quat) < np.pi / 2:
                goal = rng.normal(size=4); goal /= np.linalg.norm(goal)
            references.append(goal.tolist())
            evaluator.set_goal_mocap(scene, goal)
            hold = evaluator.HoldState()
            min_error = np.pi
            status = 'timeout'
            step = 0
            previous_v = scene.data.qvel[joint_dofs].copy()
            frames.append(sample(scene, trial, target, limiter.v))
            try:
                while scene.data.time < 14:
                    started = time.monotonic()
                    guard.check(now=scene.data.time, feedback_time=scene.data.time,
                                observation_time=scene.data.time, position=scene.joint_pos,
                                velocity=scene.data.qvel[joint_dofs],
                                effort=scene.data.actuator_force[scene.ctrl_ids], target=target)
                    obs = obs_builder.build(scene, target, goal, last_raw)
                    if not np.isfinite(obs).all():
                        guard.stop('Invalid policy observation')
                    raw = policy(obs)
                    if raw.shape != (20,) or not np.isfinite(raw).all():
                        guard.stop('Invalid policy output')
                    desired = evaluator.apply_action(scene, raw, target, step,
                        action_scale=float(config['action_scale']), ema_alpha=float(config['ema_alpha']),
                        warmup_time_s=float(config['warmup_time_s']))
                    target = limiter.step(desired, dt)
                    scene.data.ctrl[scene.ctrl_ids] = target
                    for _ in range(scene.n_substeps):
                        mujoco.mj_step(scene.model, scene.data)
                        frames.append(sample(scene, trial, target, limiter.v))
                        actual_v = scene.data.qvel[joint_dofs]
                        peak_acceleration = max(peak_acceleration, float(np.max(np.abs(
                            (actual_v-previous_v)/scene.sim_dt))))
                        previous_v = actual_v.copy()
                        guard.check(now=scene.data.time, feedback_time=scene.data.time,
                                    observation_time=scene.data.time, position=scene.joint_pos,
                                    velocity=actual_v, effort=scene.data.actuator_force[scene.ctrl_ids],
                                    target=target)
                    if time.monotonic()-started > limits.max_cycle:
                        guard.stop('Host computation exceeded the local control deadline')
                    evaluator.set_goal_mocap(scene, goal)
                    error = evaluator.quat_error_magnitude(scene.cube_quat, goal)
                    min_error = min(min_error, error)
                    hold, events = evaluator.check_hold(error, hold, threshold=.2,
                                                        success_hold_steps=5, goal_switch_delay=20)
                    if events.success_achieved:
                        status = 'success'; break
                    if scene.cube_pos[2] < scene.default_cube_pos[2]-.15:
                        guard.stop('Object crossed the simulated drop threshold')
                    last_raw = raw.copy(); step += 1
            except SafetyStop as error:
                status, stop_reason = 'safety_stop', str(error)
                # Freeze physics for inspection and remove modeled drive. This
                # is NOT a simulated stopping-distance proof or a real disable.
                scene.model.actuator_gainprm[scene.ctrl_ids] = 0
                scene.model.actuator_biasprm[scene.ctrl_ids] = 0
                any_stop = True
            peak_velocity = max(peak_velocity, guard.max_actual_speed)
            peak_effort = max(peak_effort, guard.max_effort)
            limiter_speed = max(limiter_speed, limiter.max_speed)
            limiter_acceleration = max(limiter_acceleration, limiter.max_acceleration)
            limiter_step = max(limiter_step, limiter.max_step)
            outcomes.append(dict(trial_idx=trial, status=status, duration_s=float(scene.data.time),
                                 min_ori_error_rad=float(min_error), stop_reason=stop_reason))
            print(f'{edge_mm:g}mm trial {trial+1}: {status}, t={scene.data.time:.3f}s'
                  + (f' — {stop_reason}' if stop_reason else ''), flush=True)
            if any_stop:
                break
        mass_g = float(scene.model.body_mass[scene.cube_body_id]*1000)
        payload = dict(config=dict(cube_edge_m=edge_mm/1000, ctrl_dt=dt, sim_dt=scene.sim_dt,
                                   num_trials=args.trials, hand='hand2'),
                       trials=outcomes, seed=args.seed, goals_world_wxyz=references,
                       assumed_mass_g=mass_g,
                       mass_assumption='Official fixed density; real mass unmeasured',
                       motion_safety=dict(status='stopped' if any_stop else 'completed',
                           stop_reason=stop_reason, limits=asdict(limits), documents=DOCUMENTS,
                           parameter_origin='Local commissioning choices, NOT certified WUJI safe limits',
                           kp_nm_per_rad=kp.tolist(), kd_nm_s_per_rad=kd.tolist(),
                           effort_caps_nm=caps.tolist(), max_actual_speed_rad_s=peak_velocity,
                           max_actual_acceleration_rad_s2=peak_acceleration,
                           max_effort_nm=peak_effort, max_target_speed_rad_s=limiter_speed,
                           max_target_acceleration_rad_s2=limiter_acceleration,
                           max_target_step_rad=limiter_step,
                           unmodelled=['temperature', 'network loss', 'host power loss', 'firmware behavior',
                                       'real collision/contact differences', 'vision latency/errors'],
                           real_hardware_permitted=False),
                       upstream_commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),
                       policy_sha256=hashlib.sha256(policy_path.read_bytes()).hexdigest(),
                       mujoco_version=mujoco.__version__,
                       evaluation_note='Physics executed at original dt, not slow motion. Monitors checked after each physics step; a violation can occur before detection. Stopped physics is frozen for inspection, not a braking proof.')
        (output/'result.json').write_text(json.dumps(payload, indent=2))
        if frames:
            np.savez_compressed(output/'trajectory.npz', **{
                key: np.array([row[key] for row in frames]) for key in frames[0]})
            # Restore configured gains for rendering only; no further physics.
            scene.model.actuator_gainprm[scene.ctrl_ids, 0] = kp
            scene.model.actuator_biasprm[scene.ctrl_ids, 1] = -kp
            scene.model.actuator_biasprm[scene.ctrl_ids, 2] = -kd
            export_video(scene, [f for f in frames if f['trial'] == 0], output, edge_mm, mass_g)
        summary.append(dict(edge_mm=edge_mm, status=payload['motion_safety']['status'],
                            stop_reason=stop_reason, result=str(output/'result.json')))
        if any_stop:
            break
    (root/'summary.json').write_text(json.dumps(summary, indent=2))
    print('RESULT_DIRECTORY='+str(root), flush=True)
    return 2 if any_stop else 0
