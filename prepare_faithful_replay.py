"""Prepare full-amplitude, time-scaled joint paths; offline only, no hardware I/O.

Keeps every measured joint-position knot of one successful official trial.
Shape-preserving cubic interpolation (zero endpoint velocity) adds no angle
clipping, smoothing, amplitude scaling, or feedback subsampling. Physical
eligibility remains false: a bounded reference is not a bounded real response.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from cube_sim import ROOT, load_runtime
from cube_sim_guarded import apply_output_caps
from motion_safety import MotionGuard, MotionLimits, SafetyStop
import mujoco
import numpy as np


class JointPath:
    def __init__(self, t, q):
        self.t = np.asarray(t, dtype=float).copy()
        self.q = np.asarray(q, dtype=float).copy()
        if (self.t.ndim != 1 or len(self.t) < 3 or self.q.shape != (len(self.t), 20)
                or not np.isfinite(self.t).all() or not np.isfinite(self.q).all()
                or np.any(np.diff(self.t) <= 0)):
            raise ValueError('Expected increasing times and complete finite joint positions')
        self.t -= self.t[0]
        h = np.diff(self.t)[:, None]
        delta = np.diff(self.q, axis=0) / h
        m = np.zeros_like(self.q)
        left, right = delta[:-1], delta[1:]
        same = (left * right) > 0
        w1 = 2*h[1:] + h[:-1]
        w2 = h[1:] + 2*h[:-1]
        # Weighted harmonic slopes; zero at extrema and both endpoints.
        safe_left, safe_right = np.where(same, left, 1.), np.where(same, right, 1.)
        m[1:-1] = np.where(same, (w1+w2)/(w1/safe_left + w2/safe_right), 0.)
        self.a = (m[:-1]+m[1:]-2*delta) / h**2
        self.b = (3*delta-2*m[:-1]-m[1:]) / h
        self.c, self.d, self.h = m[:-1], self.q[:-1], h

    def evaluate(self, t, scale=1.):
        if not np.isfinite(scale) or scale < 1:
            raise ValueError('Only slowing time is supported')
        u = np.asarray(t, dtype=float)/scale
        if not np.isfinite(u).all() or np.any(u < 0) or np.any(u > self.t[-1]+1e-10):
            raise ValueError('Time outside path')
        i = np.clip(np.searchsorted(self.t, u, side='right')-1, 0, len(self.t)-2)
        s = np.clip(u-self.t[i], 0, self.h[i, 0])[..., None]
        q = ((self.a[i]*s+self.b[i])*s+self.c[i])*s+self.d[i]
        v = ((3*self.a[i]*s+2*self.b[i])*s+self.c[i])/scale
        acc = (6*self.a[i]*s+2*self.b[i])/scale**2
        return q, v, acc

    def peaks(self):
        h, a, b, c = self.h, self.a, self.b, self.c
        velocity = [abs(c), abs(3*a*h*h+2*b*h+c)]
        root = np.zeros_like(a)
        np.divide(-b, 3*a, out=root, where=a != 0)
        root = np.clip(root, 0, h)
        velocity.append(abs(3*a*root*root+2*b*root+c))
        return (float(np.max(velocity)), float(np.max([abs(2*b), abs(6*a*h+2*b)])))

    def scale_for(self, limits):
        speed, accel = self.peaks()
        return max(1., speed/limits.target_speed,
                   np.sqrt(accel/limits.target_acceleration)) * 1.001


def quintic_approach(initial, final, t, duration):
    u = np.clip(t / duration, 0, 1)
    return initial + (final-initial)*(10*u**3-15*u**4+6*u**5)


def source_self_contacts(evaluator, edge, path):
    """Check original recorded poses without cube contact or physics stepping."""
    scene = evaluator.build_reorient_scene(sim_dt=.01, ctrl_dt=.02,
        cube_edge_m=edge, hand='hand2')
    for name in ('object/cube', 'object/cube_visual'):
        g = scene.model.geom(name).id
        scene.model.geom_contype[g] = scene.model.geom_conaffinity[g] = 0
    contacts = []
    for stamp, pose in zip(path.t, path.q):
        scene.data.qpos[scene.joint_qpos_adr] = pose
        mujoco.mj_forward(scene.model, scene.data)
        # Multiple manifold points for one pair are represented once per pose.
        seen = set()
        for c in scene.data.contact:
            pair = (int(c.geom1), int(c.geom2))
            if c.dist <= 0 and pair not in seen:
                seen.add(pair)
                contacts.append(dict(source_time_s=float(stamp),
                    geom1=scene.model.geom(c.geom1).name,
                    geom2=scene.model.geom(c.geom2).name, distance_m=float(c.dist)))
    return contacts


def validate_free_air(evaluator, edge, path, scale, snapshot, limits, *, gravity_compensation=False,
                      approach_stretch=1.):
    """Dynamic test under unchanged local drive caps/response-stop thresholds."""
    scene = evaluator.build_reorient_scene(sim_dt=.01, ctrl_dt=.02,
        cube_edge_m=edge, hand='hand2')
    _, _, caps = apply_output_caps(scene)
    # Remove the cube's contacts; retain the hand's self contacts and gravity.
    for name in ('object/cube', 'object/cube_visual'):
        g = scene.model.geom(name).id
        scene.model.geom_contype[g] = scene.model.geom_conaffinity[g] = 0
    initial = np.array(snapshot['position'], dtype=float)
    scene.data.qpos[scene.joint_qpos_adr] = initial
    scene.data.qvel[:] = 0
    scene.data.ctrl[scene.ctrl_ids] = initial
    mujoco.mj_forward(scene.model, scene.data)
    distance = float(np.max(abs(path.q[0]-initial)))
    duration = max(1., 1.875*distance/limits.target_speed,
                   np.sqrt(5.773503*distance/limits.target_acceleration))*1.001*approach_stretch
    guard = MotionGuard(scene.soft_lower, scene.soft_upper, caps, limits,
                        require_diagnostics=False)
    target = initial.copy()
    status, reason = 'completed', None
    rows = []
    gravity_data = mujoco.MjData(scene.model)
    gravity_effort = np.zeros(20)
    try:
        while scene.data.time <= duration + path.t[-1]*scale:
            now = float(scene.data.time)
            guard.check(now=now, feedback_time=now, observation_time=now,
                position=scene.joint_pos, velocity=scene.data.qvel[:20],
                effort=scene.data.actuator_force[scene.ctrl_ids], target=target)
            # Commands and gravity compensation update at the official 50 Hz;
            # response monitoring still observes EVERY 100 Hz physics step.
            if len(rows) % 2 == 0:
                if now <= duration:
                    target = quintic_approach(initial, path.q[0], now, duration)
                else:
                    target = path.evaluate(min(now-duration, path.t[-1]*scale), scale)[0]
                if gravity_compensation:
                    gravity_data.qpos[:] = scene.data.qpos
                    gravity_data.qvel[:] = 0
                    mujoco.mj_fwdPosition(scene.model, gravity_data)
                    mujoco.mj_fwdVelocity(scene.model, gravity_data)
                    gravity_effort = gravity_data.qfrc_bias[:20].copy()
                    # All official joint actuators have unit gear, verified
                    # below. Put feedforward INSIDE existing force saturation.
                    if not np.allclose(scene.model.actuator_gear[scene.ctrl_ids, 0], 1):
                        raise ValueError('Gravity-to-actuator mapping requires unit gear')
                    scene.model.actuator_biasprm[scene.ctrl_ids, 0] = gravity_effort
                scene.data.ctrl[scene.ctrl_ids] = target
            mujoco.mj_step(scene.model, scene.data)
            rows.append(dict(time=float(scene.data.time), position=scene.joint_pos.tolist(),
                velocity=scene.data.qvel[:20].tolist(), target=target.tolist(),
                gravity_feedforward_nm=gravity_effort.tolist()))
    except SafetyStop as error:
        status, reason = 'stopped', str(error)
    return dict(status=status, stop_reason=reason, time_s=float(scene.data.time),
        approach_duration_s=duration, max_actual_speed=guard.max_actual_speed,
        max_actual_acceleration=guard.max_actual_acceleration,
        max_effort_nm=guard.max_effort, gravity_compensation=gravity_compensation,
        assumptions='Palm-up official hand model; cube contact removed; same local output caps and MotionLimits; real mounting, friction and temperature not verified',
        trace=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--snapshot', type=Path, required=True)
    p.add_argument('--gravity-compensation', action='store_true',
        help='OFFLINE controller experiment; keep original gravity and force caps')
    p.add_argument('--time-stretch', type=float, default=1.,
        help='Extra slowing of BOTH approach and trajectory; must be >= 1')
    args = p.parse_args()
    if not np.isfinite(args.time_stretch) or args.time_stretch < 1:
        p.error('Extra time stretch must be finite and >= 1')
    source = args.source.resolve()
    info = json.loads((source/'result.json').read_text())
    if info.get('mode') != 'official_simulation_only':
        p.error('Expected official simulation recording')
    if not np.isclose(info['config']['cube_edge_m'], .054):
        p.error('This workspace retains the 54 mm cube workflow only')
    snapshot = json.loads(args.snapshot.read_text())
    if not snapshot.get('read_only') or not snapshot.get('all_ready_disabled') or not snapshot.get('all_codes_zero'):
        p.error('Expected a read-only snapshot of a disabled hand without active faults')
    if info['joint_order'] != ['robot/'+n for n in snapshot['joint_order']]:
        p.error('Joint mapping differs')
    evaluator, _, _ = load_runtime()
    scene = evaluator.build_reorient_scene(sim_dt=.01, ctrl_dt=.02,
        cube_edge_m=info['config']['cube_edge_m'], hand='hand2')
    limits = MotionLimits()
    rejected = []
    with np.load(source/'trajectory.npz') as trace:
        path = None
        for result in info['trials']:
            trial = result['trial_idx']
            if result['status'] != 'success':
                continue
            sel = trace['trial'] == trial
            q, t = trace['qpos'][sel, :20], trace['time'][sel]
            bad = np.argwhere((q < scene.soft_lower) | (q > scene.soft_upper))
            if len(bad):
                i,j = bad[0]
                rejected.append(dict(trial=trial, reason='Recorded joint outside existing soft bound',
                    joint=info['joint_order'][j], time_s=float(t[i]), value=float(q[i,j]),
                    lower=float(scene.soft_lower[j]), upper=float(scene.soft_upper[j])))
                continue
            path = JointPath(t, q)
            break
    if path is None:
        p.error('No successful trajectory remains inside existing limits; no clipping is performed')
    scale = path.scale_for(limits)*args.time_stretch
    duration = float(path.t[-1]*scale)
    t = np.linspace(0, duration, int(np.ceil(duration/.02))+1)
    q, v, a = path.evaluate(t, scale)
    suffix = '-gravity-comp' if args.gravity_compensation else ''
    if args.time_stretch != 1:
        suffix += f'-stretch-{args.time_stretch:g}'
    output = source/('faithful-replay'+suffix)
    output.mkdir(exist_ok=True)
    np.savez_compressed(output/'reference.npz', time=t, position=q, velocity=v, acceleration=a,
        original_time=path.t, original_position=path.q, time_scale=scale)
    dynamic = validate_free_air(evaluator, info['config']['cube_edge_m'], path, scale, snapshot, limits,
                               gravity_compensation=args.gravity_compensation,
                               approach_stretch=args.time_stretch)
    (output/'free-air-trace.json').write_text(json.dumps(dynamic.pop('trace'), indent=2))
    speed, accel = path.peaks()
    contacts = source_self_contacts(evaluator, info['config']['cube_edge_m'], path)
    report = dict(source=str(source), source_sha256=hashlib.sha256((source/'trajectory.npz').read_bytes()).hexdigest(),
        trial_index=trial, rejected_trials=rejected,
        full_amplitude_preserved=True, every_source_position_preserved=True,
        interpolation='Monotone piecewise cubic, zero velocity at both endpoints',
        time_scale=scale, original_duration_s=float(path.t[-1]), duration_s=duration,
        max_joint_excursion_rad=float(np.ptp(path.q,axis=0).max()),
        max_reference_speed_rad_s=speed/scale,
        max_reference_acceleration_rad_s2=accel/scale**2,
        limits=asdict(limits), reference_limits_passed=True,
        recorded_pose_clearance_passed=not contacts, source_self_contacts=contacts,
        free_air_dynamic_test=dynamic,
        real_hardware_permitted=False,
        remaining_requirements=['Dynamic response within unchanged guards',
            'Verify real mounting and hand self-contact clearance',
            'Resolve historical empty-load NID18 Stall before full trajectory',
            'Verify hardware soft limits and safe enable/disable/stop handling'])
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
