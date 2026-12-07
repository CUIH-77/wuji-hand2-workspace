"""Check recorder transparency and full-amplitude interpolation invariants."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from cube_sim import load_runtime, prepare_policy
from motion_safety import MotionLimits
from official_reorient import evaluate
from prepare_faithful_replay import JointPath


class InterpolationTests(unittest.TestCase):
    def test_preserves_all_knots_and_amplitude_at_any_time_scale(self):
        rng = np.random.default_rng(8)
        t = np.cumsum(rng.uniform(.008, .012, 40))
        q = rng.uniform(-.7, .9, (40, 20))
        path = JointPath(t, q)
        scale = path.scale_for(MotionLimits())
        np.testing.assert_allclose(path.evaluate(path.t*scale, scale)[0], q, atol=1e-12)
        np.testing.assert_allclose(path.evaluate(0., scale)[1], 0., atol=1e-12)
        np.testing.assert_allclose(path.evaluate(path.t[-1]*scale, scale)[1], 0., atol=1e-12)
        for i in range(len(t)-1):
            samples = np.linspace(path.t[i], path.t[i+1], 200)*scale
            values, v, a = path.evaluate(samples, scale)
            self.assertTrue(np.all(values >= np.minimum(q[i], q[i+1])-1e-12))
            self.assertTrue(np.all(values <= np.maximum(q[i], q[i+1])+1e-12))
            self.assertLessEqual(float(abs(v).max()), MotionLimits().target_speed)
            self.assertLessEqual(float(abs(a).max()), MotionLimits().target_acceleration)

    def test_bad_input_and_accelerated_playback_rejected(self):
        with self.assertRaises(ValueError):
            JointPath([0, 1, 1], np.zeros((3, 20)))
        path = JointPath([0, 1, 2], np.zeros((3, 20)))
        with self.assertRaises(ValueError):
            path.evaluate(0, .5)


class RecorderTests(unittest.TestCase):
    def test_recorded_run_matches_uninstrumented_official_physics(self):
        evaluator, _, _ = load_runtime()
        original_build = evaluator.build_reorient_scene
        built = []
        def capture(*args, **kwargs):
            scene = original_build(*args, **kwargs)
            built.append(scene)
            return scene
        # Single-thread inference makes the two runs deterministic.
        original_session = evaluator.ort.InferenceSession
        def session(*args, **kwargs):
            opts = evaluator.ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            return original_session(*args, sess_options=opts, **kwargs)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
             patch.object(evaluator.ort, 'InferenceSession', session):
            root = Path(tmp)
            np.random.seed(20261207)
            with patch.object(evaluator, 'build_reorient_scene', capture):
                bare = evaluator.run_eval(evaluator.EvalConfig(onnx_path=prepare_policy(),
                    num_trials=1, no_viewer=True, hand='hand2', cube_edge_m=.054,
                    json_output=root/'bare/result.json'))
            final_q = built[0].data.qpos.copy()
            final_v = built[0].data.qvel.copy()
            dest = root/'recorded'
            dest.mkdir()
            recorded = evaluate(evaluator, 54, 1, 20261207, dest, False)
            data = np.load(dest/'trajectory.npz')
            np.testing.assert_array_equal(data['qpos'][-1], final_q)
            np.testing.assert_array_equal(data['qvel'][-1], final_v)
            self.assertEqual(recorded['trials'], bare.to_json()['trials'])
            self.assertEqual(len(data['time']), 1+round(float(data['time'][-1])/.01))
            self.assertFalse(recorded['real_hardware_permitted'])


if __name__ == '__main__':
    unittest.main()
