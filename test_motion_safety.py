import unittest
import numpy as np

from motion_safety import BoundedTarget, MotionGuard, MotionLimits, SafetyStop


class TargetTests(unittest.TestCase):
    def test_steps_reversals_and_joint_boundaries(self):
        limiter = BoundedTarget(np.zeros(20), -np.ones(20), np.ones(20))
        rng = np.random.default_rng(5)
        prior, velocity = limiter.q.copy(), np.zeros(20)
        for i in range(6000):
            if i % 53 == 0:
                request = rng.uniform(-3, 3, 20)
            value = limiter.step(request, .02)
            next_velocity = (value-prior)/.02
            self.assertLessEqual(np.max(np.abs(next_velocity)), .2+1e-10)
            self.assertLessEqual(np.max(np.abs(next_velocity-velocity))/.02, .5+1e-8)
            self.assertTrue(np.all(value >= -1) and np.all(value <= 1))
            prior, velocity = value, next_velocity

    def test_small_steps_and_goal_settling(self):
        limiter = BoundedTarget(np.zeros(20), -np.ones(20), np.ones(20))
        for _ in range(2000):
            limiter.step(np.full(20, .001), .02)
        self.assertLess(np.max(np.abs(limiter.q-.001)), .001)

    def test_bad_input_and_timing_latch(self):
        for value, dt in [(np.full(20, np.nan), .02), (np.zeros(19), .02),
                          (np.zeros(20), .5), (np.zeros(20), 0), (np.zeros(20), None)]:
            limiter = BoundedTarget(np.zeros(20), -np.ones(20), np.ones(20))
            with self.assertRaises(SafetyStop):limiter.step(value, dt)
            with self.assertRaises(SafetyStop):limiter.step(np.zeros(20), .02)


class GuardTests(unittest.TestCase):
    def guard(self, **kwargs):
        return MotionGuard(-np.ones(20), np.ones(20), **kwargs)

    def sample(self, **kwargs):
        result = dict(now=1., feedback_time=1., observation_time=1.,
                      position=np.zeros(20), velocity=np.zeros(20), effort=np.zeros(20),
                      target=np.zeros(20), diagnostic_time=1., temperature=np.full(20, 25.),
                      error_codes=np.zeros(20), enabled=np.full(20, 2))
        result.update(kwargs)
        return result

    def test_diagnostics_required_and_missing_joint_rejected(self):
        for override in [dict(temperature=None), dict(velocity=np.zeros(19)),
                         dict(diagnostic_time=None), dict(error_codes=None),
                         dict(enabled=np.ones(20)), dict(effort=np.full(20, np.inf))]:
            with self.assertRaises(SafetyStop):self.guard().check(**self.sample(**override))

    def test_feedback_vision_temperature_and_codes(self):
        for override in [dict(feedback_time=.8), dict(observation_time=.8),
                         dict(feedback_time=1.1), dict(temperature=np.full(20, 80)),
                         dict(error_codes=np.full(20, 7)), dict(velocity=np.full(20, .51)),
                         dict(effort=np.full(20, .4)), dict(position=np.full(20, 1.1))]:
            g = self.guard()
            with self.assertRaises(SafetyStop):g.check(**self.sample(**override))
            with self.assertRaises(SafetyStop):g.check(**self.sample())

    def test_actual_speed_is_checked_even_when_command_is_zero(self):
        with self.assertRaises(SafetyStop):
            self.guard().check(**self.sample(velocity=np.full(20, 5), target=np.zeros(20)))

    def test_actual_acceleration_and_repeated_sample(self):
        g = self.guard();g.check(**self.sample())
        g.check(**self.sample())  # repeated frame is not a zero-dt derivative
        with self.assertRaises(SafetyStop):
            g.check(**self.sample(now=1.02, feedback_time=1.02, observation_time=1.02,
                                  diagnostic_time=1.02, velocity=np.full(20, .2)))
        g = self.guard();g.check(**self.sample())
        with self.assertRaises(SafetyStop):
            g.check(**self.sample(velocity=np.full(20, .01)))
        g = self.guard();g.check(**self.sample())
        with self.assertRaises(SafetyStop):
            g.check(**self.sample(now=1.02, feedback_time=.99))

    def test_obstruction_and_clock_stall(self):
        g = self.guard()
        for i in range(12):
            now=1+i*.02
            if i < 11:
                g.check(**self.sample(now=now, feedback_time=now, observation_time=now,
                                      diagnostic_time=now, target=np.full(20, .2)))
            else:
                with self.assertRaises(SafetyStop):
                    g.check(**self.sample(now=now, feedback_time=now, observation_time=now,
                                          diagnostic_time=now, target=np.full(20, .2)))
        g=self.guard();g.check(**self.sample())
        with self.assertRaises(SafetyStop):g.check(**self.sample(now=2.))

    def test_no_synthetic_diagnostics_needed_for_explicit_simulation(self):
        g = self.guard(require_diagnostics=False)
        g.check(**self.sample(temperature=None, enabled=None, error_codes=None, diagnostic_time=None))


if __name__ == '__main__':unittest.main()
