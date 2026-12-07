"""Offline tests: no real SDK instance, connection, parameter write or motion."""
import unittest
from types import SimpleNamespace

import numpy as np

from .core import HEARTBEAT_TIMEOUT, JOINTS, MAX_SPEED, Motion, RealHand


class Resource:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class Subscription:
    def recv(self):
        return None

    def close(self):
        pass


class Publisher:
    def __init__(self):
        self.sent, self.closed = [], False

    def send(self, commands):
        self.sent.append([cmd.position for cmd in commands])

    def close(self):
        self.closed = True


class FakeHand:
    def __init__(self):
        self.mode = Resource("old-mode")
        self.effort = Resource([1.] * 20)
        self.cutoff = Resource(30.)
        self.parameters, self.writes = {}, []
        self.enabled = self.disabled = self.emergencies = 0
        self.fail_enable = self.fail_disable = self.fail_emergency = False
        self.pub = Publisher()
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            for joint in range(1, 5):
                prefix = f"{finger}.S{joint}"
                self.parameters.update({prefix + ".soft_pos_min": -2., prefix + ".soft_pos_max": 2.,
                                        prefix + ".soft_limit_enabled": 1})

    def get(self, key):
        return self.parameters[key]

    def set(self, key, value):
        self.writes.append((key, value))
        self.parameters[key] = value

    def control_mode(self):
        return self.mode

    def effort_limit(self):
        return self.effort

    def position_command_low_pass_cutoff_frequency(self):
        return self.cutoff

    def joint_command(self):
        return SimpleNamespace(publish=lambda: self.pub)

    def enable(self):
        self.enabled += 1
        if self.fail_enable:
            raise RuntimeError("enable failure")

    def disable(self):
        self.disabled += 1
        if self.fail_disable:
            raise RuntimeError("disable failure")

    def emergency_stop(self):
        self.emergencies += 1
        if self.fail_emergency:
            raise RuntimeError("emergency failure")


class Clock:
    def __init__(self):
        self.now = 10.

    def __call__(self):
        return self.now


class BridgeTests(unittest.TestCase):
    def session(self):
        clock, hand = Clock(), FakeHand()
        sdk = SimpleNamespace(ControlMode=SimpleNamespace(Position="position"),
                              JointCommand=lambda q, v, t: SimpleNamespace(position=q))
        real = RealHand("test-device", [-2.] * 20, [2.] * 20, sdk=sdk, clock=clock)
        real.hand, real.q = hand, np.full(20, .1)
        real.states, real.diagnostics = Subscription(), Subscription()
        real.state_time = real.diagnostic_time = clock.now
        real.joint_status = [(1, 0)] * 20
        return real, hand, clock

    def arm(self):
        real, hand, clock = self.session()
        real.arm()
        real.joint_status = [(2, 0)] * 20
        return real, hand, clock

    def test_constructor_does_not_connect(self):
        real = RealHand("test", [-2.] * 20, [2.] * 20)
        self.assertFalse(real.connected)
        self.assertIsNone(real.sdk)

    def test_readonly_session_close_never_enables_or_writes(self):
        real, hand, _ = self.session()
        real.close()
        self.assertEqual(hand.enabled, 0)
        self.assertEqual(hand.disabled, 0)
        self.assertEqual(hand.writes, [])
        self.assertEqual(hand.mode.get(), "old-mode")
        self.assertEqual(hand.pub.sent, [])

    def test_all_preset_paths_are_finite_and_rate_limited(self):
        motion = Motion([-2.] * 20, [2.1] * 20)
        for pose in ("fist", "pinch", "half_grip", "open"):
            motion.request(pose)
            np.testing.assert_array_equal(motion.queue[0], np.zeros(20))
            for _ in range(2500):
                previous = motion.q.copy()
                result = motion.tick(.01)
                self.assertLessEqual(np.max(np.abs(result - previous)), MAX_SPEED * .01 + 1e-12)
                if not motion.queue:
                    break
            self.assertFalse(motion.queue)

    def test_invalid_target_cannot_replace_existing_motion(self):
        motion = Motion([-2.] * 20, [2.] * 20)
        motion.request("open")
        with self.assertRaises(ValueError):
            motion.request("not-a-pose")
        with self.assertRaises(ValueError):
            motion.align([float("nan")] * 20)

    def test_limits_required_before_arm(self):
        real, hand, _ = self.session()
        hand.parameters["thumb.S1.soft_limit_enabled"] = 0
        with self.assertRaisesRegex(RuntimeError, "软限位"):
            real.arm()
        self.assertEqual(hand.enabled, 0)
        self.assertEqual(hand.writes, [])
        self.assertEqual(hand.pub.sent, [])

    def test_apply_limits_does_not_enable_or_broaden_existing_limits(self):
        real, hand, _ = self.session()
        hand.parameters["thumb.S1.soft_pos_max"] = .4
        hand.parameters["thumb.S2.soft_limit_enabled"] = 0
        real.prepare_limits()
        self.assertTrue(real.limit_ready)
        self.assertEqual(hand.enabled, 0)
        self.assertEqual(hand.pub.sent, [])
        self.assertEqual(hand.parameters["thumb.S1.soft_pos_max"], .4)
        self.assertFalse(any(key.startswith("thumb.S1.") for key, _ in hand.writes))

    def test_faulted_hand_cannot_apply_limits_or_enable(self):
        real, hand, _ = self.session()
        real.joint_status[0] = (1, 42)
        for action in (real.prepare_limits, real.arm):
            with self.assertRaises(RuntimeError):
                action()
        self.assertEqual(hand.enabled, 0)
        self.assertEqual(hand.writes, [])

    def test_arm_starts_at_measured_pose_and_caps_effort(self):
        real, hand, _ = self.session()
        initial = real.arm()
        np.testing.assert_array_equal(initial, np.full(20, .1))
        np.testing.assert_array_equal(hand.pub.sent[0], initial)
        self.assertEqual(hand.enabled, 1)
        self.assertLessEqual(max(hand.effort.get()), .25)
        self.assertFalse(real.active)

    def test_stop_restores_original_parameters(self):
        real, hand, _ = self.arm()
        self.assertEqual(real.stop(), "")
        self.assertEqual(hand.disabled, 1)
        self.assertEqual(hand.mode.get(), "old-mode")
        self.assertEqual(hand.effort.get(), [1.] * 20)
        self.assertEqual(hand.cutoff.get(), 30.)
        self.assertTrue(hand.pub.closed)

    def test_stale_heartbeat_disables_and_requires_rearm(self):
        real, hand, clock = self.arm()
        with self.assertRaisesRegex(RuntimeError, "心跳"):
            real.send(np.full(20, .1), clock.now - HEARTBEAT_TIMEOUT - .01, .01)
        self.assertFalse(real.enable_attempted)
        self.assertEqual(hand.disabled, 1)

    def test_stale_feedback_disables(self):
        real, hand, clock = self.arm()
        real.state_time = clock.now - 1
        with self.assertRaisesRegex(RuntimeError, "反馈超时"):
            real.send(np.full(20, .1), clock.now, .01)
        self.assertEqual(hand.disabled, 1)

    def test_control_loop_stall_disables(self):
        real, hand, clock = self.arm()
        with self.assertRaisesRegex(RuntimeError, "循环"):
            real.send(np.full(20, .1), clock.now, .3)
        self.assertEqual(hand.disabled, 1)

    def test_sustained_tracking_error_disables(self):
        real, hand, clock = self.arm()
        real.last_command = np.full(20, .6)
        real.send(np.full(20, .6), clock.now, .01)
        clock.now += .6
        real.state_time = real.diagnostic_time = clock.now
        with self.assertRaisesRegex(RuntimeError, "跟随偏差"):
            real.send(np.full(20, .6), clock.now, .01)
        self.assertEqual(hand.disabled, 1)

    def test_info_stall_identifies_joint_and_still_stops(self):
        real, hand, clock = self.arm()
        real.sdk.WujiHand2 = SimpleNamespace(describe_error=lambda code: {
            "name": "Stall", "severity": "Info", "clear_policy": "AutoClear",
            "desc_zh": "堵转检测", "cause_zh": "电机低速高电流持续", "resolution_zh": "检查负载",
        })
        real.joint_status[14] = (2, 7)
        with self.assertRaisesRegex(RuntimeError, "运行提示.*无名指 S3.*NID 18.*0x0007"):
            real.send(np.full(20, .1), clock.now, .01)
        self.assertEqual(hand.disabled, 1)
        event = real.last_fault
        self.assertEqual(event["faults"][0]["severity"], "Info")
        self.assertEqual(event["faults"][0]["code"], 7)
        real.joint_status = [(1, 0)] * 20
        real.healthy()
        self.assertEqual(real.last_fault, event)

    def test_unknown_fault_keeps_raw_code(self):
        real, _, _ = self.session()
        real.joint_status[0] = (1, 65535)
        with self.assertRaisesRegex(RuntimeError, "0xFFFF.*未知代码"):
            real.healthy()
        self.assertEqual(real.last_fault["faults"][0]["severity"], "Unknown")

    def test_sudden_target_jump_disables(self):
        real, hand, clock = self.arm()
        clock.now += .01
        with self.assertRaisesRegex(RuntimeError, "限速"):
            real.send(np.full(20, .5), clock.now, .01)
        self.assertEqual(hand.disabled, 1)

    def test_outside_limits_disables(self):
        real, hand, clock = self.arm()
        with self.assertRaisesRegex(ValueError, "限位"):
            real.send(np.full(20, 3.), clock.now, .01)
        self.assertEqual(hand.disabled, 1)

    def test_enable_failure_still_sends_disable(self):
        real, hand, _ = self.session()
        hand.fail_enable = True
        with self.assertRaises(RuntimeError):
            real.arm()
        self.assertEqual(hand.disabled, 1)

    def test_stop_during_arm_setup_prevents_enable(self):
        real, hand, _ = self.session()
        calls = []
        def cancelled():
            calls.append(1)
            return len(calls) > 1
        with self.assertRaisesRegex(RuntimeError, "取消"):
            real.arm(cancelled)
        self.assertEqual(hand.enabled, 0)
        self.assertEqual(hand.mode.get(), "old-mode")

    def test_disable_failure_falls_back_to_emergency_stop(self):
        real, hand, _ = self.arm()
        hand.fail_disable = True
        self.assertIn("失能失败", real.stop())
        self.assertEqual(hand.emergencies, 1)
        self.assertFalse(real.enable_attempted)
        with self.assertRaises(RuntimeError):
            real.arm()

    def test_both_stop_failures_preserve_obligation_and_block_rearm(self):
        real, hand, _ = self.arm()
        hand.fail_disable = hand.fail_emergency = True
        self.assertIn("急停发送失败", real.stop())
        self.assertTrue(real.enable_attempted)
        self.assertIsNotNone(real.original)
        with self.assertRaises(RuntimeError):
            real.arm()


if __name__ == "__main__":
    unittest.main()
