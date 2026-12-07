"""Read-only SDK snapshot contract; fake device has no motion API."""
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from hand_control.readiness import capture


class ReadOnlySnapshotTests(unittest.TestCase):
    def test_snapshot_uses_no_motor_or_configuration_api(self):
        class Stream:
            def __init__(self, frame):
                self.frames = [frame]
            def recv(self):
                return self.frames.pop() if self.frames else None
            def close(self):
                pass
        class FakeHand:
            serial_number = 'test'
            @staticmethod
            def nid_to_joint_index(nid):
                return nid // 5 * 4 + nid % 5 - 1
            def handedness(self):
                return SimpleNamespace(get=lambda: 'right')
            def hw_version(self):
                return SimpleNamespace(get=lambda: SimpleNamespace(major=0, minor=2, patch=0))
            def firmware_version(self):
                return SimpleNamespace(get=lambda: 'v3.2.0')
            def control_mode(self):
                return SimpleNamespace(get=lambda: 'mit')
            def get(self, path):
                return 0 if path.endswith('enabled') else (-1 if path.endswith('min') else 1)
            def joint_states(self):
                frame = SimpleNamespace(joints=[SimpleNamespace(nid=i//4*5+i%4+1, position=0., velocity=0., effort=0.) for i in range(20)])
                return SimpleNamespace(subscribe=lambda: Stream(frame))
            def joint_diagnostics(self):
                frame = SimpleNamespace(joints=[SimpleNamespace(nid=i//4*5+i%4+1, mcu_temp_c_fb=40., error_code_current=0, status_word=SimpleNamespace(ext_state=1)) for i in range(20)])
                return SimpleNamespace(subscribe=lambda: Stream(frame))
        manager = SimpleNamespace(connect=lambda **_: FakeHand(), disconnect_all=lambda: None)
        sdk = SimpleNamespace(SdkManager=SimpleNamespace(instance=lambda: manager),
                              ConnectOptions=lambda **_: None, WujiHand2=FakeHand)
        # FakeHand intentionally has NO set/enable/disable/publish methods.
        with patch.dict(sys.modules, {'wuji_sdk': sdk}):
            record = capture('test')
        self.assertTrue(record['read_only'])
        self.assertTrue(record['all_ready_disabled'])
        self.assertTrue(record['all_codes_zero'])
        self.assertEqual(len(record['position']), 20)

if __name__ == "__main__":
    unittest.main()
