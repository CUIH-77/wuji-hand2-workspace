"""Read a complete, disabled-hand snapshot. No setters or motor commands."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time


def capture(sn):
    from wuji_sdk import ConnectOptions, SdkManager, WujiHand2

    manager = SdkManager.instance()
    states = diagnostics = None
    try:
        hand = manager.connect(sn=sn, device_name="air-replay-readonly",
                               options=ConnectOptions(timeout_ms=1000, retry_count=1))
        if not isinstance(hand, WujiHand2):
            raise RuntimeError("Expected Wuji Hand 2")
        states, diagnostics = hand.joint_states().subscribe(), hand.joint_diagnostics().subscribe()
        hw = hand.hw_version().get()
        identity = dict(sn=hand.serial_number, handedness=str(hand.handedness().get()),
                        hardware=[hw.major, hw.minor, hw.patch], firmware=str(hand.firmware_version().get()),
                        mode=str(hand.control_mode().get()))
        lower, upper, enabled = [], [], []
        for finger in ("thumb", "index", "middle", "ring", "pinky"):
            for j in range(1, 5):
                prefix = f"{finger}.S{j}"
                lower.append(hand.get(prefix + ".soft_pos_min"))
                upper.append(hand.get(prefix + ".soft_pos_max"))
                enabled.append(hand.get(prefix + ".soft_limit_enabled"))
        latest_state = latest_diag = None
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            # Drain accumulated frames without waiting for a queue to become empty forever.
            for _ in range(2048):
                frame = states.recv()
                if frame is None:
                    break
                if len(frame.joints) == 20:
                    latest_state = frame
            for _ in range(2048):
                frame = diagnostics.recv()
                if frame is None:
                    break
                if len(frame.joints) == 20:
                    latest_diag = frame
            if latest_state is not None and latest_diag is not None:
                break
            time.sleep(.005)
        if latest_state is None or latest_diag is None:
            raise RuntimeError("Incomplete feedback; hardware remains untouched")
        def order(frame):
            mapping = {WujiHand2.nid_to_joint_index(j.nid): j for j in frame.joints}
            if set(mapping) != set(range(20)):
                raise RuntimeError("Incomplete or duplicate joint mapping")
            return [mapping[i] for i in range(20)]
        state, diag = order(latest_state), order(latest_diag)
        result = dict(identity, captured_at=datetime.now(timezone.utc).isoformat(), read_only=True,
                      joint_order=[f"right_finger{f}_joint{j}" for f in range(1, 6) for j in range(1, 5)],
                      position=[j.position for j in state], velocity=[j.velocity for j in state],
                      effort=[j.effort for j in state],
                      temperature=[j.mcu_temp_c_fb for j in diag],
                      error_codes=[j.error_code_current for j in diag],
                      ext_state=[j.status_word.ext_state for j in diag],
                      soft_lower=lower, soft_upper=upper, soft_enabled=enabled)
        for name in ("position", "velocity", "effort", "temperature", "soft_lower", "soft_upper"):
            if not all(math.isfinite(float(v)) for v in result[name]):
                raise RuntimeError(f"Non-finite {name}")
        result["all_ready_disabled"] = all(v == 1 for v in result["ext_state"])
        result["all_codes_zero"] = not any(result["error_codes"])
        return result
    finally:
        for subscription in (states, diagnostics):
            if subscription is not None:
                subscription.close()
        manager.disconnect_all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sn", default="WH2KA01261031012")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    snapshot = capture(args.sn)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2, allow_nan=False))
    print(f"Read-only snapshot: {args.output}")
    if not snapshot["all_ready_disabled"] or not snapshot["all_codes_zero"]:
        raise SystemExit("Hand is not disabled and healthy; no commands were sent")


if __name__ == "__main__":
    main()
