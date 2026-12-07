"""Bounded joint targets and latched monitoring; no hardware I/O.

Numeric thresholds are conservative local commissioning settings, not WUJI
certified safe limits. A bounded target does NOT bound actual joint velocity.
"""
from dataclasses import asdict, dataclass
import math

import numpy as np

# Same low-output starting caps as the matching SDK's MIT_V2 sweep example.
EFFORT_CAPS_NM = np.array([.25, .15, .12, .08] + [.25, .08, .08, .08] * 4)
DOCUMENTS = (
    "https://docs.wuji.tech/docs/zh/wuji-hand2/v2.2/mit-control",
    "https://docs.wuji.tech/docs/zh/wuji-hand2/v2.2/best-practices",
    "https://docs.wuji.tech/docs/zh/wuji-hand2/v2.2/recover",
)


class SafetyStop(RuntimeError):
    pass


def joint_vector(value):
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise SafetyStop("Invalid joint vector") from error
    if result.shape != (20,) or not np.isfinite(result).all():
        raise SafetyStop("Expected exactly 20 finite joint values")
    return result.copy()


@dataclass(frozen=True)
class MotionLimits:
    target_speed: float = .20       # rad/s, chosen locally
    target_acceleration: float = .50  # rad/s^2, chosen locally
    actual_speed_stop: float = .50  # rad/s, monitor threshold, not a physical cap
    actual_acceleration_stop: float = 5.0  # rad/s^2, finite-difference stop threshold
    max_tracking_error: float = .15  # rad
    tracking_error_duration: float = .20  # s
    feedback_timeout: float = .10   # s
    observation_timeout: float = .10  # s
    max_cycle: float = .04          # s; do not turn a delay into a larger step
    temperature_stop: float = 80.0  # MCU deg C; below WUJI's >85 C warning

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")


class BoundedTarget:
    """Acceleration- and velocity-bounded discrete position reference.

The reference may overshoot a requested intermediate goal while braking, but
must remain inside the joint interval. Infeasible braking latches a stop;
positions/velocities are never snapped to a goal to hide a bound violation.
"""
    def __init__(self, initial, lower, upper, limits=None):
        self.limits = limits or MotionLimits()
        self.lower, self.upper = joint_vector(lower), joint_vector(upper)
        self.q, self.v = joint_vector(initial), np.zeros(20)
        if np.any(self.lower >= self.upper) or np.any(self.q < self.lower) or np.any(self.q > self.upper):
            raise SafetyStop("Invalid bounds or initial position outside bounds")
        self.fault = None
        self.max_speed = self.max_acceleration = self.max_step = 0.0

    def _stop(self, message):
        self.fault = message
        raise SafetyStop(message)

    def step(self, requested, dt):
        if self.fault:
            raise SafetyStop(self.fault)
        try:
            goal = joint_vector(requested)
        except SafetyStop as error:
            self._stop(str(error))
        if not isinstance(dt, (int, float, np.integer, np.floating)) or not math.isfinite(dt) or not 0 < dt <= self.limits.max_cycle:
            self._stop("Command cycle invalid/late; refusing a catch-up jump")
        goal = np.clip(goal, self.lower, self.upper)
        a, vmax = self.limits.target_acceleration, self.limits.target_speed
        delta = goal - self.q
        desired = np.sign(delta) * np.minimum(vmax, np.sqrt(2 * a * np.abs(delta)))

        def braking_velocity(distance):
            return -a * dt + np.sqrt((a * dt) ** 2 + 2 * a * np.maximum(distance, 0))

        low = np.maximum.reduce([np.full(20, -vmax), self.v - a * dt,
                                 -braking_velocity(self.q - self.lower)])
        high = np.minimum.reduce([np.full(20, vmax), self.v + a * dt,
                                  braking_velocity(self.upper - self.q)])
        if np.any(low > high + 1e-12):
            self._stop("Insufficient braking distance at joint limit")
        velocity = np.minimum(np.maximum(desired, low), high)
        position = self.q + velocity * dt
        if np.any(position < self.lower - 1e-10) or np.any(position > self.upper + 1e-10):
            self._stop("Bounded reference reached a joint limit")
        acceleration = (velocity - self.v) / dt
        self.max_speed = max(self.max_speed, float(np.max(np.abs(velocity))))
        self.max_acceleration = max(self.max_acceleration, float(np.max(np.abs(acceleration))))
        self.max_step = max(self.max_step, float(np.max(np.abs(position - self.q))))
        self.q, self.v = position, velocity
        return position.copy()


class MotionGuard:
    """Stops latch until a NEW session is constructed deliberately.

    Real integration must provide diagnostics and an independently reachable stop
    path. This class cannot disable motors or protect against loss of host power.
    Simulation opts out of unmodelled diagnostics explicitly, rather than
    inventing temperature/fault readings.
    """
    def __init__(self, lower, upper, effort_caps=EFFORT_CAPS_NM, limits=None,
                 *, require_diagnostics=True):
        self.lower, self.upper, self.effort_caps = map(joint_vector, (lower, upper, effort_caps))
        if np.any(self.lower >= self.upper) or np.any(self.effort_caps <= 0):
            raise ValueError("Invalid monitoring bounds")
        self.limits = limits or MotionLimits()
        self.require_diagnostics = require_diagnostics
        self.fault = None
        self.bad_tracking_since = None
        self.last_time = None
        self.last_feedback_time = None
        self.last_velocity = None
        self.max_actual_speed = self.max_actual_acceleration = self.max_effort = 0.0

    def stop(self, reason):
        self.fault = self.fault or str(reason)
        raise SafetyStop(self.fault)

    def check(self, *, now, feedback_time, observation_time, position, velocity,
              effort, target, diagnostic_time=None, temperature=None,
              error_codes=None, enabled=None):
        if self.fault:
            raise SafetyStop(self.fault)
        try:
            q, v, tau, target = map(joint_vector, (position, velocity, effort, target))
            timestamps = [now, feedback_time, observation_time]
            if not all(math.isfinite(t) for t in timestamps):
                self.stop("Non-finite timestamp")
            if self.last_time is not None:
                if now < self.last_time or now - self.last_time > self.limits.max_cycle:
                    self.stop("Control clock reversed or control loop stalled")
            for stamp, timeout, label in ((feedback_time, self.limits.feedback_timeout, "joint feedback"),
                                           (observation_time, self.limits.observation_timeout, "object observation")):
                if not 0 <= now - stamp <= timeout:
                    self.stop(f"Missing, future or stale {label}")
            self.max_actual_speed = max(self.max_actual_speed, float(np.max(np.abs(v))))
            self.max_effort = max(self.max_effort, float(np.max(np.abs(tau))))
            if self.last_feedback_time is not None and feedback_time < self.last_feedback_time:
                self.stop("Joint feedback timestamp went backwards")
            if self.last_feedback_time is not None and feedback_time > self.last_feedback_time:
                acceleration = (v-self.last_velocity)/(feedback_time-self.last_feedback_time)
                self.max_actual_acceleration = max(self.max_actual_acceleration,
                                                    float(np.max(np.abs(acceleration))))
                if np.any(np.abs(acceleration) > self.limits.actual_acceleration_stop):
                    i = int(np.argmax(np.abs(acceleration)))
                    self.stop(f"Measured joint {i} acceleration: {acceleration[i]:.6f} rad/s^2")
            elif self.last_velocity is not None and not np.allclose(v, self.last_velocity, atol=1e-10, rtol=0):
                self.stop("Velocity changed without a newer feedback timestamp")
            self.last_time, self.last_feedback_time, self.last_velocity = now, feedback_time, v.copy()
            if np.any(target < self.lower) or np.any(target > self.upper):
                self.stop("Commanded joint position outside monitoring limits")
            if np.any(q < self.lower) or np.any(q > self.upper):
                i = int(np.flatnonzero((q < self.lower) | (q > self.upper))[0])
                self.stop(f"Measured joint {i} position {q[i]:.6f} outside [{self.lower[i]:.6f}, {self.upper[i]:.6f}]")
            if np.any(np.abs(v) > self.limits.actual_speed_stop):
                i = int(np.argmax(np.abs(v)))
                self.stop(f"Measured joint {i} overspeed: {v[i]:.6f} rad/s")
            if np.any(np.abs(tau) > self.effort_caps + 1e-6):
                self.stop("Measured actuator effort exceeds output cap")
            if self.require_diagnostics:
                if diagnostic_time is None or not math.isfinite(diagnostic_time) or not 0 <= now-diagnostic_time <= self.limits.feedback_timeout:
                    self.stop("Missing or stale diagnostics")
                temp, codes, states = map(joint_vector, (temperature, error_codes, enabled))
                if np.any(temp >= self.limits.temperature_stop):
                    self.stop("MCU temperature reached local stop threshold")
                if np.any(codes != 0):
                    self.stop("Active joint diagnostic code; no automatic clearing/re-enable")
                if np.any(states != 2):
                    self.stop("Not all 20 joints are Enabled")
            if np.max(np.abs(q-target)) > self.limits.max_tracking_error:
                if self.bad_tracking_since is None:
                    self.bad_tracking_since = now
                elif now-self.bad_tracking_since >= self.limits.tracking_error_duration:
                    self.stop("Persistent tracking error/possible obstruction")
            else:
                self.bad_tracking_since = None
        except SafetyStop as error:
            self.stop(error)
        except (TypeError, ValueError) as error:
            self.stop(f"Invalid safety feedback: {error}")
