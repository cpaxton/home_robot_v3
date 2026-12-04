# Copyright (c) Chris Paxton 2026
# Licensed under the Apache License, Version 2.0.

"""Feedback-only retention monitoring for a confirmed grasp."""

import numpy as np
from scipy.spatial.transform import Rotation


class CarryGuard:
    """Monitor a previously confirmed grasp with robot feedback."""

    def __init__(self, observation, *, force_n: float, control_dt: float) -> None:
        gripper = observation.arms[0].gripper
        assert gripper is not None
        self.initial_gap = abs(gripper.position[0] - gripper.position[1])
        self.force_n = force_n
        self.control_dt = control_dt
        self.bad_steps = 0
        self.paused_steps = 0
        self.peak_wrist_error_m = 0.0
        self.minimum_finger_force_n = float("inf")
        self.reason: str | None = None

    def update(self, observation) -> str | None:
        arm = observation.arms[0]
        gripper = arm.gripper
        assert gripper is not None and arm.ee_target is not None
        force = min(gripper.force, default=0.0)
        gap = abs(gripper.position[0] - gripper.position[1])
        error = float(np.linalg.norm(np.asarray(arm.ee_pose[:3]) - arm.ee_target[:3]))
        angle = float((Rotation.from_quat(arm.ee_target[3:]) * Rotation.from_quat(arm.ee_pose[3:]).inv()).magnitude())
        self.peak_wrist_error_m = max(self.peak_wrist_error_m, error)
        self.minimum_finger_force_n = min(self.minimum_finger_force_n, force)
        suspect_grasp = force < self.force_n or gap < self.initial_gap - 0.004
        reason = None
        if suspect_grasp:
            reason = "suspected_slip"
        elif error > 0.05 or angle > 0.25:
            reason = "wrist_tracking_error"
        return self._record(reason)

    def _record(self, reason: str | None) -> str | None:
        last_reason = self.reason
        self.reason = reason
        if reason is None:
            self.bad_steps = 0
        else:
            self.bad_steps = self.bad_steps + 1 if self.reason == last_reason else 1
        self.paused_steps += int(self.reason is not None)
        return self.reason

    @property
    def should_abort(self) -> bool:
        limit_s = 0.2 if self.reason == "suspected_slip" else 1.0
        return self.bad_steps >= int(np.ceil(limit_s / self.control_dt))
