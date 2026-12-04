# Copyright (c) Chris Paxton 2026
# Licensed under the Apache License, Version 2.0.

"""Velocity-servo commands for a planar base with calibrated joint friction."""

import numpy as np


def compensate_planar_stiction(rates, friction_in_control_units):
    """Offset Coulomb friction with a continuous command near zero speed."""
    rates = np.asarray(rates, dtype=float)
    return np.where(
        np.abs(rates) > 1e-3,
        rates + friction_in_control_units * np.tanh(rates / 0.015),
        0.0,
    )


def turn_feedback_twist(xy_error, yaw_error, limits):
    """Proportional chassis tracking with bounded translation and yaw."""
    twist = 2.0 * np.array([*xy_error, yaw_error], dtype=float)
    limits = np.asarray(limits, dtype=float)
    speed = np.linalg.norm(twist[:2] / limits[:2])
    if speed > 1.0:
        twist[:2] /= speed
    twist[2] = np.clip(twist[2], -limits[2], limits[2])
    return twist
