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
