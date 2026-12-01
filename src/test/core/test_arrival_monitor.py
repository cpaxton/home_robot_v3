# Copyright (c) Chris Paxton 2026
#
# Licensed under the Apache License, Version 2.0 (see LICENSE in the repository root).

import pytest

from emet.core.navigation_result import ArrivalMonitor


def monitor():
    return ArrivalMonitor({"resolved_goal": [0, 0, 0]}, "precision", now=0)


def update(m, t, pose=(0, 0, 0), stopped=True):
    return m.update(pose, sample_time=t, now=t, stopped=stopped)


def test_requires_three_distinct_samples_and_settling():
    m = monitor()
    assert update(m, 0) is None
    assert m.update([0, 0, 0], sample_time=0, now=0.3, stopped=True) is None
    assert update(m, 0.4) is None
    assert update(m, 0.6)[0] == "succeeded"


def test_boundary_noise_resets_settling_without_failure():
    m = monitor()
    assert update(m, 0) is None
    assert update(m, 0.2, (0.021, 0, 0), stopped=False) is None
    assert update(m, 0.4) is None
    assert update(m, 0.6) is None
    assert update(m, 1.0)[0] == "succeeded"


def test_moving_inside_tolerance_is_not_success():
    m = monitor()
    assert update(m, 0) is None
    assert update(m, 0.3, (0.01, 0, 0)) is None
    assert update(m, 0.6, (0.019, 0, 0)) is None


@pytest.mark.parametrize("pose", [(float("nan"), 0, 0), (0,), None])
def test_invalid_pose_does_not_refresh_freshness(pose):
    m = monitor()
    assert update(m, 0.5, pose) is None
    assert update(m, 1.1)[1]["reason"] == "stale navigation pose"


def test_duplicate_poses_go_stale():
    m = monitor()
    assert update(m, 0) is None
    assert m.update([0, 0, 0], sample_time=0, now=1.1, stopped=True)[0] == "failed"


def test_corrections_bounded_and_only_requested_when_stopped():
    m = monitor()
    assert update(m, 0, (1, 0, 0), stopped=False) is None
    for start in (0.25, 1.25):
        assert update(m, start, (1, 0, 0)) is None
        assert update(m, start + 0.25, (1, 0, 0)) is None
        assert update(m, start + 0.5, (1, 0, 0))[0] == "correct"
    assert update(m, 2.25, (1, 0, 0)) is None
    assert update(m, 2.5, (1, 0, 0)) is None
    assert update(m, 2.75, (1, 0, 0))[1]["reason"] == "navigation correction budget exhausted"


def test_stalled_motion_has_fresh_telemetry_but_no_progress():
    m = monitor()
    for i in range(10):
        assert update(m, i * 0.5, (1, 0, 0), stopped=False) is None
    assert update(m, 5, (1, 0, 0), stopped=False)[1]["reason"] == "navigation stalled"


def test_slow_simulation_gets_a_measured_time_progress_window():
    m = monitor()
    for tick in range(51):
        assert m.update([1 - .0003 * tick, 0, 0], sample_time=.1 * tick, now=tick, stopped=False) is None


def test_slow_simulation_still_rejects_a_real_stall():
    m = monitor()
    for tick in range(50):
        assert m.update([1, 0, 0], sample_time=.1 * tick, now=tick, stopped=False) is None
    assert m.update([1, 0, 0], sample_time=5, now=50, stopped=False)[1]['reason'] == 'navigation stalled'


def test_manipulation_policy_requires_tighter_measured_arrival():
    m = ArrivalMonitor({'resolved_goal': [0,0,0]}, 'manipulation', now=0)
    for t in [0, .3, .6]:
        result = update(m,t,pose=(.015,0,.02))
        assert result is None or result[0] == "correct"
    for t in [.8,1.1]:
        assert update(m,t,pose=(.008,0,.01)) is None
    assert update(m,1.4,pose=(.008,0,.01))[0] == 'succeeded'


def test_turn_policy_reports_peak_xy_drift_and_stops_before_arrival():
    from emet.core.navigation_result import ArrivalMonitor

    monitor = ArrivalMonitor(
        {"resolved_goal": [1.0, 2.0, 0.5], "turn_anchor_xy": [1.0, 2.0]},
        "turn_in_place",
        now=0.0,
    )
    assert monitor.update([1.01, 2.0, 0.25], sample_time=0.1, now=0.1, stopped=False) is None
    status, result = monitor.update([1.04, 2.0, 0.5], sample_time=0.2, now=0.2, stopped=False)
    assert status == "failed"
    assert result["reason"] == "turn XY drift exceeded"
    assert result["peak_xy_drift_m"] > 0.03
