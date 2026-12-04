# Copyright (c) Chris Paxton 2026
# Licensed under the Apache License, Version 2.0 (see LICENSE in the repository root).
from types import SimpleNamespace

import numpy as np
import pytest

from emet.motion.navigation_sweep import validate_navigation_sweep
from emet.robots.footprint import Footprint


def test_nav_filter_retains_first_sweep_failure_and_clears_stale_evidence():
    from emet.controller.dynamem.navigation import _filter_unsafe_nav_traj

    detail = {"reason": "unexplored", "checked_pose": [0.4, 0.0, 0.0]}
    space = SimpleNamespace(obstacle_map_mode="physical", last_validity=detail, is_valid=lambda p: False)
    controller = SimpleNamespace(space=space, planner=None)
    route, reason, _ = _filter_unsafe_nav_traj(controller, [[1, 0, 0]], start_xyt=[0, 0, 0])
    assert not route and reason.startswith("rejected_swept_footprint:")
    assert controller._last_nav_sweep_failure == detail
    assert controller._last_nav_sweep_failure is not detail
    space.is_valid = lambda p: True
    route, reason, _ = _filter_unsafe_nav_traj(controller, [[1, 0, 0]], start_xyt=[0, 0, 0])
    assert route and reason is None
    assert controller._last_nav_sweep_failure == {}


def test_sweep_rejects_obstacle_between_safe_endpoints():
    space = SimpleNamespace(is_valid=lambda p: not 0.45 < p[0] < 0.55, last_validity={"reason": "obstacle"})
    assert validate_navigation_sweep(space, [0, 0, 0], [[1, 0, 0]]) == (False, "obstacle")


def test_sweep_checks_rotation_and_unknown_start():
    space = SimpleNamespace(is_valid=lambda p: not 0.4 < p[2] < 0.6)
    assert not validate_navigation_sweep(space, [0, 0, 0], [[0, 0, 1]])[0]
    space.is_valid = lambda p: p[0] > 0
    assert not validate_navigation_sweep(space, [0, 0, 0], [[1, 0, 0]])[0]


def test_sweep_uses_short_yaw_arc_and_preserves_input():
    seen = []
    space = SimpleNamespace(is_valid=lambda p: seen.append(p.copy()) or True)
    start = np.array([0.0, 0.0, 3.1])
    assert validate_navigation_sweep(space, start, [[0, 0, -3.1]]) == (True, None)
    assert all(abs(p[2] - 3.1) < 0.1 for p in seen)
    assert start.tolist() == [0.0, 0.0, 3.1]


def test_sweep_rejects_nonfinite_pose():
    space = SimpleNamespace(is_valid=lambda p: True)
    assert validate_navigation_sweep(space, [0, 0, 0], [[float("nan"), 0, 0]]) == (False, "invalid_navigation_pose")


def test_conservative_footprint_contains_rotated_offset_corners():
    footprint = Footprint(length=0.33, width=0.34, length_offset=-0.1)
    for yaw in np.linspace(-np.pi, np.pi, 25):
        mask = footprint.get_conservative_rotated_mask(0.05, yaw)
        assert mask.shape[0] == mask.shape[1] and mask.shape[0] % 2 == 1
        for x in [-0.165, 0.165]:
            for y in [-0.17, 0.17]:
                bx = x - 0.1
                wx, wy = np.cos(yaw) * bx - np.sin(yaw) * y, np.sin(yaw) * bx + np.cos(yaw) * y
                i, j = np.round(np.array([wx, wy]) / 0.05).astype(int) + mask.shape[0] // 2
                assert mask[i, j]


def test_fractional_base_pose_does_not_shift_footprint_rearward():
    fp = Footprint(length=0.33, width=0.34, length_offset=-0.1)
    pose = np.array([-1.0023702383, -0.2798024416, 0.0185558926])
    cells = fp.grid_cells(0.1, pose, [512, 512])
    assert cells[:, 0].min() == 499
    assert not any(tuple(cell) in {(498, 507), (498, 508), (498, 510), (498, 511)} for cell in cells)
    # A sub-cell shift changes occupied cells even when int(grid coordinate) does not.
    moved = fp.grid_cells(0.1, pose + [0.06, 0, 0], [512, 512])
    assert {tuple(c) for c in moved} != {tuple(c) for c in cells}


def test_fractional_raster_is_translation_equivariant_and_conservative():
    fp = Footprint(length=0.67, width=0.31, length_offset=-0.19, width_offset=0.04)
    origin = np.array([20, 30])
    for yaw in np.linspace(-np.pi, np.pi, 17):
        pose = np.array([-0.023, 0.076, yaw])
        cells = {tuple(c) for c in fp.grid_cells(0.1, pose, origin)}
        shifted = {tuple(c - [3, -2]) for c in fp.grid_cells(0.1, pose + [0.3, -0.2, 0], origin)}
        assert cells == shifted
        for x in np.linspace(-fp.length / 2, fp.length / 2, 11):
            for y in np.linspace(-fp.width / 2, fp.width / 2, 11):
                bx, by = x + fp.length_offset, y + fp.width_offset
                point = pose[:2] + [np.cos(yaw) * bx - np.sin(yaw) * by, np.sin(yaw) * bx + np.cos(yaw) * by]
                index = tuple(np.floor(point / 0.1 + origin + 0.5).astype(int))
                assert index in cells


def test_differential_route_checks_travel_heading_outside_endpoint_yaws():
    from emet.motion.navigation_sweep import differential_drive_waypoints

    start, goal = np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.5, 0.0])
    route = differential_drive_waypoints(start, goal)
    np.testing.assert_allclose(route[0], [0, 0, np.pi / 2])
    np.testing.assert_allclose(route[-1], goal)
    steps = np.diff(np.array([start, *route])[:, :2], axis=0)
    assert np.linalg.norm(steps, axis=1).max() <= 0.2

    class Space:
        def is_valid(self, pose):
            return abs(pose[2]) < 0.5

    # Endpoint interpolation missed the turn needed to drive sideways.
    assert validate_navigation_sweep(Space(), start, [goal])[0]
    assert not validate_navigation_sweep(Space(), start, route)[0]


def test_differential_route_turn_in_place_has_single_goal():
    from emet.motion.navigation_sweep import differential_drive_waypoints

    assert differential_drive_waypoints([1, 2, 0], [1, 2, 1]) == [[1.0, 2.0, 1.0]]


def test_reverse_drive_avoids_unnecessary_half_turn_with_short_segments():
    from emet.motion.navigation_sweep import differential_drive_waypoints

    route = np.array(differential_drive_waypoints([0, 0, 0], [-0.6, 0, 0], allow_reverse=True))
    assert np.all(np.abs(route[:, 2]) < 1e-8)
    assert np.linalg.norm(np.diff(np.vstack(([0, 0, 0], route))[:, :2], axis=0), axis=1).max() <= 0.2 + 1e-8
    np.testing.assert_allclose(route[-1], [-0.6, 0, 0], atol=1e-12)


def test_drive_compression_keeps_corner_and_bounds_translation():
    from emet.motion.navigation_sweep import compress_drive_waypoints

    route = [[x, 0, 0] for x in np.linspace(0.025, 0.4, 16)]
    route += [[0.4, 0, yaw] for yaw in np.linspace(0.05, np.pi / 2, 32)]
    route += [[0.4, y, np.pi / 2] for y in np.linspace(0.025, 0.4, 16)]
    compressed = np.array(compress_drive_waypoints([0, 0, 0], route))
    assert len(compressed) == 5
    np.testing.assert_allclose(compressed[2], [0.4, 0, np.pi / 2])
    assert np.linalg.norm(np.diff(np.vstack(([0, 0, 0], compressed))[:, :2], axis=0), axis=1).max() <= 0.2 + 1e-8


def test_checked_shortcut_removes_grid_stair_turns_and_keeps_exact_terminal_pose():
    from emet.motion.navigation_sweep import shortcut_navigation_route

    space = SimpleNamespace(is_valid=lambda pose: True)
    route = [[0.1, 0, 0], [0.1, 0.1, np.pi / 2], [0.2, 0.1, 0], [0.3, 0.1, 0]]
    short = shortcut_navigation_route(space, [0, 0, 0], route)
    np.testing.assert_allclose(short[-1], route[-1])
    assert validate_navigation_sweep(space, [0, 0, 0], short)[0]
    drive_yaws = [
        p[2]
        for a, p in zip([[0, 0, 0], *short], short, strict=False)
        if np.linalg.norm(np.asarray(p)[:2] - np.asarray(a)[:2]) > 1e-8
    ]
    assert np.allclose(drive_yaws, np.arctan2(0.1, 0.3))
    assert np.linalg.norm(np.diff(np.array([[0, 0, 0], *short])[:, :2], axis=0), axis=1).max() <= 0.2 + 1e-8


@pytest.mark.parametrize("reason", ["occupied_footprint", "unobserved_footprint"])
def test_shortcut_does_not_cut_through_obstacles_or_unknown_floor(reason):
    from emet.motion.navigation_sweep import shortcut_navigation_route

    space = SimpleNamespace(
        is_valid=lambda p: not (0.35 < p[0] < 0.65 and 0.35 < p[1] < 0.65), last_validity={"reason": reason}
    )
    start, route = [0, 0, 0], [[0, 1, np.pi / 2], [1, 1, 0]]
    assert not validate_navigation_sweep(space, start, [[1, 1, 0]])[0]
    short = shortcut_navigation_route(space, start, route)
    assert short and validate_navigation_sweep(space, start, short)[0]
    assert any(abs(p[0]) < 1e-8 and p[1] > 0.9 for p in short)


def test_shortcut_rejects_a_route_whose_required_drive_turn_is_unsafe():
    from emet.motion.navigation_sweep import shortcut_navigation_route

    space = SimpleNamespace(is_valid=lambda pose: abs(pose[2]) < 0.5)
    assert not shortcut_navigation_route(space, [0, 0, 0], [[0, 0.5, 0]])


def test_shortcut_keeps_corner_travel_heading_without_a_grid_yaw_round_trip():
    from emet.motion.navigation_sweep import shortcut_navigation_route

    space = SimpleNamespace(is_valid=lambda p: not (0.35 < p[0] < 0.65 and 0.35 < p[1] < 0.65))
    # The old grid heading pi is steering metadata, not a task constraint.
    route = [[0, 1, np.pi], [1, 1, 0]]
    short = shortcut_navigation_route(space, [0, 0, 0], route)
    assert short and validate_navigation_sweep(space, [0, 0, 0], short)[0]
    assert max(abs(p[2]) for p in short) <= np.pi / 2 + 1e-8
    np.testing.assert_allclose(short[-1], route[-1])


def test_drive_effort_counts_geometry_and_turns_independently_of_waypoint_density():
    from emet.motion.navigation_sweep import drive_route_effort

    options = {"translation_step_m": 0.1, "rotation_step_rad": np.pi / 2}
    assert drive_route_effort([0, 0, 0], [[1, 0, 0], [1, 0, np.pi]], **options) == pytest.approx(12)
    assert drive_route_effort(
        [0, 0, 0], [[0.25, 0, 0], [0.5, 0, 0], [1, 0, 0], [1, 0, np.pi]], **options
    ) == pytest.approx(12)
    with pytest.raises(ValueError):
        drive_route_effort([0, 0, 0], [], translation_step_m=0, rotation_step_rad=1)


@pytest.mark.parametrize("proposal", [[[0.2, 0, 0]], [[0.2, 0.2, 0], [0.2, 0, 0]], [[0.1, 0, 0]]])
def test_route_proposal_requires_fresh_sweep_and_correct_endpoint(proposal):
    from types import SimpleNamespace

    from emet.motion.navigation_sweep import execute_measured_route

    state = np.zeros(3)
    plans, events, commands = [], [], []
    space = SimpleNamespace(is_valid=lambda p: p[1] < 0.1, last_validity={"reason": "new_obstacle"})

    def move(p, **kwargs):
        commands.append(list(p))
        state[:] = p
        return True

    def plan(start, goal):
        np.testing.assert_array_equal(start, np.zeros(3))
        plans.append(True)
        return [goal.tolist()]

    result = execute_measured_route(
        SimpleNamespace(move_base_to=move),
        goal=[0.2, 0, 0],
        measure=lambda: state.copy(),
        plan_route=plan,
        space=space,
        initial_route=proposal,
        event=lambda **row: events.append(row),
    )
    assert result.success and commands == [[0.2, 0, 0]]
    valid_proposal = proposal == [[0.2, 0, 0]]
    assert plans == ([] if valid_proposal else [True])
    assert events[0]["phase"] == "navigation_route_reuse"
    assert events[0]["accepted"] == valid_proposal


def test_route_proposal_is_not_reused_after_measured_divergence():
    from types import SimpleNamespace

    from emet.motion.navigation_sweep import execute_measured_route

    state = np.zeros(3)
    calls, plans, cancels = [], [], []

    def move(p, **kwargs):
        calls.append(list(p))
        state[:] = [0.1, 0, 0] if len(calls) == 1 else p
        return len(calls) > 1

    def plan(start, goal):
        plans.append(start.tolist())
        return [goal.tolist()]

    result = execute_measured_route(
        SimpleNamespace(move_base_to=move, cancel_navigation=lambda: cancels.append(True) or True),
        goal=[0.2, 0, 0],
        measure=lambda: state.copy(),
        plan_route=plan,
        space=SimpleNamespace(is_valid=lambda p: True),
        initial_route=[[0.2, 0, 0]],
    )
    assert result.success and result.replans == 1
    assert plans == [[0.1, 0, 0]] and cancels == [True]


def test_recovery_sweep_can_enter_unknown_but_never_occupied():
    from types import SimpleNamespace
    from emet.motion.navigation_sweep import validate_navigation_sweep

    space = SimpleNamespace(last_validity={})
    occupied_after = 1.0

    def is_valid(pose):
        reason = "occupied_footprint" if pose[0] >= occupied_after else "unobserved_footprint"
        space.last_validity = {
            "reason": reason, "unknown_cells": [[1, 2]],
            "occupied_cells": [[1, 2]] if reason == "occupied_footprint" else [],
        }
        return False

    space.is_valid = is_valid
    assert validate_navigation_sweep(space, [0, 0, 0], [[0.10, 0, 0]]) == (False, "unobserved_footprint")
    assert validate_navigation_sweep(space, [0, 0, 0], [[0.10, 0, 0]], allow_unobserved=True) == (True, None)
    occupied_after = 0.05
    assert validate_navigation_sweep(space, [0, 0, 0], [[0.10, 0, 0]], allow_unobserved=True) == (
        False, "occupied_footprint"
    )
