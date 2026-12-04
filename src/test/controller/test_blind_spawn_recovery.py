from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from emet.controller.dynamem import blind_spawn


def _agent():
    return SimpleNamespace(
        space=SimpleNamespace(
            obstacle_map_mode="physical",
            is_valid=lambda _: False,
            last_validity={"reason": "unobserved_footprint", "unknown_footprint_cells": 2},
        ),
        robot=SimpleNamespace(),
        planner=SimpleNamespace(reset=Mock()),
        _current_planning_xyt=lambda: np.zeros(3),
        _find_phase_nav_timeout=lambda: 1.0,
        _filter_unsafe_nav_traj=Mock(return_value=([], "unobserved", None)),
        _execute_validated_waypoints=Mock(),
        _last_nav_plan={"footprint": {"checked_pose": [0, 0, 0]}},
    )


def test_blocked_recovery_uses_no_more_than_two_views(monkeypatch):
    agent = _agent()
    monkeypatch.setattr(blind_spawn.look, "supports_floor_observation", lambda _: True)
    capture = Mock(return_value={"ok": False, "status": "unknown_footprint_not_reduced"})
    monkeypatch.setattr(blind_spawn.look, "inspect_floor", capture)
    result = blind_spawn.recover_blind_spawn(agent)
    assert result["status"] == "no_validated_recovery_move"
    assert capture.call_count == 2
    assert {candidate["action"] for candidate in result["base_candidates"]} == {
        "move_forward", "move_backward", "rotate_base",
    }
    agent._execute_validated_waypoints.assert_not_called()


def test_occupied_footprint_never_dispatches(monkeypatch):
    agent = _agent()
    agent.space.last_validity.update(reason="occupied_footprint")
    capture = Mock()
    monkeypatch.setattr(blind_spawn.look, "inspect_floor", capture)
    assert blind_spawn.recover_blind_spawn(agent)["status"] == "checked_pose_still_occupied"
    capture.assert_not_called()
    agent._filter_unsafe_nav_traj.assert_not_called()


def test_recovery_requires_fresh_post_move_mapping(monkeypatch):
    agent = _agent()
    agent._filter_unsafe_nav_traj.return_value = ([], None, None)
    agent.robot._seq_id = 1
    agent.voxel_map = SimpleNamespace(observations=[])
    agent.update = lambda **_: agent.voxel_map.observations.append(object())
    execute = Mock(return_value={"code": "ok"})
    monkeypatch.setattr(blind_spawn, "execute_relative_motion", execute)
    monkeypatch.setattr(blind_spawn.look, "wait_post_motion_obs", Mock())
    result = blind_spawn.recover_blind_spawn(agent)
    assert result["status"] == "stale_navigation_observation"
    execute.assert_called_once_with(agent, "move_forward", 0.05)

    def fresh(robot, _timeout):
        robot._seq_id += 1

    monkeypatch.setattr(blind_spawn.look, "wait_post_motion_obs", fresh)
    result = blind_spawn.recover_blind_spawn(agent)
    assert result["ok"] and result["replan_required"]
    assert len(agent.voxel_map.observations) == 1
