from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from emet.controller.dynamem.navigation import execute_action, navigate


@pytest.mark.parametrize(
    ("grounding", "visible_approach"),
    [
        ({"ok": True, "geometry": {"xyz": [0.4, 0.1, 0.9]}}, True),
        ({"ok": True, "geometry": {"xyz": [1.1, 0.0, 0.9]}}, False),
        ({"ok": True, "geometry": {"xyz": [0.0, 0.4, 0.9]}}, False),
        ({"ok": False}, False),
    ],
)
def test_object_search_requires_current_rgbd_inside_approach_workspace(grounding, visible_approach):
    robot = SimpleNamespace(
        switch_to_navigation_mode=Mock(),
        get_emet_session=lambda: {"capabilities": {"navigation_approach_distance_m": [0.32, 0.95]}},
    )
    controller = SimpleNamespace(
        robot=robot,
        _realtime_updates=True,
        _current_planning_xyt=lambda: np.zeros(3),
        ground_current_view=Mock(return_value=grounding),
        process_text=Mock(return_value=[]),
        _record_nav_plan_fields=Mock(),
    )

    status, xyz = execute_action(controller, "sponge")

    controller.ground_current_view.assert_called_once_with("sponge")
    if visible_approach:
        assert status is True
        np.testing.assert_array_equal(xyz, grounding["geometry"]["xyz"])
        controller.process_text.assert_not_called()
    else:
        assert status is None and xyz is None
        controller.process_text.assert_called()


@pytest.mark.parametrize(
    ("reason", "checked_pose", "expected"),
    [
        ("unobserved_footprint", [0.0, 0.0, -np.pi], "insufficient_floor_coverage"),
        ("unobserved_footprint", [0.1, 0.0, -np.pi], "no_reachable_workspace"),
        ("unobserved_footprint", [0.0, 0.0, np.pi / 2], "no_reachable_workspace"),
        ("occupied_footprint", [0.0, 0.0, -np.pi], "no_reachable_workspace"),
    ],
)
def test_object_search_reports_missing_floor_at_measured_start(reason, checked_pose, expected):
    controller = SimpleNamespace(
        robot=SimpleNamespace(switch_to_navigation_mode=Mock()),
        _realtime_updates=True,
        _current_planning_xyt=lambda: np.array([0.0, 0.0, np.pi]),
        _record_nav_plan_fields=Mock(),
    )

    def process_text(text, _start):
        controller._last_nav_plan = (
            {"outcome": "no_reachable_workspace", "approach_sampling": {"unvalidated_approach_xyt": [0.1, 0, 0]}}
            if text
            else {"footprint": {"reason": reason, "checked_pose": checked_pose}}
        )
        return []

    controller.process_text = process_text
    assert execute_action(controller, "mug") == (None, None)
    evidence = controller._record_nav_plan_fields.call_args.kwargs
    assert evidence["outcome"] == expected
    assert evidence["floor_blocker_at_start"] == (expected == "insufficient_floor_coverage")
    assert evidence["prospective_goal"]


def test_find_replans_once_after_successful_blind_start_recovery(monkeypatch):
    point = np.array([0.4, 0.0, 0.9])
    recovery = Mock(return_value={
        "ok": True,
        "status": "ok",
        "motion": {"data": {"measured_body_delta_xyt": [0.05, 0.0, 0.0]}},
    })
    monkeypatch.setattr("emet.controller.dynamem.blind_spawn.recover_blind_spawn", recovery)
    controller = SimpleNamespace(
        maybe_save_rerun_recording=Mock(),
        execute_action=Mock(side_effect=[(None, None), (True, point)]),
        _last_nav_plan={"floor_blocker_at_start": True},
        _record_nav_plan_fields=Mock(),
    )

    np.testing.assert_array_equal(navigate(controller, "mug"), point)
    recovery.assert_called_once_with(controller)
    assert controller.execute_action.call_count == 2
    evidence = controller._record_nav_plan_fields.call_args.kwargs["floor_recovery"]
    assert evidence["measured_body_delta_xyt"] == [0.05, 0.0, 0.0]
