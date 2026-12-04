from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from emet.controller.dynamem.navigation import execute_action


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
