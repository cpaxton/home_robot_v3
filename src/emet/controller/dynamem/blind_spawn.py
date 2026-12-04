"""Bounded recovery from a footprint rejection using onboard observations."""

import numpy as np

from emet.controller.dynamem import look
from emet.controller.dynamem.relative_motion import (
    execute_relative_motion,
    motion_capabilities,
    relative_goal,
    supports_relative_motion,
)

_ACTIONS = (
    ("move_forward", 0.05),
    ("move_forward", 0.10),
    ("rotate_base", -15.0),
    ("rotate_base", 15.0),
    ("move_backward", 0.10),
    ("move_backward", 0.05),
)


def measured_arm_is_tucked(robot):
    """Return the measured Panda tuck feature, or None when unavailable."""
    spec = getattr(robot, "_spec", None)
    read_joints = getattr(robot, "get_joint_positions", None)
    if getattr(spec, "name", None) != "panda_omron" or not callable(read_joints):
        return None
    from emet.robots.panda_omron import PANDA_OMRON_ARM_JOINTS, PANDA_OMRON_RECOVERY_TUCK_Q

    try:
        joints = np.asarray(read_joints(timeout=0.5), dtype=float)
        names = list(spec.joint_names)
        arm = joints[[names.index(name) for name in PANDA_OMRON_ARM_JOINTS]]
    except (ValueError, IndexError, TypeError, OSError, RuntimeError):
        return None
    if not np.isfinite(arm).all():
        return None
    return bool(np.max(abs(arm - PANDA_OMRON_RECOVERY_TUCK_Q)) <= 0.05)


def _base_candidates(agent, start, *, allow_unobserved=False):
    candidates = []
    caps = motion_capabilities(agent)
    agent.planner.reset()
    for tool, value in _ACTIONS:
        goal = relative_goal(start, tool, value)
        _, rejection, _ = agent._filter_unsafe_nav_traj(
            [goal], start_xyt=start, explore_goal=False,
            **({"allow_unobserved": True} if allow_unobserved else {}),
        )
        detail = getattr(agent, "_last_nav_sweep_failure", {}) or {}
        count = max(1, detail.get("footprint_cells") or 0)
        supported = tool != "rotate_base" or not caps.get("observed_only") or caps.get("turn_in_place")
        candidates.append({
            "action": tool, "value": value, "eligible": bool(supported and rejection is None),
            "unknown_fraction": len(detail.get("unknown_cells", [])) / count,
            "occupied_fraction": len(detail.get("occupied_cells", [])) / count,
            "reason": rejection if supported else "turn_policy_unavailable",
        })
    return candidates


def recover_blind_spawn(agent):
    """Collect up to two stationary views, then attempt at most one validated move."""
    from emet.controller.dynamem.navigation import _save_navigation_evidence

    if not supports_relative_motion(agent):
        return {"ok": False, "status": "validated_motion_unavailable"}
    plan = getattr(agent, "_last_nav_plan", None) or {}
    pose = (plan.get("footprint") or {}).get("checked_pose")
    if pose is None:
        pose = (plan.get("approach_sampling") or {}).get("unvalidated_approach_xyt")
    before = look._rejected_footprint_status(agent, pose)
    if before is None:
        return {"ok": False, "status": "missing_rejected_footprint"}
    if before["reason"] in {"occupied_footprint", "obstacle"}:
        return {
            "ok": False, "status": "checked_pose_still_occupied", "footprint": before,
            "arm_is_tucked": measured_arm_is_tucked(agent.robot),
        }

    mounted = look._mounted_floor_capture(agent.robot)
    if mounted is not None:
        presets = motion_capabilities(agent)["stationary_floor_views"][:3]
    elif look.supports_floor_observation(agent) and look.floor_head_bounds(agent.robot) is not None:
        pan, tilt = look.floor_head_bounds(agent.robot)
        presets = [(angle, tilt[0]) for angle in (pan[0], (pan[0] + pan[1]) / 2, pan[1])]
    else:
        presets = []

    views = []
    remaining = list(presets)
    for _ in range(3):
        start = np.asarray(agent._current_planning_xyt(), dtype=float)
        if start.shape != (3,) or not np.isfinite(start).all():
            return {"ok": False, "status": "motion_measurement_unavailable", "views": views}
        candidates = _base_candidates(agent, start)
        first = next((c for c in candidates if c["eligible"]), None)
        using_unobserved = False
        if first is None and (len(views) >= 2 or not remaining):
            candidates = _base_candidates(agent, start, allow_unobserved=True)
            first = next((c for c in candidates if c["eligible"]), None)
            using_unobserved = first is not None
        if first is not None:
            agent._last_nav_plan = plan
            motion = execute_relative_motion(
                agent, first["action"], first["value"],
                **({"allow_unobserved": True} if using_unobserved else {}),
            )
            status = motion.get("code")
            if status == "ok":
                sequence = getattr(agent.robot, "_seq_id", None)
                look.wait_post_motion_obs(agent.robot, agent._find_phase_nav_timeout())
                if not isinstance(sequence, int) or getattr(agent.robot, "_seq_id", sequence) <= sequence:
                    status = "stale_navigation_observation"
                else:
                    count = len(agent.voxel_map.observations)
                    agent.update(full_perception=False)
                    if len(agent.voxel_map.observations) <= count:
                        status = "navigation_map_update_missing"
            _save_navigation_evidence(agent, start, agent._current_planning_xyt(), source="recovery", motion=motion)
            return {
                "ok": status == "ok", "status": status,
                "views": views, "base_candidates": candidates, "motion": motion,
                "arm_is_tucked": measured_arm_is_tucked(agent.robot),
                "replan_required": True, "allowed_unobserved_floor": using_unobserved,
            }
        if len(views) >= 2 or not remaining:
            break
        view = remaining.pop(0)
        agent._last_nav_plan = plan
        if mounted is not None:
            result = look._observe_mounted_floor(agent, mounted, 1, camera_name=view, checked_pose=pose)
        else:
            result = look.inspect_floor(agent, pan_rad=view[0], tilt_rad=view[1])
        views.append({"preset": view, "result": result})
        if result.get("status") in {"stationary_capture_base_moved", "head_observation_failed", "task_view_unavailable"}:
            return {"ok": False, "status": result["status"], "views": views}

    agent._last_nav_plan = plan
    _save_navigation_evidence(agent, start, start, source="recovery", motion={"candidates": candidates})
    return {
        "ok": False, "status": "no_validated_recovery_move", "views": views,
        "base_candidates": candidates, "footprint": look._rejected_footprint_status(agent, pose),
        "arm_is_tucked": measured_arm_is_tucked(agent.robot),
    }
