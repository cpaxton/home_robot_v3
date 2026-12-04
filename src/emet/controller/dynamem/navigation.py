# Copyright (c) Chris Paxton 2026
#
# Licensed under the Apache License, Version 2.0 (see LICENSE in the repository root).
"""Text command routing, exploration, A* execute, and safety filters."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch

from emet.controller.dynamem.constants import (
    DYNAMEM_HEAD_SETTLE_S,
    DYNAMEM_NAV_CHUNK_WPS,
    DYNAMEM_NAV_MAX_HOPS,
    _finite_xyz_traj_target,
)
from emet.controller.dynamem.relative_motion import motion_capabilities
from emet.controller.habitat_nav import (
    NavAttemptResult,
    goal_key_xy,
    pick_uncovered_explore_target,
)
from emet.core.navigation_result import UNOBSERVED_FOOTPRINT_STATUS, sweep_rejection_status
from emet.motion.algo.a_star import AStar
from emet.utils.logger import Logger

logger = Logger(__name__)


def _maybe_emit_navgrid_ascii(self, *, context: str = "") -> None:
    from emet.mapping.debug_navgrid_ascii import (
        build_navgrid_from_voxel_map,
        maybe_print_navgrid_ascii,
        navgrid_context_allowed,
    )

    if not navgrid_context_allowed(context):
        return
    try:
        robot_xy = self.world_base_xy()
    except Exception:
        robot_xy = None
    try:
        text = build_navgrid_from_voxel_map(
            self.voxel_map,
            graph_memory=getattr(self, "graph_memory", None),
            robot_xy=robot_xy,
        )
        if context:
            text = f"[navgrid:{context}]\n{text}"
        maybe_print_navgrid_ascii(text)
    except Exception as exc:
        logger.warning(f"Navgrid ASCII render skipped: {exc}")


def _filter_unsafe_nav_traj(
    self,
    traj: list,
    *,
    start_xyt: np.ndarray | list[float] | None = None,
    explore_goal: bool = False,
    allow_unobserved: bool = False,
) -> tuple[list, str | None, float | None]:
    """Drop low-clearance / unexplored waypoints before confirm/exec.

    ``explore_goal`` exempts only the terminal waypoint from the unexplored-cell
    rejection: a frontier-explore goal sits at the unexplored edge by definition,
    so refusing it makes coverage mapping never navigate. Interior waypoints must
    still be explored cells, and the goal still passes the clearance / LOS checks.

    Returns:
        (filtered_traj, reject_reason, min_clearance_m). reject_reason is set when the
        executable chunk would be empty after filtering (same as planner failure).
    """
    self._last_nav_sweep_failure = {}
    if not traj:
        return [], "no_plan", None
    if allow_unobserved and len(traj) != 1:
        return [], "unobserved_recovery_requires_single_move", None
    if getattr(getattr(self, "space", None), "obstacle_map_mode", None) == "physical":
        from emet.motion.navigation_sweep import validate_navigation_sweep

        poses = list(traj)
        if len(poses) >= 2 and np.isnan(np.asarray(poses[-2]).reshape(-1)[:2]).all():
            poses = poses[:-2]
        if start_xyt is None:
            return [], "missing_measured_start", None
        valid, reason = validate_navigation_sweep(
            self.space, start_xyt, poses, allow_unobserved=allow_unobserved,
        )
        if not valid:
            self._last_nav_sweep_failure = dict(getattr(self.space, "last_validity", {}) or {})
            return [], sweep_rejection_status(reason), None
    elif allow_unobserved:
        return [], "validated_motion_unavailable", None
    planner = getattr(self, "planner", None)
    if planner is None:
        return list(traj), None, None
    if getattr(planner, "_clearance_m", None) is None:
        try:
            planner.reset()
        except Exception:
            pass

    min_c = float(getattr(self, "_min_clearance_m", getattr(planner, "min_clearance_m", 0.0)) or 0.0)
    # Preserve trailing [nan, object_xyz] marker if present.
    object_tail: list = []
    body = list(traj)
    if len(body) >= 2:
        mid = np.asarray(body[-2], dtype=np.float64).reshape(-1)
        if mid.size >= 2 and np.isnan(mid[:2]).all():
            object_tail = body[-2:]
            body = body[:-2]

    start_xy = None
    if start_xyt is not None:
        s = np.asarray(start_xyt, dtype=np.float64).reshape(-1)
        if s.size >= 2 and np.isfinite(s[:2]).all():
            start_xy = (float(s[0]), float(s[1]))

    kept: list = []
    reject: str | None = None
    clearances: list[float] = []
    prev_xy: tuple[float, float] | None = None
    prev_is_start = False
    n_body = len(body)
    for i, raw in enumerate(body):
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        if arr.size < 2 or not np.isfinite(arr[:2]).all():
            continue
        xy = (float(arr[0]), float(arr[1]))
        # Always keep the first waypoint when it matches start (robot may sit in tight clearance).
        is_start = start_xy is not None and abs(xy[0] - start_xy[0]) < 1e-3 and abs(xy[1] - start_xy[1]) < 1e-3
        # Frontier-explore goals are at the unexplored edge by definition; only the
        # final goal is exempt. Interior waypoints must remain explored cells.
        is_goal = explore_goal and i == n_body - 1
        unknown_goal = allow_unobserved and not planner.is_explored_xy(xy)
        if not allow_unobserved and not is_start and not is_goal and not planner.is_explored_xy(xy):
            reject = "rejected_unexplored"
            break
        c = float(planner.clearance_at_xy(xy))
        if not unknown_goal:
            clearances.append(c)
        # The 2D clearance field uses zero for unknown. In recovery the swept
        # footprint above still checks those cells for occupied space and hazards.
        if not unknown_goal and not is_start and min_c > 0 and c < min_c:
            reject = "rejected_low_clearance"
            break
        # Mid-segment samples: reject chords that scrape low-clearance cells
        # between two individually-safe waypoints (post-simplify hazard).
        # The first segment may leave a tight start cell for the planner's
        # nearest clearance-safe escape cell.
        if prev_xy is not None and not is_start and not prev_is_start and hasattr(planner, "to_pt"):
            try:
                if not planner.is_in_line_of_sight(planner.to_pt(prev_xy), planner.to_pt(xy)):
                    reject = "rejected_low_clearance_segment"
                    break
            except Exception:
                pass
        kept.append(raw if isinstance(raw, list) else arr.tolist())
        prev_xy = xy
        prev_is_start = is_start

    min_along = float(min(clearances)) if clearances else None
    if not kept:
        return [], reject or "rejected_low_clearance", min_along
    if reject is not None:
        # Do not label a truncated prefix as a complete route or attach its
        # original arrival marker. Replan instead of repeating the same prefix.
        return [], reject, min_along
    if object_tail:
        kept.extend(object_tail)
    return kept, None, min_along


def _mark_nav_goal_blocked(self, *, reason: str = "aborted_waypoint_timeout") -> None:
    """Remember the last nav goal so explore multi-goal A* skips it next time."""
    # A failed chunk invalidates its continuation; otherwise process_text resumes
    # the saved target before consulting any of the blocked-aware samplers.
    space = getattr(self, "space", None)
    if space is not None:
        space.traj = None
    if reason == UNOBSERVED_FOOTPRINT_STATUS:
        # Missing sensor coverage is not evidence that the destination is
        # unreachable. Keep the failed route invalidated, but let a new plan
        # recheck it after sensing rather than blacklisting it for the episode.
        # Full swept-footprint validation and the caller's retry budget remain.
        self._record_nav_plan_fields(outcome=reason, blocked_after_abort=False)
        return
    blocked = getattr(self, "_habitat_blocked_goals", None)
    if blocked is None:
        self._habitat_blocked_goals = set()
        blocked = self._habitat_blocked_goals
    recent = getattr(self, "_habitat_recent_goals", None)
    if recent is None:
        self._habitat_recent_goals = []
        recent = self._habitat_recent_goals

    meta = dict(getattr(self, "_last_nav_plan", None) or {})
    candidates: list[tuple[float, float]] = []
    for key in ("goal_xyt", "object_xyz", "effective_goal_xy"):
        raw = meta.get(key)
        if raw is None:
            continue
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)
        if arr.size >= 2 and np.isfinite(arr[:2]).all():
            candidates.append((float(arr[0]), float(arr[1])))
    traj = meta.get("traj") or []
    for p in reversed(list(traj)):
        arr = np.asarray(p, dtype=np.float64).reshape(-1)
        if arr.size >= 2 and np.isfinite(arr[:2]).all():
            candidates.append((float(arr[0]), float(arr[1])))
            break
    for xy in candidates:
        key = goal_key_xy(xy)
        blocked.add(key)
        recent.append(key)
    del recent[:-16]
    self._record_nav_plan_fields(outcome=reason, blocked_after_abort=True)
    logger.warning(f"Nav abort ({reason}): marked {len(candidates)} goal key(s) blocked for replan/explore skip")


def _record_nav_plan_fields(self, **fields: Any) -> None:
    meta = dict(getattr(self, "_last_nav_plan", None) or {})
    meta.update(fields)
    self._last_nav_plan = meta


def _save_navigation_evidence(self, before, after, *, source, motion=None):
    """Retain each bounded attempt, not only the last step shown in chat."""
    import json
    import os
    from pathlib import Path

    directory = os.environ.get("EMET_EQA_EPISODE_DIR")
    if not directory:
        return
    from PIL import Image

    def array(value):
        return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)

    root = Path(directory) / "navigation"
    root.mkdir(parents=True, exist_ok=True)
    stem = root / f"{source}_{time.time_ns()}"
    obs = self.robot.get_observation()
    obstacles, explored = self.space.get_navigation_map()
    fields = {
        "obstacles": array(obstacles),
        "explored": array(explored),
        "sensor_observed": array(self.voxel_map.get_sensor_observed_cells()),
        "grid_resolution_m": self.voxel_map.grid_resolution,
        "grid_origin_cells": array(self.voxel_map.grid_origin),
        "before_xyt": before,
        "after_xyt": after,
    }
    if obs is not None:
        for name in ("depth", "camera_K", "camera_pose"):
            if getattr(obs, name, None) is not None:
                fields[name] = array(getattr(obs, name))
        if obs.rgb is not None:
            Image.fromarray(array(obs.rgb).astype(np.uint8)).save(stem.with_suffix(".png"))
    np.savez_compressed(stem.with_suffix(".npz"), **fields)
    command = getattr(self.robot, "_last_navigation_command", None)
    receipt = None
    if command is not None:
        from emet.core.command_client import command_receipt

        receipt = command_receipt(self.robot, command)
    payload = {
        "plan": getattr(self, "_last_nav_plan", None),
        "motion": motion,
        "navigation_receipt": receipt,
        "map_mode": self.space.obstacle_map_mode,
        "view_capture": "after_attempt; not independently synchronized to map ingestion",
        "image_timing": getattr(obs, "image_timing", None),
    }
    stem.with_suffix(".json").write_text(json.dumps(payload, default=lambda v: array(v).tolist()) + "\n")


def _sensor_coverage(self):
    if getattr(getattr(self, "space", None), "obstacle_map_mode", None) != "physical":
        return None
    capture = getattr(self.voxel_map, "get_sensor_observed_cells", None)
    return capture() if callable(capture) else None


def _record_arrival_coverage(self, before):
    after = _sensor_coverage(self)
    count = None
    if before is not None and after is not None and before.shape == after.shape:
        count = int((after & ~before).sum())
    if before is not None or after is not None:
        self._record_nav_plan_fields(
            new_sensor_cells=count,
            new_sensor_area_m2=None if count is None else count * self.voxel_map.grid_resolution**2,
            observation_outcome="unavailable" if count is None else ("gain" if count else "no_gain"),
        )


def _execute_validated_waypoints(self, waypoints, timeout, *, explore_goal=False, allow_unobserved=False):
    """Use server-owned arrival; recheck physical segments from measured poses."""
    physical = getattr(getattr(self, "space", None), "obstacle_map_mode", None) == "physical"
    segments = [[waypoint] for waypoint in waypoints] if physical else [waypoints]
    for index, segment in enumerate(segments):
        if physical:
            self.planner.reset()
            _, reason, _ = self._filter_unsafe_nav_traj(
                segment, start_xyt=self._current_planning_xyt(), explore_goal=explore_goal,
                **({"allow_unobserved": True} if allow_unobserved else {}),
            )
            if reason:
                self._record_nav_plan_fields(
                    outcome=reason,
                    footprint=dict(getattr(self, "_last_nav_sweep_failure", {}) or {}),
                )
                return False, reason
        ok = self.robot.execute_trajectory(
            segment,
            pos_err_threshold=self.pos_err_threshold,
            rot_err_threshold=self.rot_err_threshold,
            per_waypoint_timeout=timeout,
            final_timeout=max(timeout, 30.0) if index == len(segments) - 1 else timeout,
            blocking=True,
            world_frame=True,
        )
        if ok is False:
            return False, "aborted_waypoint_execution"
        if ok is None:
            return False, "ambiguous_navigation_result"
        if physical:
            from emet.controller.dynamem.look import wait_post_motion_obs

            sequence = getattr(self.robot, "_seq_id", None)
            if not isinstance(sequence, int):
                return False, "navigation_observation_freshness_unavailable"
            wait_post_motion_obs(self.robot, timeout=timeout)
            if self.robot._seq_id <= sequence:
                return False, "stale_navigation_observation"
            before = len(self.voxel_map.observations)
            self.update(full_perception=False)
            if len(self.voxel_map.observations) <= before:
                return False, "navigation_map_update_missing"
    return True, None


def _ground_visible_approach(ground, text, base_pose, distance_range):
    """Confirm a manipulation approach from current RGB-D and base pose."""
    result = ground(text)
    xyz = (result.get("geometry") or {}).get("xyz")
    if not result.get("ok") or not _finite_xyz_traj_target(xyz):
        return None
    xyz = np.asarray(xyz, dtype=float).reshape(-1)[:3]
    delta = xyz[:2] - base_pose[:2]
    distance = np.linalg.norm(delta)
    if distance_range[0] <= distance <= distance_range[1]:
        yaw_error = np.arctan2(delta[1], delta[0]) - base_pose[2]
        if np.cos(yaw_error) >= np.cos(np.deg2rad(30)):
            return xyz
    return None


def execute_action(self, text: str) -> tuple[bool | None, np.ndarray | None]:
    """
    This function is used to navigate the robot give text query.
    It will call the process_text function to get the trajectory for the robot to follow.
    It will then execute the trajectory using the execute_trajectory function.
    If text is empty, it will just explore the environment.

    Args:
        text: The text query for the robot to navigate to / explore.

    Returns:
        The first element is a boolean indicating whether the navigation is finished. If it is None, it means the navigation has some problem.
        The second element is the location of the target object, useful used to tell the robot how to orient itself and prepare pregrasp pose for manipulation.
            If it is None, it means the navigation has some problem.
    """
    from emet.core.navigation_result import NavigationRoute

    if not self._realtime_updates:
        self.robot.look_front()
        self.look_around()
        self.robot.look_front()
        self.robot.switch_to_navigation_mode()

    self.robot.switch_to_navigation_mode()

    start = self._current_planning_xyt()
    distance_range = motion_capabilities(self).get("navigation_approach_distance_m") if text else None
    ground = getattr(self, "ground_current_view", None)
    verify_approach = distance_range and callable(ground)
    if verify_approach and not getattr(self, "query_driven_memory", False):
        xyz = _ground_visible_approach(ground, text, start, distance_range)
        if xyz is not None:
            self._last_nav_plan = {"mode": "navigation", "outcome": "ok", "localize_source": "current_rgbd"}
            self._record_nav_plan_fields(arrival_grounding="grounded", arrival="visible_from_current_pose", path_m=0.0)
            return True, xyz
    # Chunked A* (8 wps) must resume the leftover goal. Mapping used to call
    # execute_action("") once per "explore step", drop leftover, and pick a new
    # frontier — so long kitchen paths never finished and look-at never ran.
    for hop in range(DYNAMEM_NAV_MAX_HOPS):
        route = NavigationRoute.from_value(self.process_text(text, start))
        if not route and text:
            target_plan = dict(getattr(self, "_last_nav_plan", None) or {})
            route = NavigationRoute.from_value(self.process_text("", start))
            fallback = dict(getattr(self, "_last_nav_plan", None) or {})
            footprint = fallback.get("footprint") or {}
            checked_pose = footprint.get("checked_pose")
            floor_blocker_at_start = bool(
                not route
                and footprint.get("reason") == "unobserved_footprint"
                and checked_pose is not None
                and np.allclose(checked_pose[:2], start[:2], atol=1e-3, rtol=0)
                and abs(np.sin((checked_pose[2] - start[2]) / 2)) < 1e-3
            )
            approach_sampling = target_plan.get("approach_sampling") or {}
            outcome = fallback.get("outcome") if route else target_plan.get("outcome")
            if floor_blocker_at_start:
                outcome = "insufficient_floor_coverage"
            self._record_nav_plan_fields(
                approach_sampling=approach_sampling,
                frontier_sampling=fallback.get("approach_sampling", {}),
                prospective_goal=bool(route) or "unvalidated_approach_xyt" in approach_sampling,
                floor_blocker_at_start=floor_blocker_at_start,
                outcome=outcome,
            )
        if not route:
            if hop == 0:
                logger.warning("No plan from process_text; try again.")
                return None, None
            logger.info("execute_action: leftover explore exhausted after %d hop(s)", hop)
            return False, None
        plan_meta = getattr(self, "_last_nav_plan", None) or {}
        announce = plan_meta.get("announce") or "Navigating…"
        if not str(announce).lower().startswith("navigat"):
            announce = f"Navigating… {announce}"
        # Confirm before posture/exec so operators can reject wall-hugging plans.
        res = route.waypoints
        object_xyz = route.target_xyz
        from emet.controller.nav_confirm import confirm_navigation_plan

        if not confirm_navigation_plan(self, res, meta=plan_meta, object_xyz=object_xyz):
            self._record_nav_plan_fields(outcome="user_cancelled", confirmed=False)
            return None, None
        self._record_nav_plan_fields(confirmed=True, outcome="executing")
        self.announce_action(announce)
        n_exec = sum(1 for p in res if np.isfinite(np.asarray(p, dtype=np.float64).reshape(-1)[:2]).all())
        logger.info(
            "Navigation plan OK; executing %d waypoints (localize=%s mode=%s path≈%.2fm chunked=%s hop=%d)",
            n_exec,
            plan_meta.get("localize_source", "?"),
            plan_meta.get("mode", "?"),
            float(plan_meta.get("path_m") or 0.0),
            bool(plan_meta.get("chunked")),
            hop,
        )
        nav_timeout = self._find_phase_nav_timeout()
        wait_obs = getattr(self.robot, "wait_for_obs", None)
        if wait_obs is not None:
            wait_obs(timeout=nav_timeout)
        if self._navigation_origin_xyt() is None:
            logger.warning(
                "navigation_origin_xyt missing from emet_session; sim nav may use wrong frame "
                "(restart sim server and ensure first observation arrived)."
            )
        # process_text ends with robot.say(...); re-sync nav posture + forward gaze before base moves.
        self.robot.move_to_nav_posture()
        self.robot.look_front(blocking=True)
        time.sleep(DYNAMEM_HEAD_SETTLE_S)
        before_motion_coverage = _sensor_coverage(self)
        if route.finished:
            if res:
                exec_ok, failure_reason = _execute_validated_waypoints(
                    self, res, nav_timeout, explore_goal=plan_meta.get("mode") == "exploration"
                )
                if exec_ok is False:
                    self._record_nav_plan_fields(outcome=failure_reason)
                    self._mark_nav_goal_blocked(reason=failure_reason)
                    logger.warning("Navigation aborted during execute_trajectory: %s", failure_reason)
                    return None, None

            self.robot.look_front()
            self.update()
            _record_arrival_coverage(self, before_motion_coverage)
            if text and plan_meta.get("mode") == "exploration":
                self._record_nav_plan_fields(outcome="ok_chunk")
                return False, None
            if verify_approach and not getattr(self, "query_driven_memory", False):
                xyz = _ground_visible_approach(ground, text, self._current_planning_xyt(), distance_range)
                if xyz is None:
                    self._mark_nav_goal_blocked(reason="approach_not_confirmed_at_arrival")
                    return None, None
                self._record_nav_plan_fields(outcome="ok", arrival_grounding="grounded")
                return True, xyz
            self._record_nav_plan_fields(outcome="ok")
            return True, route.target_xyz
        # Chunk: execute, grow the voxel/graph at this pose, resume leftover.
        exec_ok, failure_reason = _execute_validated_waypoints(
            self, res, nav_timeout, explore_goal=plan_meta.get("mode") == "exploration"
        )
        if exec_ok is False:
            self._record_nav_plan_fields(outcome=failure_reason)
            self._mark_nav_goal_blocked(reason=failure_reason)
            logger.warning("Navigation aborted during execute_trajectory: %s", failure_reason)
            return None, None
        self.robot.look_front()
        self.update()
        _record_arrival_coverage(self, before_motion_coverage)
        next_start = self._current_planning_xyt()
        if np.linalg.norm(np.asarray(next_start)[:2] - np.asarray(start)[:2]) < 0.01:
            self._mark_nav_goal_blocked(reason="navigation_no_progress")
            logger.warning("Navigation chunk completed without measured translation; stopping continuation")
            return None, None
        self._record_nav_plan_fields(outcome="ok_chunk")
        start = next_start
    logger.info("execute_action: still chunked after %d hops", DYNAMEM_NAV_MAX_HOPS)
    return False, None


def run_exploration(self):
    """
    Go through exploration when the robot has not received any text query from the user.
    We use the voxel_grid map created by our collector to sample free space, and then use A* planner to get there.
    """

    self.announce_action("Exploring…")
    # "" means the robot has not received any text query from the user and should conduct exploration just to better know the environment
    before = np.asarray(self._current_planning_xyt(), dtype=float).copy()
    physical = getattr(getattr(self, "space", None), "obstacle_map_mode", None) == "physical"
    status, target = self.execute_action("")
    after = np.asarray(self._current_planning_xyt(), dtype=float)
    distance = float(np.linalg.norm(after[:2] - before[:2]))
    progressed = status is not None and distance >= 0.10
    if physical:
        new_cells = (getattr(self, "_last_nav_plan", None) or {}).get("new_sensor_cells")
        # A validated turn can reveal space; driving alone is not evidence of
        # coverage. Failed motion remains a failure even if startup sensing grew
        # the map. Legacy tasks retain their old progress contract for now.
        progressed = status is not None and new_cells is not None and new_cells > 0
        self._record_nav_plan_fields(
            measured_distance_m=distance,
            motion_outcome="failed" if status is None else ("reached" if status else "partial"),
        )
    goal = tuple(float(v) for v in np.asarray(target).reshape(-1)[:2]) if target is not None else None
    self._last_nav_attempt = NavAttemptResult(
        success=progressed,
        finished=bool(status) and progressed,
        dist_m=distance,
        method="exploration",
        note="ok" if progressed else "no_progress",
        goal_xy=goal,
    )
    if status is not None and not progressed:
        if physical:
            from emet.motion.viewpoint_selection import remember_unhelpful_view

            if new_cells == 0:
                remember_unhelpful_view(self)
            self._record_nav_plan_fields(outcome="exploration_no_progress")
        else:
            self._mark_nav_goal_blocked(reason="exploration_no_progress")
    if physical:
        _save_navigation_evidence(self, before, after, source="explore")
    if status is None:
        self.announce_action("Exploring… no valid frontier right now")
        logger.warning("Exploration failed (no valid plan or frontier).")
        return False
    self._maybe_emit_navgrid_ascii(context="explore")
    return progressed


def process_text(self, text, start_pose):
    """
    Process the text query and return the trajectory for the robot to follow.
    """

    from emet.core.navigation_result import NavigationRoute

    logger.debug("process_text: %r", text)

    clear_nav = getattr(self.rerun_visualizer, "clear_nav_plan", None)
    if callable(clear_nav):
        clear_nav()
    else:
        self.rerun_visualizer.clear_identity("world/object")
        self.rerun_visualizer.clear_identity("world/xyt_goal")
        self.rerun_visualizer.clear_identity("world/robot_start_pose")
        self.rerun_visualizer.clear_identity("world/direction")
    self.rerun_visualizer.clear_identity("robot_monologue")
    self.rerun_visualizer.clear_identity("/observation_similar_to_text")
    self._last_nav_plan = None

    debug_text = ""
    mode = "navigation"
    localize_source = ""
    obs = None
    localized_point = None
    waypoints = None

    query_mode = bool(getattr(self, "query_driven_memory", False)) and bool(text)
    query_candidate_handle = None
    if query_mode:
        # Retrieval provides approach candidates only. Never invoke the legacy
        # detector/localize_text acceptance path for query-driven memory.
        target = getattr(self, "_grounded_query_target", None)
        record = self.query_candidates.records.get(target.candidate_id) if target is not None else None
        if record is not None and record.query == " ".join(text.lower().split()) and record.rejected_revision is None:
            localized_point = target.xyz
            query_candidate_handle = record.handle
            localize_source = "query_grounded_approach"
        else:
            localized_point, stats = self.retrieve_query_candidate(text)
        if localized_point is not None and query_candidate_handle is None:
            record = self.propose_query_candidate(text, localized_point, stats)
            if record is None:
                localized_point = None
            else:
                record.target_description = text
                query_candidate_handle = record.handle
                localize_source = "query_candidate"
                debug_text += "## Approaching unverified query candidate; fresh arrival grounding required.\n"

    if not query_mode and text is not None and text != "" and self.space.traj is not None:
        logger.debug("Reusing saved trajectory target: %s", self.space.traj)
        traj_target_point = NavigationRoute.from_value(self.space.traj).target_xyz
        if hasattr(self.encoder, "feature_matching_threshold") and self.voxel_map.verify_point(
            text,
            traj_target_point,
            similarity_threshold=self.encoder.feature_matching_threshold,
        ):
            localized_point = traj_target_point
            localize_source = "saved_traj+verify"
            debug_text += "## Reusing prior plan target (SigLIP neighborhood OK).\n"
        elif hasattr(self.encoder, "feature_matching_threshold") and _finite_xyz_traj_target(traj_target_point):
            # Short queries ("red object") often fail SigLIP neighborhood re-check; still navigate to last grounding.
            localized_point = traj_target_point
            localize_source = "saved_traj"
            debug_text += "## Reusing prior plan target; semantic re-check was not decisive.\n"

    # Mapping / empty-text explore: resume the leftover frontier instead of
    # sampling a new one (leftover was only reused for nonempty object queries).
    continue_saved = False
    if localized_point is None and (text is None or text == "") and self.space.traj is not None:
        traj_target_point = NavigationRoute.from_value(self.space.traj).target_xyz
        if _finite_xyz_traj_target(traj_target_point):
            localized_point = traj_target_point
            localize_source = "saved_traj"
            mode = "exploration"
            continue_saved = True
            debug_text += "## Continuing leftover explore chunk toward prior frontier.\n"

    logger.debug("Target verification done (localized_point=%s)", localized_point is not None)

    if not query_mode and text is not None and text != "" and localized_point is None:
        graph_point = self._localize_point_from_graph_memory(text)
        if graph_point is not None:
            localized_point = graph_point
            localize_source = "graph"
            debug_text += "## Localized target from graph memory.\n"
            mode = "navigation"
            logger.info("Localized %r from graph memory at %s", text, np.asarray(graph_point).reshape(-1)[:3])

    if not query_mode and text is not None and text != "" and localized_point is None:
        det = getattr(self.voxel_map, "detection_model", None)
        if det is not None or self.encoder is not None:
            try:
                (
                    localized_point,
                    loc_debug,
                    obs,
                    pointcloud,
                ) = self.voxel_map.localize_text(text, debug=True, return_debug=True)
                if localized_point is not None:
                    localize_source = "voxel"
                    debug_text += "## Localized target from voxel semantic memory.\n"
                if loc_debug:
                    debug_text += str(loc_debug)
                logger.info("Localized %r from voxel map: %s", text, localized_point is not None)
            except Exception as exc:
                logger.debug("voxel localize_text failed for %r: %s", text, exc)

    # Do Frontier based exploration (optionally biased by the active EQA question).
    if not continue_saved and (text is None or text == "" or localized_point is None):
        debug_text += "## No object localization; falling back to frontier exploration.\n"
        frontier_text = self._exploration_text(text)
        explore_pt = pick_uncovered_explore_target(
            self,
            question=frontier_text or None,
            blocked=getattr(self, "_habitat_blocked_goals", None),
            recent_goals=getattr(self, "_habitat_recent_goals", None),
        )
        if explore_pt is not None:
            localized_point = explore_pt
            localize_source = "frontier_uncovered"
            debug_text += "## Selected blocked-aware explore frontier.\n"
            mode = "exploration"
        else:
            graph_frontier = self._best_frontier_point_from_graph(frontier_text)
            if graph_frontier is not None:
                localized_point = graph_frontier
                localize_source = "frontier_graph"
                debug_text += "## Selected frontier target from graph memory.\n"
                mode = "exploration"
            else:
                localized_point = self.space.sample_frontier(
                    self.planner, start_pose, frontier_text, blocked=getattr(self, "_habitat_blocked_goals", None)
                )
                localize_source = "frontier_space" if localized_point is not None else ""
                mode = "exploration"

    if obs is not None and mode == "navigation":
        obs = self.voxel_map.find_obs_id_for_text(text)
        if obs is not None:
            try:
                idx = int(obs.item()) if hasattr(obs, "item") else int(obs)
                if 0 < idx <= len(self.voxel_map.observations):
                    rgb = self.voxel_map.observations[idx - 1].rgb
                    self.rerun_visualizer.log_custom_2d_image("/observation_similar_to_text", rgb)
            except (TypeError, ValueError, IndexError):
                pass

    if localized_point is None:
        logger.warning("process_text: no localized point for query %r", text)
        return []

    # TODO: Do we really need this line?
    if len(localized_point) == 2:
        localized_point = np.array([localized_point[0], localized_point[1], 0])

    _lp = np.asarray(
        localized_point.detach().cpu().numpy() if isinstance(localized_point, torch.Tensor) else localized_point,
        dtype=np.float64,
    ).reshape(-1)
    ox, oy = float(_lp[0]), float(_lp[1])
    oz = float(_lp[2]) if _lp.size > 2 else 1.5
    if not np.isfinite(oz) or abs(oz) < 1e-9:
        oz = 1.5

    waypoints = None
    n_planned = 0
    res = None
    point = None
    candidate_diagnostics = []
    approach_sampling = {}
    prospective_goal = False

    # Exploration: top-K frontiers → one multi-goal A* (skip sealed / unreachable).
    # Object nav stays single-goal. Leftover chunks keep the same frontier.
    if mode == "exploration" and not continue_saved and isinstance(self.planner, AStar):
        from emet.motion.frontier_goals import collect_explore_frontier_candidates

        frontier_text = self._exploration_text(text)
        cands = collect_explore_frontier_candidates(
            self,
            question=frontier_text or None,
            k=8,
            blocked=getattr(self, "_habitat_blocked_goals", None),
            recent_goals=getattr(self, "_habitat_recent_goals", None),
            seeds=[localized_point],
        )
        object_xys: list[np.ndarray] = []
        nav_goals: list[np.ndarray] = []
        physical_views = getattr(self.space, "obstacle_map_mode", None) == "physical"
        for cand in cands:
            if physical_views:
                # A frontier can be revealed from here without driving to its
                # sampled approach. These are guarded SE(2) goals, not a raw scan.
                # At most two views per each of the eight frontier candidates.
                bearing = np.arctan2(float(cand[1]) - start_pose[1], float(cand[0]) - start_pose[0])
                object_xys.append(np.asarray(cand, dtype=np.float64).reshape(-1))
                nav_goals.append(np.array([*start_pose[:2], bearing]))
            g = self.space.sample_navigation(
                start_pose,
                self.planner,
                cand,
                mode="exploration",
                blocked=getattr(self, "_habitat_blocked_goals", None),
            )
            if g is None:
                continue
            object_xys.append(np.asarray(cand, dtype=np.float64).reshape(-1))
            nav_goals.append(np.asarray(g, dtype=np.float64).reshape(-1))

        if nav_goals and (len(nav_goals) >= 2 or physical_views):
            evaluator = None
            if physical_views:
                from emet.motion.viewpoint_selection import make_frontier_evaluator

                evaluator = make_frontier_evaluator(self, start_pose, nav_goals, candidate_diagnostics)
            res = self.planner.plan(start_pose, nav_goals[0], goals=nav_goals, candidate_evaluator=evaluator)
            gi = getattr(res, "goal_index", None) if res is not None else None
            if res is not None and res.success and gi is not None and 0 <= int(gi) < len(nav_goals):
                gi_i = int(gi)
                point = nav_goals[gi_i]
                localized_point = object_xys[gi_i]
                _lp = np.asarray(localized_point, dtype=np.float64).reshape(-1)
                ox, oy = float(_lp[0]), float(_lp[1])
                oz = float(_lp[2]) if _lp.size > 2 else 1.5
                if not np.isfinite(oz) or abs(oz) < 1e-9:
                    oz = 1.5
                localize_source = f"{localize_source or 'frontier'}_multi_goal"
                logger.info(
                    "Multi-goal explore: %d candidates, chose index=%d xy=(%.2f, %.2f)",
                    len(nav_goals),
                    gi_i,
                    ox,
                    oy,
                )
            elif res is not None and not res.success:
                logger.warning("Multi-goal explore plan failed: %s", res.reason)
                if physical_views:
                    failure = next((d for d in candidate_diagnostics if d.get("footprint")), {})
                    self._last_nav_plan = {
                        "mode": mode,
                        "localize_source": "frontier_view_selection",
                        "outcome": failure.get("reason", "no_useful_executable_view"),
                        "footprint": failure.get("footprint", {}),
                        "view_candidates": candidate_diagnostics,
                    }
                    return []
                res = None
        elif len(nav_goals) == 1:
            point = nav_goals[0]
            localized_point = object_xys[0]
            _lp = np.asarray(localized_point, dtype=np.float64).reshape(-1)
            ox, oy = float(_lp[0]), float(_lp[1])
            res = self.planner.plan(start_pose, point)

    if point is None and res is None:
        # Query arrival has an actual RGB-D visibility gate; legacy callers keep
        # their existing planar heuristic until they adopt that contract.
        distance_range = motion_capabilities(self).get("navigation_approach_distance_m") if mode == "navigation" else None
        visual_approach = distance_range and callable(getattr(self, "ground_current_view", None))
        visibility = {"require_planar_visibility": False} if mode == "navigation" and (query_mode or visual_approach) else {}
        if distance_range:
            visibility["distance_range"] = distance_range
        point = self.space.sample_navigation(
            start_pose,
            self.planner,
            localized_point,
            mode=mode,
            blocked=getattr(self, "_habitat_blocked_goals", None) if mode == "exploration" else None,
            **visibility,
        )

    if mode == "navigation" and point is None and res is None:
        approach_sampling = dict(getattr(self.space, "last_target_sampling", {}) or {})
        # A raised object can be visible above a surface marked occupied in
        # the floor map. Try a reachable viewpoint and check fresh RGB-D there.
        if text and (
            approach_sampling.get("status") == "insufficient_floor_coverage"
            or (approach_sampling.get("rejected") or {}).get("visibility", 0)
        ):
            view = self.space.sample_navigation(
                start_pose, self.planner, localized_point,
                mode="exploration", require_planar_visibility=False,
            )
            if view is None and approach_sampling.get("status") == "insufficient_floor_coverage":
                view = self.space.sample_navigation(
                    start_pose, self.planner, localized_point,
                    mode="exploration", require_planar_visibility=False, retain_heading=True,
                )
            if view is not None:
                delta = np.asarray(view) - np.asarray(start_pose)[:3]
                yaw_change = abs(np.arctan2(np.sin(delta[2]), np.cos(delta[2])))
                if np.linalg.norm(delta[:2]) >= 0.05 or yaw_change >= 0.15:
                    point = view
                    prospective_goal = True
                    mode = "exploration"
    elif point is None and res is None:
        approach_sampling = dict(getattr(self.space, "last_target_sampling", {}) or {})

    logger.info(
        "Nav endpoint sample: localize=%s target_xy=(%.2f, %.2f) base_goal=%s",
        localize_source or "?",
        ox,
        oy,
        None if point is None else np.asarray(point).reshape(-1)[:3],
    )

    if res is None:
        if point is None:
            logger.warning(f"No navigation endpoint sampled. Sampling evidence={approach_sampling}")
            self._record_nav_plan_fields(
                mode=mode, localize_source=localize_source,
                outcome=approach_sampling.get("status", "no_navigation_endpoint"),
                approach_sampling=approach_sampling,
            )
        else:
            res = self.planner.plan(start_pose, point)

    if res is not None and res.success:
        waypoints = [pt.state for pt in res.trajectory]
        n_planned = len(waypoints)
    elif res is not None:
        waypoints = None
        self._record_nav_plan_fields(
            mode=mode, localize_source=localize_source,
            outcome=getattr(res, "reason", None) or "no_navigation_route",
            approach_sampling=approach_sampling, prospective_goal=prospective_goal,
        )
        logger.warning("Planner failure: %s", res.reason)

    # If we are navigating to some object of interest, send (x, y, z) of
    # the object so that we can make sure the robot looks at the object after navigation
    traj = []
    chunked = False
    full_traj_for_viz = None
    if waypoints is not None:
        finished = len(waypoints) <= DYNAMEM_NAV_CHUNK_WPS
        chunked = not finished
        full_traj_for_viz = self.planner.clean_path_for_xy(
            list(waypoints), start_yaw=float(start_pose[2]) if len(start_pose) > 2 else 0.0
        )
        if finished:
            self.space.traj = None
        else:
            self.space.traj = NavigationRoute(waypoints[DYNAMEM_NAV_CHUNK_WPS:], localized_point, True)
        if not finished:
            waypoints = waypoints[:DYNAMEM_NAV_CHUNK_WPS]
        traj = self.planner.clean_path_for_xy(waypoints, start_yaw=float(start_pose[2]) if len(start_pose) > 2 else 0.0)
        traj, reject_reason, min_clr = self._filter_unsafe_nav_traj(
            traj,
            start_xyt=start_pose,
            explore_goal=(mode == "exploration"),
        )
        if reject_reason is not None or not traj:
            self.space.traj = None
            logger.warning(
                "Nav plan rejected after safety filter: %s (min_clearance=%s)",
                reject_reason,
                min_clr,
            )
            self._last_nav_plan = {
                "mode": mode,
                "localize_source": localize_source,
                "n_planned": n_planned,
                "chunked": chunked,
                "path_m": 0.0,
                "min_clearance_m": min_clr,
                "outcome": reject_reason or "rejected_low_clearance",
                "announce": f"Plan rejected ({reject_reason or 'unsafe'})",
                "traj": [],
                "approach_sampling": approach_sampling,
                "prospective_goal": prospective_goal,
            }
            if reject_reason and reject_reason.startswith("rejected_swept_footprint:"):
                self._last_nav_plan["footprint"] = dict(getattr(self, "_last_nav_sweep_failure", {}) or {})
            return []
        logger.info(
            "Planned trajectory: %d exec / %d planned waypoints (finished_chunk=%s min_clearance=%.3f)",
            len([p for p in traj if np.isfinite(np.asarray(p, dtype=np.float64).reshape(-1)[:2]).all()]),
            n_planned,
            finished,
            float(min_clr) if min_clr is not None else float("nan"),
        )

    # Talk about what you are doing, as the robot.
    if self.robot is not None:
        if text is not None and text != "":
            self.robot.say("I am looking for a " + text + ".")
        else:
            self.robot.say("I am exploring the environment.")

    if text is not None and text != "":
        debug_text = "### The goal is to navigate to " + text + ".\n" + debug_text
    else:
        debug_text = "### I have not received any text query from human user.\n ### So, I plan to explore the environment with Frontier-based exploration.\n"
    debug_text += (
        f"\n### Plan: mode=`{mode}` localize=`{localize_source or 'n/a'}` planned_wps={n_planned} chunked={chunked}\n"
    )
    debug_text = "# Robot's monologue: \n" + debug_text
    self._rerun_monologue_base = debug_text
    self._rerun_refresh_monologue_panel()

    log_plan = getattr(self.rerun_visualizer, "log_nav_plan", None)
    if callable(log_plan) and traj:
        self._last_nav_plan = log_plan(
            traj,
            full_traj=full_traj_for_viz,
            start_xyt=start_pose,
            goal_xyt=point,
            object_xyz=[ox, oy, oz],
            mode=mode,
            localize_source=localize_source,
            query=text or "",
            n_planned=n_planned or None,
            chunked=chunked,
        )
        # Attach clearance / safety fields for agent tools.
        try:
            clr = self.planner.clearance_at_xy(start_pose[:2])
            self._record_nav_plan_fields(
                # The safety filter excludes the trailing object-XYZ marker.
                # It is not a base waypoint (and can be inside an obstacle).
                min_clearance_m=min_clr,
                base_clearance_m=float(clr),
                min_clearance_required_m=float(getattr(self, "_min_clearance_m", 0.0)),
                traj=list(traj),
            )
        except Exception:
            pass
    elif traj:
        # NullVisualizer / older stubs: keep minimal legacy arrows.
        origins = []
        vectors = []
        for idx in range(len(traj) - 1):
            a = np.asarray(traj[idx], dtype=np.float64).reshape(-1)
            b = np.asarray(traj[idx + 1], dtype=np.float64).reshape(-1)
            if a.size < 2 or b.size < 2 or not np.isfinite(a[:2]).all() or not np.isfinite(b[:2]).all():
                continue
            origins.append([float(a[0]), float(a[1]), 1.5])
            vectors.append([float(b[0] - a[0]), float(b[1] - a[1]), 0.0])
        if origins:
            self.rerun_visualizer.log_arrow3D("world/direction", origins, vectors, torch.Tensor([0, 1, 0]), 0.1)
        self._last_nav_plan = {
            "mode": mode,
            "localize_source": localize_source,
            "n_planned": n_planned,
            "chunked": chunked,
            "path_m": 0.0,
            "min_clearance_m": min_clr,
            "min_clearance_required_m": float(getattr(self, "_min_clearance_m", 0.0)),
            "announce": f"Navigating via {localize_source or mode}: {n_planned} wps",
            "traj": list(traj),
        }

    if traj:
        # Planner provenance must not depend on whether a visualizer returns
        # metadata (NullVisualizer deliberately returns None).
        resolved_goal = getattr(res, "resolved_goal", None)
        self._record_nav_plan_fields(
            mode=mode,
            localize_source=localize_source,
            goal_xyt=list(resolved_goal) if resolved_goal is not None else list(point),
            requested_goal_xyt=list(point),
            goal_resolution=getattr(res, "goal_resolution", None),
            object_xyz=[ox, oy, oz],
            query_candidate_handle=query_candidate_handle,
            view_candidates=candidate_diagnostics,
            approach_sampling=approach_sampling,
            prospective_goal=prospective_goal,
            traj=list(traj),
        )
    return NavigationRoute(traj, localized_point, bool(traj) and not chunked)


def navigate(self, text, max_step=10):
    """
    The robot calls this function to navigate to the object.
    It will call execute_action function until it is ready for manipulation
    """
    self.maybe_save_rerun_recording()
    finished = False
    step = 0
    end_point = None
    floor_recovery = None
    while not finished and step < max_step:
        logger.debug("navigate step %s/%s", step, max_step)
        step += 1
        finished, end_point = self.execute_action(text)
        if finished is None:
            plan = getattr(self, "_last_nav_plan", None) or {}
            if floor_recovery is None and plan.get("floor_blocker_at_start"):
                from emet.controller.dynamem.blind_spawn import recover_blind_spawn

                floor_recovery = recover_blind_spawn(self)
                if floor_recovery["ok"]:
                    continue
                self._last_nav_plan = plan
            logger.warning("Navigation failed (blocked or no progress).")
            break
    if floor_recovery is not None:
        motion = (floor_recovery.get("motion") or {}).get("data") or {}
        self._record_nav_plan_fields(
            floor_recovery={
                "status": floor_recovery.get("status"),
                "views_captured": len(floor_recovery.get("views") or ()),
                "allowed_unobserved_floor": floor_recovery.get("allowed_unobserved_floor", False),
                "measured_body_delta_xyt": motion.get("measured_body_delta_xyt"),
                "candidate_rejections": [
                    {k: candidate[k] for k in ("action", "value", "reason")}
                    for candidate in floor_recovery.get("base_candidates", ())
                    if candidate["reason"] is not None
                ],
            }
        )
    # An intermediate exploration endpoint is not a localized target. Budget
    # exhaustion must not let callers proceed to manipulation with that point.
    return end_point if finished is True else None
