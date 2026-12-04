# Copyright (c) Chris Paxton 2026
#
# Licensed under the Apache License, Version 2.0 (see LICENSE in the repository root).
"""Head sweep, look-around, rotate-in-place, and relative base motion."""

from __future__ import annotations

import os
import time
from uuid import uuid4

import numpy as np

from emet.controller.dynamem.constants import (
    DYNAMEM_HEAD_ARRIVAL_TOL_RAD,
    DYNAMEM_HEAD_SETTLE_S,
    DYNAMEM_HEAD_SWEEP_FRAME_SETTLE_S,
    DYNAMEM_HEAD_SWEEP_MAX_WAIT_S,
    DYNAMEM_HEAD_SWEEP_MIN_MOVE_S,
    DYNAMEM_HEAD_SWEEP_PAN_TOL_RAD,
    DYNAMEM_HEAD_SWEEP_POS_DELTA_TOL,
    DYNAMEM_HEAD_SWEEP_SPEED_TOL,
    DYNAMEM_HEAD_SWEEP_STOPPED_HOLD_S,
    DYNAMEM_POST_MOTION_OBS_WAIT_S,
    default_table_mapping_relative_yaws,
)
from emet.controller.zmq_client import StretchZmqClient
from emet.motion import constants as motion_constants
from emet.utils.logger import Logger
from emet.visualization.null_visualizer import visualizer_is_enabled

logger = Logger(__name__)


def _mounted_floor_capture(robot):
    method = getattr(robot, "get_stationary_floor_view", None)
    getter = getattr(robot, "get_emet_session", None)
    session = getter() if callable(getter) else None
    caps = session.get("capabilities") if isinstance(session, dict) else None
    return method if callable(method) and isinstance(caps, dict) and caps.get("stationary_floor_views") else None


def supports_floor_observation(agent) -> bool:
    """Advertise the shared tool only for adapters with its measured-view contract."""
    robot = getattr(agent, "robot", None)
    if _mounted_floor_capture(robot) is not None:
        return True
    spec = getattr(robot, "_spec", None)
    if spec is not None and getattr(spec, "look_joint_names", None) is None:
        return False
    return isinstance(getattr(robot, "_seq_id", None), int) and all(
        callable(getattr(robot, name, None)) for name in ("head_to", "get_pan_tilt", "get_observation")
    )


def _rejected_footprint_status(agent, pose):
    """Recheck a fixed rejected pose, not a route or motion authorization."""
    space = getattr(agent, "space", None)
    if pose is None or not callable(getattr(space, "is_valid", None)):
        return None
    pose = np.asarray(pose, dtype=float)
    if pose.shape != (3,) or not np.isfinite(pose).all():
        return None
    valid = bool(space.is_valid(pose))
    detail = getattr(space, "last_validity", {}) or {}
    return {
        "pose_valid": valid,
        "reason": detail.get("reason", "unknown"),
        "unknown_cells": detail.get("unknown_footprint_cells", 0 if valid else None),
    }


def floor_head_bounds(robot):
    """Use advertised head limits; retain legacy bounds when unavailable.

    Joint reachability does not certify collision clearance. Fresh captures and
    map validation still decide whether inspection made navigation possible.
    """
    from emet.robots.head_capability import HeadCapability

    getter = getattr(robot, "get_head_capability", None)
    capability = getter() if callable(getter) else None
    if not isinstance(capability, HeadCapability):
        return (-1.0, 1.0), (-1.4, -0.7)
    pan = (max(-1.0, capability.pan[0]), min(1.0, capability.pan[1]))
    tilt = (capability.tilt[0], min(-0.7, capability.tilt[1]))
    if not np.isfinite([*pan, *tilt]).all() or pan[0] > pan[1] or tilt[0] > tilt[1]:
        return None
    return pan, tilt


def _observe_mounted_floor(agent, capture, max_observations, *, camera_name=None, checked_pose=None):
    from emet.memory.graph_eqa.agentic.views import CapturedView, target_in_view

    if type(max_observations) is not int or not 1 <= max_observations <= 2:
        return {"ok": False, "status": "invalid_floor_observation_budget"}
    plan = getattr(agent, "_last_nav_plan", None) or {}
    pose = plan.get("footprint", {}).get("checked_pose")
    if pose is None:
        pose = plan.get("approach_sampling", {}).get("unvalidated_approach_xyt")
    if checked_pose is not None:
        pose = checked_pose
    before = _rejected_footprint_status(agent, pose)
    if before is None:
        return {"ok": False, "status": "missing_rejected_footprint"}
    after = before
    views = []
    if before["reason"] == "unobserved_footprint":
        initial = _relative_motion_start(agent)
        latest = capture()
        stamp = latest[1] if latest else -float("inf")
        deadline = time.monotonic() + 3.0
        while initial is not None and len(views) < max_observations and time.monotonic() < deadline:
            frame = capture()
            if frame is None or frame[1] <= stamp:
                time.sleep(0.05)
                continue
            camera, stamp, obs = frame
            if camera_name is not None and camera != camera_name:
                continue
            if obs.depth is None or obs.camera_K is None or obs.camera_pose is None:
                continue
            current = _relative_motion_start(agent)
            measured = np.r_[obs.gps, obs.compass]
            if current is None or measured.shape != (3,) or not np.isfinite(measured).all():
                break
            stable = True
            for sample in (current, measured):
                delta = sample - initial
                stable &= np.linalg.norm(delta[:2]) <= 0.02 and abs(np.arctan2(np.sin(delta[2]), np.cos(delta[2]))) <= 0.03
            if not stable:
                return {"ok": False, "status": "stationary_capture_base_moved", "views": views}
            detail = agent.space.last_validity
            if detail.get("unknown_cell_offsets_frame") != "world_xy_from_checked_pose":
                break
            view = CapturedView(0, 0, obs.rgb, obs.camera_pose, obs.camera_K)
            offsets = detail.get("unknown_cell_offsets_m", [])
            if not any(target_in_view(view, [pose[0] + dx, pose[1] + dy, 0.0]).get("target_in_frame")
                       for dx, dy in offsets):
                continue
            agent.update(full_perception=False, observation=obs)
            after = _rejected_footprint_status(agent, pose)
            views.append({"camera": camera, "image_sim_time": stamp})
            if after is None or after["reason"] != "unobserved_footprint":
                break

    status = "floor_target_unobservable"
    if after and after["pose_valid"]:
        status = "checked_pose_valid_replan_required"
    elif after and after["reason"] in {"occupied_footprint", "obstacle"}:
        status = "checked_pose_still_occupied"
    if views and after and after["reason"] == "unobserved_footprint":
        old_count, new_count = before["unknown_cells"], after["unknown_cells"]
        status = (
            "unknown_footprint_reduced"
            if isinstance(old_count, int) and isinstance(new_count, int) and new_count < old_count
            else "unknown_footprint_not_reduced"
        )
    return {
        "ok": bool(views or (after and after["pose_valid"])), "status": status,
        "observation": {
            "checked_pose": pose, "footprint_before": before, "footprint_after": after,
            "views": views, "replan_required": True,
        },
    }


def observe_blocked_floor(agent, *, max_observations: int = 2) -> dict:
    """At most two bounded head captures aimed at one currently unknown cell.

    The navigation grid uses a Z=0 floor reference. Projection is an aiming
    hypothesis only: it never marks the cell free or certifies a route.
    """
    from emet.memory.graph_eqa.agentic.views import CapturedView, target_in_view

    mounted_capture = _mounted_floor_capture(agent.robot)
    if mounted_capture is not None:
        return _observe_mounted_floor(agent, mounted_capture, max_observations)
    if not supports_floor_observation(agent):
        return {"ok": False, "status": "unsupported_head_observation"}
    bounds = floor_head_bounds(agent.robot)
    if bounds is None:
        return {"ok": False, "status": "floor_gaze_unavailable"}
    plan = getattr(agent, "_last_nav_plan", None) or {}
    pose = plan.get("footprint", {}).get("checked_pose")
    if pose is None:
        pose = plan.get("approach_sampling", {}).get("unvalidated_approach_xyt")
    checked = _rejected_footprint_status(agent, pose)
    if checked is None:
        return {"ok": False, "status": "missing_rejected_footprint"}
    if checked["pose_valid"]:
        return {
            "ok": True,
            "status": "checked_pose_valid_replan_required",
            "observation": {
                "checked_pose": pose,
                "footprint_before": checked,
                "footprint_after": checked,
                "replan_required": True,
            },
            "note": "No new capture needed. Replan; route is not certified.",
        }
    detail = agent.space.last_validity
    offsets = detail.get("unknown_cell_offsets_m", [])
    if detail.get("reason") != "unobserved_footprint" or not offsets:
        return {"ok": False, "status": "no_unknown_floor_target"}
    if detail.get("unknown_cell_offsets_frame") != "world_xy_from_checked_pose":
        return {"ok": False, "status": "unsupported_floor_target_frame"}
    target = [pose[0] + offsets[0][0], pose[1] + offsets[0][1], 0.0]
    if not np.isfinite(target).all():
        return {"ok": False, "status": "invalid_floor_target"}
    attempts = []
    result = {"ok": False, "status": "floor_target_unobservable"}
    if isinstance(max_observations, bool) or not isinstance(max_observations, int) or not 1 <= max_observations <= 2:
        return {"ok": False, "status": "invalid_floor_observation_budget"}
    for _ in range(max_observations):
        obs = agent.robot.get_observation()
        if obs is None or obs.rgb is None:
            break
        view = CapturedView(0, 0, obs.rgb, obs.camera_pose, obs.camera_K)
        projection = target_in_view(view, target)
        if projection["status"] in {"missing_geometry", "behind_camera"}:
            attempts.append(projection)
            break
        x, y, z = projection["target_camera_xyz"]
        try:
            pan, tilt = agent.robot.get_pan_tilt()
        except (ConnectionError, TimeoutError, RuntimeError) as exc:
            return {"ok": False, "status": "head_observation_failed", "reason": str(exc)}
        pan = float(np.clip(pan + np.arctan2(-x, z), *bounds[0]))
        tilt = float(np.clip(tilt + np.arctan2(-y, np.hypot(x, z)), *bounds[1]))
        result = observe_floor(agent, pan_rad=pan, tilt_rad=tilt)
        if not result.get("ok"):
            break
        obs = agent.robot.get_observation()
        if obs is None or obs.rgb is None:
            result["ok"] = False
            result["status"] = "floor_target_projection_unavailable"
            break
        view = CapturedView(0, 0, obs.rgb, obs.camera_pose, obs.camera_K)
        after = target_in_view(view, target)
        depth = getattr(obs, "depth", None)
        if after.get("target_in_frame") and depth is not None:
            u, v = after["target_pixel_xy"]
            sample = float(depth[int(v), int(u)])
            after["measured_depth_m"] = sample if np.isfinite(sample) and sample > 0 else None
            # A nearer return may be an occluder; the assumed floor height can
            # also be wrong. Expose the measurement, not a free-space claim.
            after["reference_optical_depth_m"] = float(after["target_camera_xyz"][2])
        attempts.append({"requested_pan_tilt": [pan, tilt], "before": projection, "after": after})
        if result.get("observation", {}).get("footprint_after", {}).get("pose_valid"):
            break
        if after.get("target_in_frame"):
            # Seeing one target is not completion: re-aim at the next measured
            # map hole within this same bounded observation budget.
            detail = agent.space.last_validity
            offsets = detail.get("unknown_cell_offsets_m", [])
            if detail.get("reason") != "unobserved_footprint" or not offsets:
                break
            next_target = [pose[0] + offsets[0][0], pose[1] + offsets[0][1], 0.0]
            if not np.isfinite(next_target).all() or np.allclose(next_target, target):
                break  # No mapped progress on this cell; do not repeat blindly.
            target = next_target
    result.setdefault("observation", {})["targeted_floor"] = {
        "target_world_xyz": target,
        "floor_height_source": "navigation_zero_height_reference_not_measured_free_space",
        "attempts": attempts,
    }
    result["note"] = (
        result.get("note", "") + " Target projection is not clearance. If the footprint remains invalid, "
        "choose another already-safe viewing pose or stop; do not repeat the same unhelpful view."
    )
    return result


def inspect_floor(agent, **options):
    """Agent-facing inspection: retain floor evidence, then restore task gaze."""
    robot = getattr(agent, "robot", None)
    getter = getattr(robot, "get_pan_tilt", None)
    if not callable(getter) or (options.get("target_blocker") and _mounted_floor_capture(robot) is not None):
        return observe_floor(agent, **options)
    out = {"ok": False}
    try:
        previous = np.asarray(getter(), dtype=float)
        if previous.shape != (2,) or not np.isfinite(previous).all():
            return {"ok": False, "status": "head_pose_unconfirmed"}
        get_base = getattr(robot, "get_base_pose", None)
        if not callable(get_base):
            return observe_floor(agent, **options)
        base_before = np.asarray(get_base(), dtype=float).copy()
        out = observe_floor(agent, **options)
        current = np.asarray(getter(), dtype=float)
        if np.allclose(current, previous, atol=DYNAMEM_HEAD_ARRIVAL_TOL_RAD):
            return out
        moved = robot.head_to(*previous, blocking=True)
        if moved is False:
            raise RuntimeError("head restoration rejected")
        deadline = time.monotonic() + 5.0
        while True:
            measured = np.asarray(getter(), dtype=float)
            if (
                measured.shape == (2,)
                and np.isfinite(measured).all()
                and np.max(abs(measured - previous)) <= DYNAMEM_HEAD_ARRIVAL_TOL_RAD
            ):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("head restoration unconfirmed")
            time.sleep(0.05)
        sequence = robot._seq_id
        wait_post_motion_obs(robot, timeout=5.0)
        if robot._seq_id <= sequence:
            raise RuntimeError("restored task view is stale")
        from .relative_motion import relative_motion_progress

        _, stationary = relative_motion_progress(
            base_before,
            get_base(),
            "move_forward",
            0.0,
            float(getattr(agent, "pos_err_threshold", 0.02)),
            float(getattr(agent, "rot_err_threshold", 0.03)),
        )
        if not stationary:
            raise RuntimeError("base moved during task-view restoration")
        before = len(agent.voxel_map.observations)
        agent.update(full_perception=True)
        if len(agent.voxel_map.observations) <= before:
            raise RuntimeError("restored task view was not captured")
        out["task_view"] = {
            "restored": True,
            "measured_pan_tilt_rad": measured.tolist(),
            "observation_count": len(agent.voxel_map.observations),
        }
        return out
    except (ConnectionError, TimeoutError, RuntimeError, ValueError, TypeError) as exc:
        out.update(ok=False, status="task_view_unavailable", task_view={"restored": False, "reason": str(exc)})
        return out


def observe_floor(
    agent, pan_rad: float | None = None, tilt_rad: float = -1.0, target_blocker: bool = False, max_observations: int = 2
) -> dict:
    """Fail closed on bridge/sensor failures; never turn disconnects into arrival."""
    try:
        return _observe_floor(
            agent, pan_rad=pan_rad, tilt_rad=tilt_rad, target_blocker=target_blocker, max_observations=max_observations
        )
    except (ConnectionError, TimeoutError, RuntimeError, ValueError) as exc:
        return {"ok": False, "status": "head_observation_failed", "reason": str(exc)}


def _observe_floor(
    agent, pan_rad: float | None = None, tilt_rad: float = -1.0, target_blocker: bool = False, max_observations: int = 2
) -> dict:
    """Stationary head-only observation; never interpret unknown floor as free.

    Reject adapters without measured head pose and a fresh-frame sequence. A
    successful capture updates the map, but does not guarantee a safe approach.
    """
    if target_blocker:
        return observe_blocked_floor(agent, max_observations=max_observations)
    bounds = floor_head_bounds(getattr(agent, "robot", None))
    if bounds is None:
        return {"ok": False, "status": "floor_gaze_unavailable"}
    from .head_observation import capture_head_view

    receipt, obs = capture_head_view(agent, pan_rad=pan_rad, tilt_rad=tilt_rad, bounds=bounds, require_depth=True)
    if not receipt["ok"]:
        return receipt
    robot = agent.robot
    detail = receipt["observation"]
    measured = np.asarray(detail["measured_head_pan_tilt_rad"])
    base_before = np.asarray(detail["base_before_xyt"])
    base_after = np.asarray(detail["base_after_xyt"])
    before = len(agent.voxel_map.observations)
    plan = getattr(agent, "_last_nav_plan", None) or {}
    checked_pose = plan.get("footprint", {}).get("checked_pose")
    footprint_before = _rejected_footprint_status(agent, checked_pose)
    obstacles_before, explored_before = agent.voxel_map.get_2d_map()
    agent.update(full_perception=True)
    if len(agent.voxel_map.observations) <= before:
        return {"ok": False, "status": "map_update_missing"}
    obstacles_after, explored_after = agent.voxel_map.get_2d_map()
    observed_delta = int(explored_after.sum()) - int(explored_before.sum())
    footprint_after = _rejected_footprint_status(agent, checked_pose)
    # Capture success and recovery success are different contracts. Map growth
    # elsewhere must not look like progress on this particular rejected pose.
    recovery_status = "not_evaluated"
    if footprint_before is not None and footprint_after is not None:
        if footprint_after["pose_valid"]:
            recovery_status = "checked_pose_valid_replan_required"
        elif footprint_after["reason"] != "unobserved_footprint":
            recovery_status = "checked_pose_still_invalid"
        else:
            old_count = footprint_before["unknown_cells"]
            new_count = footprint_after["unknown_cells"]
            recovery_status = (
                "unknown_footprint_reduced"
                if isinstance(old_count, int) and isinstance(new_count, int) and new_count < old_count
                else "unknown_footprint_not_reduced"
            )
    # Keep the exact captured view and map changes for offline inspection.
    # A larger observed map is not proof of clearance or successful navigation.
    evidence_dir = os.environ.get("EMET_EQA_EPISODE_DIR")
    if evidence_dir:
        from pathlib import Path

        from PIL import Image

        directory = Path(evidence_dir) / "navigation"
        directory.mkdir(parents=True, exist_ok=True)
        stem = directory / f"floor_observation_{time.time_ns()}"
        Image.fromarray(np.asarray(obs.rgb, dtype=np.uint8)).save(stem.with_suffix(".png"))
        np.savez_compressed(
            stem.with_suffix(".npz"),
            depth=obs.depth,
            camera_K=obs.camera_K,
            camera_pose=obs.camera_pose,
            head_pan_tilt=measured,
            base_pose=agent._planning_base_xyt(robot.get_base_pose()),
            obstacles_before=obstacles_before.cpu().numpy(),
            explored_before=explored_before.cpu().numpy(),
            obstacles_after=obstacles_after.cpu().numpy(),
            explored_after=explored_after.cpu().numpy(),
        )
    return {
        "ok": True,
        "status": "floor_observed",
        "observation": {
            "base_before_xyt": base_before.tolist(),
            "base_after_xyt": base_after.tolist(),
            "head_inspection_bounds_rad": {"pan": list(bounds[0]), "tilt": list(bounds[1])},
            "measured_head_pan_tilt_rad": measured.tolist(),
            "observed_cell_change": observed_delta,
            "checked_pose": checked_pose,
            "footprint_before": footprint_before,
            "footprint_after": footprint_after,
            "recovery_status": recovery_status,
            "replan_required": True,
        },
        "note": (
            f"Fresh downward RGB-D added to map; base stationary; observed-cell change={observed_delta}. "
            "Compare footprint_before/after: map growth elsewhere does not resolve the rejection. "
            "If unknown cells remain, choose a different bounded pan/tilt or stop; do not repeat an unhelpful view. "
            "Replan before movement even if this checked pose becomes valid; the route is not certified."
        ),
    }


def wait_post_motion_obs(robot, timeout: float) -> None:
    """Wait for a camera frame newer than the one cached at end of motion.

    ZMQ ``CONFLATE`` keeps the last full-obs. ``wait_for_obs`` only checks that
    ``_obs`` is not None, so after a blocking yaw it returns immediately with
    the previous heading. Stretch has no ``wait_for_obs``; both clients expose
    ``_seq_id`` from the recv thread — wait until that increments.
    """
    fresh_capture = getattr(robot, "wait_for_fresh_observation", None)
    if callable(fresh_capture):
        fresh_capture(timeout=timeout)
        return
    if hasattr(robot, "wait_for_obs"):
        robot.wait_for_obs(timeout=timeout)
    prev = getattr(robot, "_seq_id", None)
    if not isinstance(prev, int):
        time.sleep(DYNAMEM_HEAD_SETTLE_S)
        return
    deadline = time.monotonic() + min(DYNAMEM_POST_MOTION_OBS_WAIT_S, max(0.2, float(timeout)))
    while time.monotonic() < deadline:
        cur = getattr(robot, "_seq_id", prev)
        if isinstance(cur, int) and cur > prev:
            time.sleep(DYNAMEM_HEAD_SETTLE_S)
            return
        time.sleep(0.05)
    logger.warning(f"no fresh observation after motion (seq still {prev})")
    time.sleep(DYNAMEM_HEAD_SETTLE_S)


def _env_flag_on(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def look_around_should_sweep(robot: object, parameters: object | None = None) -> bool:
    """Whether ``look_around`` should pan the head.

    Env wins: ``EMET_FORCE_HEAD_SWEEP=1`` / ``EMET_SKIP_HEAD_SWEEP=1``. Else the
    mapping key ``look_around_head_sweep`` from the unified robot overlay
    (``robots.<id>`` in ``configs/emet/default.yaml``). Default YAML sets this
    false for Stretch as well as rby1 (hardware 4-pan is opt-in). If the key is
    missing, Stretch pans (narrow Realsense) and other robots do not.
    """
    if _env_flag_on("EMET_FORCE_HEAD_SWEEP"):
        return True
    if _env_flag_on("EMET_SKIP_HEAD_SWEEP"):
        return False
    raw = None
    if parameters is not None:
        getter = getattr(parameters, "get", None)
        if callable(getter):
            raw = getter("look_around_head_sweep")
        elif isinstance(parameters, dict):
            raw = parameters.get("look_around_head_sweep")
    if raw is not None:
        if isinstance(raw, str):
            return raw.strip().lower() in {"1", "true", "yes", "on"}
        return bool(raw)
    return isinstance(robot, StretchZmqClient)


def _head_to_sweep(self, pan: float, tilt: float) -> None:
    """Move head for a look-around pan; return once close enough or briefly settled.

    Real Stretch head Dynamixels are fast; soft-wait is only to avoid blocking on joint
    tolerance. Sim MJCF head gains were raised (was kp=10 crawl) so pans should be snappy.
    """
    head_to = getattr(self.robot, "head_to", None)
    if not callable(head_to):
        return
    # Non-blocking; reliable=False avoids extra resends while we soft-wait.
    head_to(float(pan), float(tilt), blocking=False, reliable=False)
    get_pan_tilt = getattr(self.robot, "get_pan_tilt", None)
    if not callable(get_pan_tilt):
        time.sleep(DYNAMEM_HEAD_SWEEP_MAX_WAIT_S * 0.5)
        return

    t0 = time.monotonic()
    stopped_since: float | None = None
    last_pan: float | None = None
    last_tilt: float | None = None
    last_time: float | None = None
    while time.monotonic() - t0 < DYNAMEM_HEAD_SWEEP_MAX_WAIT_S:
        try:
            measured = np.asarray(get_pan_tilt(), dtype=float)
        except Exception:
            measured = np.array([np.nan, np.nan])
        now = time.monotonic()
        elapsed = now - t0
        if measured.shape != (2,) or not np.isfinite(measured).all():
            time.sleep(0.04)
            continue

        cur_pan, cur_tilt = measured
        pan_err = abs(cur_pan - float(pan))
        tilt_err = abs(cur_tilt - float(tilt))
        near_goal = pan_err < DYNAMEM_HEAD_SWEEP_PAN_TOL_RAD and tilt_err < DYNAMEM_HEAD_SWEEP_PAN_TOL_RAD
        # Good enough for a sweep frame — do not wait out residual crawl.
        if near_goal and elapsed >= DYNAMEM_HEAD_SWEEP_MIN_MOVE_S * 0.5:
            break

        speed = 0.0
        pos_delta = 0.0
        if last_pan is not None and last_tilt is not None:
            pos_delta = abs(cur_pan - last_pan) + abs(cur_tilt - last_tilt)
            speed = pos_delta / max(now - last_time, 1e-6)
        last_pan, last_tilt = cur_pan, cur_tilt
        last_time = now

        # Loose: slow creep counts as stopped so we do not burn max wait every pan.
        moving = speed > DYNAMEM_HEAD_SWEEP_SPEED_TOL or pos_delta > DYNAMEM_HEAD_SWEEP_POS_DELTA_TOL
        if not moving:
            if stopped_since is None:
                stopped_since = now
            if (now - stopped_since) >= DYNAMEM_HEAD_SWEEP_STOPPED_HOLD_S and (
                elapsed >= DYNAMEM_HEAD_SWEEP_MIN_MOVE_S
            ):
                break
        else:
            stopped_since = None
        time.sleep(0.04)


def look_around(self, *, on_observation=None):
    """Look around for mapping / agentic capture.

    Policy: :func:`look_around_should_sweep` (robot overlay
    ``mapping.look_around_head_sweep``, then env). YAML default is off for
    Stretch as well as rby1 (single capture at look_front) — hardware 4-pan
    is opt-in. Paper coverage: ``EMET_FORCE_HEAD_SWEEP=1`` or
    ``--set mapping.look_around_head_sweep=true``.

    Optional ``on_observation`` checks each captured view after a blocking head
    move and post-motion frame wait. A true result stops scanning and preserves
    that gaze; callers must still validate observation freshness. A blocking
    move that reports failure aborts before capture/verification.
    """
    skip_sweep = not look_around_should_sweep(self.robot, getattr(self, "parameters", None))
    if os.environ.get("EMET_DYNAMEM_MAP_DEBUG"):
        import traceback

        tb = " | ".join(f"{f.name}:{f.lineno}" for f in traceback.extract_stack(limit=6)[:-1])
        print(
            f"[sweep] skip={skip_sweep} fast_lookaround={getattr(self, '_fast_explore_lookaround', False)} caller={tb}",
            flush=True,
        )
    if skip_sweep:
        self.announce_action("Look around: single capture (no head sweep)")
        self.update(full_perception=True)
        return bool(on_observation()) if on_observation is not None else None

    self.announce_action("Look around: sweeping head")
    tilt = float(motion_constants.look_front[1])
    # Four pans for Realsense FOV coverage (left → right-ish). Soft-wait exits on settle.
    # Explore-loop / smoke: two extremes ~halves wall time (~100s → ~50s per excursion).
    # In fast-sim (teleport) eval mode the 4-pan sweep dominates wall time, so always
    # halve to two extremes — the teleport base already turns to face each frontier.
    fast = getattr(self, "_fast_explore_lookaround", False) or os.environ.get("EMET_SIM_NAV_TELEPORT") == "1"
    if fast:
        pans = [0.6, -1.8]
    else:
        pans = [0.6, -0.2, -1.0, -1.8]
    n = len(pans)
    t_sweep = time.time()
    for i, pan in enumerate(pans):
        self.announce_motion_progress(f"Look around: head pan {i + 1}/{n} (pan={pan:+.1f} rad, tilt={tilt:+.2f})")
        if on_observation is not None:
            # A mapping sweep may sample mid-pan. Verification cannot hand that
            # transient view to manipulation while the head keeps moving.
            moved = self.robot.head_to(pan, tilt, blocking=True)
            if moved is False:
                raise RuntimeError("Verified sweep head motion failed")
            wait_post_motion_obs(self.robot, timeout=DYNAMEM_POST_MOTION_OBS_WAIT_S)
        else:
            self._head_to_sweep(pan, tilt)
            time.sleep(DYNAMEM_HEAD_SWEEP_FRAME_SETTLE_S)
        self.update(full_perception=True)
        if on_observation is not None and on_observation():
            # Preserve the verified view for the next operation.
            return True
    self.announce_motion_progress(f"Look around: head sweep done ({time.time() - t_sweep:.1f}s)")
    # Return to look_front without a long blocking wait.
    self._head_to_sweep(float(motion_constants.look_front[0]), tilt)
    time.sleep(DYNAMEM_HEAD_SETTLE_S)
    return False if on_observation is not None else None


def _find_phase_nav_timeout(self, default: float = 10.0) -> float:
    raw = self.parameters.get("find_phase_nav_step_timeout_s")
    if raw is None:
        return default
    return float(raw)


def maybe_save_rerun_recording(self) -> None:
    """Write ``logs/…/data_N.rrd`` without resetting a live ``RerunVisualizer`` stream.

    ``rr.init`` during live ``rr.serve`` starts a new recording and empties the
    websocket view. Only init when there is no live visualizer (offline dump).
    """
    if not self.save_rerun:
        return
    # Deferred: rerun-sdk native extensions.
    import rerun as rr

    os.makedirs(self.log, exist_ok=True)
    dest = os.path.join(self.log, f"data_{self.rerun_iter}.rrd")
    live = visualizer_is_enabled(self.rerun_visualizer)
    if live:
        logger.info(f"save_rerun: writing {dest} (keeping live Rerun recording)")
        rr.save(dest)
        return
    spawn = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY") or os.environ.get("WAYLAND_SOCKET"))
    rr.init("Stretch_robot", recording_id=uuid4(), spawn=spawn)
    rr.save(dest)


def rotate_in_place(self, *, n_steps: int | None = None):
    from emet.controller.dynamem.relative_motion import execute_relative_motion, motion_capabilities, supports_relative_motion

    self._last_scan_turn = None
    caps = motion_capabilities(self)
    if caps.get("observed_only") and (not supports_relative_motion(self) or not caps.get("turn_in_place")):
        self._last_scan_turn = {"code": "validated_motion_unavailable", "data": {"execution_started": False}}
        return False
    self.announce_action("Looking around: rotating in place")
    nav_timeout = self._find_phase_nav_timeout()
    self.maybe_save_rerun_recording()
    self.robot.move_to_nav_posture()
    from emet.eval.ovmm_find_phase import _prepare_default_table_rby1_mapping_view

    table_view = _prepare_default_table_rby1_mapping_view(self)
    if not table_view:
        self.announce_motion_progress("Looking around: nav posture + look_front")
        self.robot.look_front(blocking=True, timeout=nav_timeout)
    else:
        self.announce_motion_progress("Looking around: default-table mapping view + look_front")
    wait_post_motion_obs(self.robot, nav_timeout)
    if n_steps is None:
        env_n = os.environ.get("EMET_ROTATE_SCAN_STEPS", "").strip()
        n_steps = int(env_n) if env_n.isdigit() and int(env_n) > 0 else 8
    else:
        n_steps = int(n_steps)
    n_steps = max(1, min(n_steps, 16))

    def _capture() -> None:
        # Mapping must store every scan pose with object-level perception.
        # ``perception_every_n`` (default 2) would skip even obs_count, including
        # the last 8/8 heading where the objects often sit.
        self.update(full_perception=True)

    # Map the prepared heading first. The old loop yawed +45° before any
    # update(), so default-table rby1 never stored the table-facing frame.
    self.announce_motion_progress(f"Looking around: scan step 1/{n_steps} (current heading)")
    _capture()
    extra = n_steps - 1
    if table_view:
        yaws = default_table_mapping_relative_yaws(extra)
        logger.info(
            f"rotate_in_place: table scan {n_steps} views, extra yaw deg={[round(float(np.rad2deg(y))) for y in yaws]}"
        )
    else:
        spacing = 2.0 * np.pi / n_steps
        yaws = [spacing] * extra
        logger.info(f"rotate_in_place: {n_steps} views around 360°, {extra}× relative {np.rad2deg(spacing):.1f}° yaw")
    for step_i, yaw in enumerate(yaws):
        self.announce_motion_progress(f"Looking around: scan step {step_i + 2}/{n_steps}")
        if supports_relative_motion(self):
            self._last_scan_turn = execute_relative_motion(self, "rotate_base", float(np.rad2deg(yaw)))
            if self._last_scan_turn.get("code") != "ok":
                return False
        else:
            moved = self.robot.move_base_to(
                [0.0, 0.0, float(yaw)], relative=True, blocking=True, timeout=nav_timeout,
            )
            if moved is False or moved is None:
                raise RuntimeError("Mapping scan turn failed; refusing to count the unchanged view as a new heading")
        sequence = getattr(self.robot, "_seq_id", None)
        wait_post_motion_obs(self.robot, nav_timeout)
        if caps.get("observed_only") and (
            not isinstance(sequence, int) or getattr(self.robot, "_seq_id", sequence) <= sequence
        ):
            self._last_scan_turn = {
                "code": "stale_navigation_observation",
                "data": {"execution_started": True, "turn": self._last_scan_turn},
            }
            return False
        _capture()
        if step_i in (2, 6):
            self.announce_action(f"Looking around: scan step {step_i + 2}/{n_steps}")
    self.announce_motion_progress("Looking around: rotate-in-place done")
    self.rerun_iter += 1
    self._maybe_emit_navgrid_ascii(context="rotate_in_place")


def _relative_motion_receipt(agent, tool, requested, commanded, before, returned):
    """Keep arrival, progress and refresh separate; legacy float is zero unless confirmed."""
    from emet.controller.task.tamp.api import response

    measured = None
    try:
        after = np.asarray(agent.robot.get_base_pose(), dtype=float)
        if before is not None and after.shape == (3,) and np.isfinite(after).all():
            from .relative_motion import relative_motion_progress

            measured, arrived = relative_motion_progress(
                before,
                after,
                tool,
                commanded,
                float(getattr(agent, "pos_err_threshold", 0.02)),
                float(getattr(agent, "rot_err_threshold", 0.03)),
            )
    except Exception:
        pass
    code = (
        "ok"
        if returned is True and measured is not None
        else (
            "motion_failed"
            if returned is False
            else "motion_measurement_unavailable"
            if measured is None
            else "ambiguous_navigation_result"
        )
    )
    if code == "ok" and not arrived:
        code = "motion_arrival_unconfirmed"
    observation = "not_refreshed"
    if not getattr(agent, "_realtime_updates", False):
        try:
            agent.update()
            observation = "map_update_returned"
        except Exception:
            observation = "map_update_failed"
    agent._last_relative_motion_result = response(
        tool,
        code=code,
        data={
            "requested": requested,
            "commanded": commanded,
            "measured_body_delta_xyt": measured,
            "server_arrived": returned if type(returned) is bool else None,
            "observation_status": observation,
        },
    )
    return commanded if code == "ok" else 0.0


def _relative_motion_start(agent):
    try:
        pose = np.asarray(agent.robot.get_base_pose(), dtype=float)
        return pose.copy() if pose.shape == (3,) and np.isfinite(pose).all() else None
    except Exception:
        return None


def rotate_base_degrees(self, degrees: float) -> float:
    """Relative yaw, positive left/CCW; return command only after measured arrival, else zero."""
    self._last_relative_motion_result = None
    if not np.isfinite(float(degrees)):
        raise ValueError("degrees must be finite")
    deg = float(np.clip(float(degrees), -180.0, 180.0))
    if abs(deg) < 1e-3:
        return 0.0
    self.announce_action(f"Rotating {deg:+.0f}°")
    # Scale wait with angle (180° Spin ~5s); floor above find-phase default so large yaws finish.
    nav_timeout = max(float(self._find_phase_nav_timeout()), abs(deg) / 45.0 * 5.0 + 8.0)
    if hasattr(self.robot, "move_to_nav_posture"):
        self.robot.move_to_nav_posture()
    before = _relative_motion_start(self)
    returned = self.robot.move_base_to(
        [0.0, 0.0, float(np.deg2rad(deg))],
        relative=True,
        blocking=True,
        timeout=nav_timeout,
    )
    return _relative_motion_receipt(self, "rotate_base", float(degrees), deg, before, returned)


def _seed_local_radius_explored(self, vm) -> bool:
    """Stamp ``local_radius`` explored disk at the current base (start / fallback seed).

    Used when the map has no explored cells yet, and after OVMM mapping so A* can
    leave spawn. Does not fill camera-coverage holes — that is observed voxels only.
    Returns True if the map reports any explored cells afterward.
    """
    if vm is None or not hasattr(vm, "_update_visited"):
        return False
    try:
        # Use world-frame base (planning frame) so the visited disk lands on the
        # robot's actual map cell. Raw get_base_pose is episode-relative; for sims
        # with a non-zero nav origin (robocasa) that maps the disk to grid center
        # (0,0), leaving the real spawn cell unexplored → nav 'non navigable'.
        xyt = self._planning_base_xyt(self.robot.get_base_pose())
    except Exception:
        return False
    if xyt.size < 2:
        return False
    try:
        import torch

        pose = torch.as_tensor(xyt[:3], dtype=torch.float32)
        device = getattr(vm, "map_2d_device", None)
        if device is not None:
            pose = pose.to(device)
        vm._update_visited(pose)
        # Invalidate 2D cache so the next get_2d_map includes _visited.
        if hasattr(vm, "_map2d"):
            vm._map2d = None
    except Exception:
        return False
    try:
        obstacles, explored = vm.get_2d_map()
    except Exception:
        return False
    if explored is None:
        return False
    exp_np = explored.cpu().numpy() if hasattr(explored, "cpu") else np.asarray(explored)
    return int(np.count_nonzero(exp_np)) > 0


def clip_forward_distance_m(
    self,
    meters: float,
    *,
    step_m: float = 0.05,
    clearance_m: float = 0.05,
    require_map: bool = True,
) -> float:
    """Shorten a forward request using the 2D obstacle map.

    Always consults the voxel map before driving — including small nudges (0.1 m).
    When *require_map* is True (default), paths must stay on explored cells. If the map
    has no explored cells yet, stamps the configured ``local_radius`` disk at the base
    (same Stretch-style turn-around seed) and retries — never drives into unknown space
    beyond that disk. Stops *clearance_m* before the first occupied cell.
    """
    requested = float(np.clip(float(meters), 0.0, 1.5))
    if requested < 1e-3:
        return 0.0
    vm = self.get_voxel_map() if hasattr(self, "get_voxel_map") else None
    if vm is None:
        return 0.0 if require_map else requested

    def _load_maps():
        try:
            obstacles, explored = vm.get_2d_map()
        except Exception:
            return None, None
        if obstacles is None:
            return None, None
        obs_np = obstacles.cpu().numpy() if hasattr(obstacles, "cpu") else np.asarray(obstacles)
        exp_np = None
        if explored is not None:
            exp_np = explored.cpu().numpy() if hasattr(explored, "cpu") else np.asarray(explored)
        return obs_np, exp_np

    obs_np, exp_np = _load_maps()
    empty_cloud = bool(hasattr(vm, "is_empty") and vm.is_empty())
    n_obs = int(np.count_nonzero(obs_np)) if obs_np is not None else 0
    n_exp = int(np.count_nonzero(exp_np)) if exp_np is not None else 0
    if require_map and (obs_np is None or (empty_cloud and n_exp == 0) or (n_obs == 0 and n_exp == 0)):
        if self._seed_local_radius_explored(vm):
            obs_np, exp_np = _load_maps()
            n_obs = int(np.count_nonzero(obs_np)) if obs_np is not None else 0
            n_exp = int(np.count_nonzero(exp_np)) if exp_np is not None else 0
        if obs_np is None or (n_obs == 0 and n_exp == 0):
            return 0.0
    elif obs_np is None:
        return 0.0 if require_map else requested

    try:
        xyt = self._planning_base_xyt(self.robot.get_base_pose())
    except Exception:
        return 0.0 if require_map else requested
    if xyt.size < 3:
        return 0.0 if require_map else requested
    x0, y0, th = float(xyt[0]), float(xyt[1]), float(xyt[2])
    c, s = float(np.cos(th)), float(np.sin(th))
    traveled = 0.0
    step = max(0.02, float(step_m))
    clear = max(0.0, float(clearance_m))
    while traveled + step <= requested + 1e-9:
        probe = traveled + step
        xy = np.array([x0 + probe * c, y0 + probe * s], dtype=np.float64)
        try:
            grid = vm.xy_to_grid_coords(xy)
        except Exception:
            break
        if grid is None:
            break
        if hasattr(grid, "detach"):
            grid = grid.detach().cpu().numpy()
        gi, gj = int(grid[0]), int(grid[1])
        if gi < 0 or gj < 0 or gi >= obs_np.shape[0] or gj >= obs_np.shape[1]:
            break
        if bool(obs_np[gi, gj]):
            return max(0.0, traveled - clear)
        if require_map and exp_np is not None and not bool(exp_np[gi, gj]):
            # Do not leave the explored (incl. local_radius) disk into unknown space.
            return traveled
        traveled = probe
    return requested


def move_forward_meters(self, meters: float) -> float:
    """Clip forward motion; return command only after measured arrival, else zero.

    Detailed measured progress and failures live in ``_last_relative_motion_result``.
    The float return is retained for existing callers, not an odometry estimate.
    """
    self._last_relative_motion_result = None
    if not np.isfinite(float(meters)):
        raise ValueError("meters must be finite")
    requested = float(np.clip(float(meters), 0.0, 1.5))
    dist = self.clip_forward_distance_m(requested)
    if dist < 0.02:
        self.announce_action("Cannot move forward — need explored free space (scan?) or obstacle too close")
        return 0.0
    if dist + 1e-3 < requested:
        self.announce_action(f"Moving forward {dist:.2f} m (map-clipped from {requested:.2f} m)")
    else:
        self.announce_action(f"Moving forward {dist:.2f} m (map clear)")
    nav_timeout = self._find_phase_nav_timeout()
    if hasattr(self.robot, "move_to_nav_posture"):
        self.robot.move_to_nav_posture()
    # Relative body-frame: +x forward.
    before = _relative_motion_start(self)
    returned = self.robot.move_base_to(
        [float(dist), 0.0, 0.0],
        relative=True,
        blocking=True,
        timeout=nav_timeout,
    )
    return _relative_motion_receipt(self, "move_forward", float(meters), dist, before, returned)
