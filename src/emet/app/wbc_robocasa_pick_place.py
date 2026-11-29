#!/usr/bin/env python3
# Copyright (c) Chris Paxton 2026
#
# Licensed under the Apache License, Version 2.0 (see LICENSE in the repository root).

"""Multi-step PandaOmron WBC pick-place harness in a RoboCasa kitchen.

This is the task-target bridge above the reach adapter: a privileged teacher
(or a trained policy) tracks a sequence of world-frame EE and base targets for
approach, pregrasp, grasp, bilateral contact verification, lift, retract,
dynamic base transport, receptacle placement, release, and retreat.
Object/receptacle poses are task metadata for this teacher/ceiling run; the
actor still consumes the WBC contract observation. Do not present this script
alone as a no-GT benchmark result.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from emet.controller.manipulation.wbc_profiles import pandaomron_sim_profile
from emet.rl.manipulation.wbc_env import OBSERVATION_LAYOUT_VERSION, WbcGymEnv
from emet.rl.manipulation.wbc_robocasa_panda import RoboCasaPandaBackend
from emet.rl.manipulation.wbc_training import WbcPPO

# Exact collision offsets of Robosuite's PandaGripper relative to gripper0_right_eef
# when pointing top-down (+Z_eef = -Z_world):
# - hand_collision palm extends to 31.0 mm above eef
# - finger*_collision tip extends to 9.2 mm below eef
# - finger*_pad_collision spans [eef_z - 4.4 mm, eef_z + 11.6 mm] (center +3.6 mm, half-height 8.0 mm)
# - open inner pad separation at q = [0.04, -0.04] is 79.0 mm
_PALM_CLEARANCE_ABOVE_EEF_M = 0.031
_FINGER_TIP_BELOW_EEF_M = 0.0092
_PAD_CENTER_ABOVE_EEF_M = 0.0036
_PAD_HALF_HEIGHT_M = 0.0080

_BOX_CORNERS = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=np.float64,
)
_BOX_EDGE_INDICES = np.array(
    [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 0],
        [4, 5],
        [5, 6],
        [6, 7],
        [7, 4],
        [0, 4],
        [1, 5],
        [2, 6],
        [3, 7],
    ],
    dtype=int,
)


def _resolve_body(env: Any, requested: str) -> str:
    names = list(env.sim.model.body_names)
    if requested in names:
        return requested
    tokens = [token for token in requested.replace("_main", "").split("_") if token]
    candidates = [name for name in names if tokens and all(token in name for token in tokens)]
    if not candidates:
        raise ValueError(f"body {requested!r} is not in the RoboCasa scene; known={sorted(names)[:20]}...")
    return sorted(candidates, key=lambda name: (len(name), name))[0]


def _body_pose(env: Any, body: str) -> tuple[np.ndarray, np.ndarray]:
    body = _resolve_body(env, body)
    return (
        np.asarray(env.sim.data.get_body_xpos(body), dtype=np.float64).copy(),
        np.asarray(env.sim.data.get_body_xquat(body), dtype=np.float64).copy(),
    )


def _body_T(env: Any, body: str) -> np.ndarray:
    pos = np.asarray(env.sim.data.get_body_xpos(body), dtype=np.float64)
    quat = np.asarray(env.sim.data.get_body_xquat(body), dtype=np.float64)
    rotation = Rotation.from_quat(np.r_[quat[1:], quat[0]])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rotation.as_matrix()
    T[:3, 3] = pos
    return T


def _descendant_body_ids(model: Any, root_id: int) -> set[int]:
    ids = {int(root_id)}
    changed = True
    while changed:
        changed = False
        for body_id in range(int(model.nbody)):
            if body_id not in ids and int(model.body_parentid[body_id]) in ids:
                ids.add(body_id)
                changed = True
    return ids


def _body_geometry(env: Any, body: str) -> tuple[np.ndarray, np.ndarray]:
    """Return world-space vertices ``(N, 3)`` and segment edges ``(E, 2, 3)`` of collidable geoms."""
    model = env.sim.model
    data = env.sim.data
    root_id = int(model.body_name2id(_resolve_body(env, body)))
    body_ids = _descendant_body_ids(model, root_id)
    points: list[np.ndarray] = []
    edges: list[np.ndarray] = []
    for geom in range(int(model.ngeom)):
        if int(model.geom_bodyid[geom]) not in body_ids:
            continue
        if int(model.geom_contype[geom]) == 0 and int(model.geom_conaffinity[geom]) == 0:
            continue
        geom_type = int(model.geom_type[geom])
        rotation = np.asarray(data.geom_xmat[geom], dtype=np.float64).reshape(3, 3)
        center = np.asarray(data.geom_xpos[geom], dtype=np.float64)
        if geom_type == 7:
            mesh = int(model.geom_dataid[geom])
            v_start = int(model.mesh_vertadr[mesh])
            v_count = int(model.mesh_vertnum[mesh])
            verts = np.asarray(model.mesh_vert[v_start : v_start + v_count], dtype=np.float64)
            world_verts = verts @ rotation.T + center
            points.append(world_verts)
            f_start = int(model.mesh_faceadr[mesh])
            f_count = int(model.mesh_facenum[mesh])
            if f_count > 0:
                faces = np.asarray(model.mesh_face[f_start : f_start + f_count], dtype=int)
                tri_edges = np.concatenate(
                    [
                        world_verts[faces[:, [0, 1]]],
                        world_verts[faces[:, [1, 2]]],
                        world_verts[faces[:, [2, 0]]],
                    ],
                    axis=0,
                )
                edges.append(tri_edges)
        else:
            size = np.asarray(model.geom_size[geom], dtype=np.float64)
            if geom_type == 2:  # sphere
                half = np.repeat(size[0], 3)
            elif geom_type in (3, 5):  # capsule, cylinder
                half = np.array([size[0], size[0], size[1]], dtype=np.float64)
            else:
                half = np.where(size > 0, size, 0.01)
            corners = (_BOX_CORNERS * half) @ rotation.T + center
            points.append(corners)
            edges.append(corners[_BOX_EDGE_INDICES])
    if not points:
        raise ValueError(f"body {body!r} has no collidable geometry")
    all_points = np.concatenate(points, axis=0)
    all_edges = np.concatenate(edges, axis=0) if edges else np.zeros((0, 2, 3), dtype=np.float64)
    return all_points, all_edges


def _slice_2d(points: np.ndarray, edges: np.ndarray, z_center: float, half_height: float) -> np.ndarray:
    """Exact 2D cross-section over ``[z_center - half_height, z_center + half_height]``."""
    chunks: list[np.ndarray] = []
    in_band = points[np.abs(points[:, 2] - z_center) <= half_height]
    if len(in_band) > 0:
        chunks.append(in_band[:, :2])
    if len(edges) > 0:
        p0 = edges[:, 0]
        p1 = edges[:, 1]
        dz = p1[:, 2] - p0[:, 2]
        non_flat = np.abs(dz) > 1e-9
        for z_plane in np.linspace(z_center - half_height, z_center + half_height, 5):
            crosses = non_flat & ((p0[:, 2] - z_plane) * (p1[:, 2] - z_plane) <= 0.0)
            if np.any(crosses):
                t = (z_plane - p0[crosses, 2]) / dz[crosses]
                pts = p0[crosses, :2] + t[:, None] * (p1[crosses, :2] - p0[crosses, :2])
                chunks.append(pts)
    if not chunks:
        return np.zeros((0, 2), dtype=np.float64)
    return np.concatenate(chunks, axis=0)


def _plan_topdown_grasp(
    points: np.ndarray,
    edges: np.ndarray,
    *,
    base_yaw: float,
    opening_m: float,
    margin_m: float,
) -> tuple[float, np.ndarray, float, float, list[tuple[float, float]]]:
    """Select ``(eef_z, grasp_xy, grasp_yaw, width_along_fingers, table)``.

    Respects both counter clearance (finger tips 9.2 mm below EEF) and palm
    clearance (hand collision 31 mm above EEF), and sweeps grasp yaw across a
    180-degree wrist-comfortable span so elongated objects (soap bars, pears,
    cartons) are pinched across their narrow axis.
    """
    low_z = float(points[:, 2].min())
    high_z = float(points[:, 2].max())
    max_ok = opening_m - margin_m

    z_min_counter = low_z + _FINGER_TIP_BELOW_EEF_M + 0.005
    z_min_palm = high_z - (_PALM_CLEARANCE_ABOVE_EEF_M - 0.005)
    z_max = max(z_min_counter, high_z - 0.012)
    z_lo = min(z_max, max(z_min_counter, z_min_palm))
    z_hi = max(z_lo, z_max)

    # _READY_Q[6] = +0.785 rad corresponds to base_yaw + 90 deg; sweeping +-90 deg
    # around base_yaw + 90 deg covers every undirected 2D finger axis while keeping
    # wrist rotation within 90 deg of the ready posture.
    yaw_pref = base_yaw + 0.50 * np.pi
    candidate_yaws = yaw_pref + np.linspace(-0.5 * np.pi, 0.5 * np.pi, 60, endpoint=False)

    table: list[tuple[float, float]] = []
    best_valid: tuple[float, float, np.ndarray, float, float] | None = None
    best_fallback: tuple[float, float, np.ndarray, float, float] | None = None

    z_values = np.arange(z_lo, z_hi + 1e-9, 0.002)
    if len(z_values) == 0:
        z_values = np.array([z_lo], dtype=np.float64)

    for eef_z in z_values:
        pts_2d = _slice_2d(points, edges, float(eef_z) + _PAD_CENTER_ABOVE_EEF_M, _PAD_HALF_HEIGHT_M)
        if len(pts_2d) == 0:
            continue
        min_w_at_z = float("inf")
        for yaw in candidate_yaws:
            # In Robosuite's PandaGripper, finger separation in gripper0_right_eef
            # is along EEF X (col 0 = [cos(yaw), sin(yaw)]), while EEF Y (col 1 =
            # [sin(yaw), -cos(yaw)]) is perpendicular to the fingers.
            close_axis = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float64)
            ortho_axis = np.array([np.sin(yaw), -np.cos(yaw)], dtype=np.float64)
            p_close = pts_2d @ close_axis
            p_ortho = pts_2d @ ortho_axis
            w_close = float(p_close.max() - p_close.min())
            min_w_at_z = min(min_w_at_z, w_close)
            center_xy = (
                0.5 * float(p_ortho.max() + p_ortho.min()) * ortho_axis
                + 0.5 * float(p_close.max() + p_close.min()) * close_axis
            )
            yaw_diff = abs(float(np.arctan2(np.sin(yaw - yaw_pref), np.cos(yaw - yaw_pref))))
            # Prefer deepest safe height (closest to z_lo, away from sloped top
            # caps/stems) first, then narrowest pinch width at that height.
            score = 2.0 * float(eef_z - z_lo) + 0.25 * w_close + 0.002 * yaw_diff
            if 0.012 <= w_close <= max_ok:
                if best_valid is None or score < best_valid[0]:
                    best_valid = (score, float(eef_z), center_xy, float(yaw), w_close)
            fallback_score = abs(w_close - 0.5 * max_ok) + 0.002 * yaw_diff
            if best_fallback is None or fallback_score < best_fallback[0]:
                best_fallback = (fallback_score, float(eef_z), center_xy, float(yaw), w_close)
        if np.isfinite(min_w_at_z):
            table.append((float(eef_z), min_w_at_z))

    chosen = best_valid if best_valid is not None else best_fallback
    if chosen is None:
        center_xy = 0.5 * (points[:, :2].min(axis=0) + points[:, :2].max(axis=0))
        return float(z_lo), center_xy, float(yaw_pref), 0.0, table
    _, eef_z, center_xy, yaw, width = chosen
    return eef_z, center_xy, yaw, width, table


def _receptacle_place_target(
    env: Any,
    receptacle_body: str,
    *,
    object_bottom_offset_m: float,
    place_height_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Return ``(place_xy, preplace_eef_xyz, place_eef_xyz, front_out_xy)``.

    Top-open receptacles (sink) enter from above; front-open receptacles
    (cabinet) stage outside the open door along ``front_out_xy``, slide in
    horizontally at shelf height, and retreat straight back out the door.
    """
    fixture = None
    if "sink" in receptacle_body and hasattr(env, "sink"):
        fixture = env.sink
    elif "cab" in receptacle_body and hasattr(env, "cab"):
        fixture = env.cab
    if fixture is not None and hasattr(fixture, "get_int_sites"):
        int_sites = fixture.get_int_sites(relative=False)
        if int_sites:
            p0, px, py, pz = next(iter(int_sites.values()))
            p0 = np.asarray(p0, dtype=np.float64)
            u = np.asarray(px, dtype=np.float64) - p0
            v = np.asarray(py, dtype=np.float64) - p0
            w = np.asarray(pz, dtype=np.float64) - p0
            rim_z = float((p0 + w)[2])
            floor_z = float(p0[2])
            if "cab" in receptacle_body:
                v_xy = v[:2]
                front_out = -v_xy / max(float(np.linalg.norm(v_xy)), 1e-6)
                place_xy = (p0 + 0.50 * u + 0.36 * v)[:2]
                shelf_eef_z = floor_z + 0.015 + object_bottom_offset_m
                preplace_eef = np.array(
                    [place_xy[0] + 0.26 * front_out[0], place_xy[1] + 0.26 * front_out[1], shelf_eef_z + 0.025],
                    dtype=np.float64,
                )
                place_eef = np.array([place_xy[0], place_xy[1], shelf_eef_z], dtype=np.float64)
                print(
                    f"cab_interior floor_z={floor_z:.3f} rim_z={rim_z:.3f} "
                    f"place_xy={np.round(place_xy, 3).tolist()} front_out={np.round(front_out, 3).tolist()}",
                    flush=True,
                )
                return place_xy, preplace_eef, place_eef, front_out

            place_xy = (p0 + 0.50 * u + 0.35 * v)[:2]
            place_eef_z = max(floor_z + 0.05, rim_z - 0.01) + object_bottom_offset_m
            preplace_eef_z = rim_z + max(place_height_m, 0.14) + object_bottom_offset_m
            return (
                place_xy,
                np.array([place_xy[0], place_xy[1], preplace_eef_z], dtype=np.float64),
                np.array([place_xy[0], place_xy[1], place_eef_z], dtype=np.float64),
                None,
            )

    fallback_pos, _ = _body_pose(env, receptacle_body)
    if "sink" in receptacle_body and hasattr(env, "sink") and hasattr(env.sink, "pos"):
        fallback_pos = np.asarray(env.sink.pos, dtype=np.float64).reshape(3)
    place_xy = fallback_pos[:2].copy()
    place_eef_z = float(fallback_pos[2] + 0.06 + object_bottom_offset_m)
    preplace_eef_z = float(fallback_pos[2] + max(place_height_m, 0.16) + object_bottom_offset_m)
    return (
        place_xy,
        np.array([place_xy[0], place_xy[1], preplace_eef_z], dtype=np.float64),
        np.array([place_xy[0], place_xy[1], place_eef_z], dtype=np.float64),
        None,
    )


def _close_gate(
    wbc: WbcGymEnv,
    backend: RoboCasaPandaBackend,
    *,
    object_body: str,
    action_source,
    force_n: float,
    hold_s: float,
    timeout_s: float,
) -> tuple[bool, float, float, float]:
    stable = 0.0
    left = right = 0.0
    limit = int(round(timeout_s / wbc.control_dt))
    for _ in range(limit):
        _, _, terminated, truncated, _ = wbc.step(action_source())
        left, right = backend.finger_target_forces(object_body)
        if left > force_n and right > force_n:
            stable += wbc.control_dt
        else:
            stable = 0.0
        if stable >= hold_s or terminated or truncated:
            break
    return stable >= hold_s, left, right, stable


def _pose_from_T(T: np.ndarray) -> tuple[float, ...]:
    return _pose(T[:3, 3], Rotation.from_matrix(T[:3, :3]).as_quat())


def _pose(position: np.ndarray, quat: np.ndarray) -> tuple[float, ...]:
    return tuple(float(v) for v in np.r_[position, quat])


def _ramp_ee(
    wbc: WbcGymEnv,
    backend: RoboCasaPandaBackend,
    *,
    action_source,
    start_pos: np.ndarray,
    end_pos: np.ndarray,
    quat: np.ndarray,
    start_quat: np.ndarray | None = None,
    speed_m_s: float,
    solve_ik: bool = False,
) -> int:
    distance = float(np.linalg.norm(end_pos - start_pos))
    ang_dist = 0.0
    slerp = None
    if start_quat is not None:
        r0 = Rotation.from_quat(start_quat)
        r1 = Rotation.from_quat(quat)
        ang_dist = float((r1 * r0.inv()).magnitude())
        if ang_dist > 1e-3:
            slerp = Slerp([0.0, 1.0], Rotation.concatenate([r0, r1]))
    duration_s = max(distance / max(speed_m_s, 1e-3), ang_dist / 0.8)
    steps = max(1, int(np.ceil(duration_s / wbc.control_dt)))
    for index in range(1, steps + 1):
        alpha = 0.5 - 0.5 * float(np.cos(np.pi * index / steps))
        position = start_pos + (end_pos - start_pos) * alpha
        q_step = slerp([alpha])[0].as_quat() if slerp is not None else quat
        backend.set_ee_target(_pose(position, q_step), solve_ik=solve_ik)
        _, _, terminated, truncated, _ = wbc.step(action_source())
        if terminated or truncated:
            return index
    return steps


class _SlipOracle:
    """Measure object pose change relative to the gripper in simulation."""

    def __init__(self, env: Any, object_body: str, *, translation_m: float, rotation_rad: float) -> None:
        self.env = env
        self.object_body = _resolve_body(env, object_body)
        self.reference = self._relative_pose()
        self.translation_m = translation_m
        self.rotation_rad = rotation_rad
        self.peak_translation_m = 0.0
        self.peak_rotation_rad = 0.0
        self.first_crossing_step: int | None = None
        self.steps = 0

    def _relative_pose(self) -> np.ndarray:
        gripper = _body_T(self.env, "gripper0_right_eef")
        return np.linalg.solve(gripper, _body_T(self.env, self.object_body))

    def sample(self) -> tuple[float, float, bool]:
        pose = self._relative_pose()
        translation = float(np.linalg.norm(pose[:3, 3] - self.reference[:3, 3]))
        rotation = float(Rotation.from_matrix(pose[:3, :3] @ self.reference[:3, :3].T).magnitude())
        self.peak_translation_m = max(self.peak_translation_m, translation)
        self.peak_rotation_rad = max(self.peak_rotation_rad, rotation)
        above_threshold = translation >= self.translation_m or rotation >= self.rotation_rad
        if above_threshold and self.first_crossing_step is None:
            self.first_crossing_step = self.steps
        self.steps += 1
        return translation, rotation, above_threshold


class _CarryGuard:
    """Monitor a previously confirmed grasp with robot feedback."""

    def __init__(self, observation, *, force_n: float, control_dt: float) -> None:
        gripper = observation.arms[0].gripper
        assert gripper is not None
        self.initial_gap = abs(gripper.position[0] - gripper.position[1])
        self.force_n = force_n
        self.control_dt = control_dt
        self.bad_steps = 0
        self.paused_steps = 0
        self.peak_wrist_error_m = 0.0
        self.minimum_finger_force_n = float("inf")
        self.reason: str | None = None

    def update(self, observation, *, oracle_slip: bool = False) -> str | None:
        arm = observation.arms[0]
        gripper = arm.gripper
        assert gripper is not None and arm.ee_target is not None
        force = min(gripper.force, default=0.0)
        gap = abs(gripper.position[0] - gripper.position[1])
        error = float(np.linalg.norm(np.asarray(arm.ee_pose[:3]) - arm.ee_target[:3]))
        angle = float((Rotation.from_quat(arm.ee_target[3:]) * Rotation.from_quat(arm.ee_pose[3:]).inv()).magnitude())
        self.peak_wrist_error_m = max(self.peak_wrist_error_m, error)
        self.minimum_finger_force_n = min(self.minimum_finger_force_n, force)
        last_reason = self.reason
        suspect_grasp = force < self.force_n or gap < self.initial_gap - 0.004
        if oracle_slip:
            self.reason = "oracle_slip"
        elif suspect_grasp:
            self.reason = "suspected_slip"
        elif error > 0.05 or angle > 0.25:
            self.reason = "wrist_tracking_error"
        else:
            self.reason = None
        if self.reason is None:
            self.bad_steps = 0
        else:
            self.bad_steps = self.bad_steps + 1 if self.reason == last_reason else 1
        self.paused_steps += int(self.reason is not None)
        return self.reason

    @property
    def should_abort(self) -> bool:
        limit_s = 0.2 if self.reason in ("suspected_slip", "oracle_slip") else 1.0
        return self.bad_steps >= int(np.ceil(limit_s / self.control_dt))


def _run_base(
    wbc: WbcGymEnv,
    backend: RoboCasaPandaBackend,
    *,
    env: Any,
    action_source,
    timeout_s: float,
    label: str,
    tolerance_m: float = 0.035,
    settle_steps: int = 4,
    teleport: bool = False,
    carried_object: str | None = None,
    carry_force_n: float = 1.0,
    carry_guard: _CarryGuard | None = None,
) -> dict[str, Any]:
    if teleport and carried_object is None and backend.teleport_base_target():
        print(
            f"{label}: teleported base={np.round(backend._base_pose(), 3).tolist()} "
            f"target={np.round(backend._target_base, 3).tolist()}",
            flush=True,
        )
        return {"status": "teleported", "steps": 0}
    steps = 0
    good = 0
    xy_error = float("inf")
    yaw_error = float("inf")
    terminated = truncated = False
    limit = int(round(timeout_s / wbc.control_dt))
    target = np.asarray(backend._target_base, dtype=np.float64)
    resolved_carried = _resolve_body(env, carried_object) if carried_object is not None else None
    previous_xy = np.asarray(backend._base_pose()[:2], dtype=np.float64)
    base_path_m = 0.0
    object_start = _body_pose(env, resolved_carried)[0].copy() if resolved_carried is not None else None
    minimum_forces = np.full(2, np.inf)
    contact_gap_steps = longest_gap_steps = 0
    # Allow brief load redistribution during starts and turns.
    contact_loss_limit = max(1, int(np.ceil(0.2 / wbc.control_dt)))
    while steps < limit:
        _, _, terminated, truncated, _ = wbc.step(action_source())
        base = np.asarray(backend._base_pose(), dtype=np.float64)
        base_path_m += float(np.linalg.norm(base[:2] - previous_xy))
        previous_xy = base[:2]
        xy_error = float(np.linalg.norm(base[:2] - target[:2]))
        yaw_error = abs(float(np.arctan2(np.sin(base[2] - target[2]), np.cos(base[2] - target[2]))))
        error = max(xy_error, 0.25 * yaw_error)
        good = good + 1 if error <= tolerance_m else 0
        steps += 1
        if resolved_carried is not None:
            left_n, right_n = backend.finger_target_forces(resolved_carried)
            minimum_forces = np.minimum(minimum_forces, (left_n, right_n))
            contact_gap_steps = contact_gap_steps + 1 if min(left_n, right_n) < carry_force_n else 0
            longest_gap_steps = max(longest_gap_steps, contact_gap_steps)
            if carry_guard is None and contact_gap_steps >= contact_loss_limit:
                break
            if steps % 20 == 0:
                carried_pos, _ = _body_pose(env, resolved_carried)
                print(
                    f"{label}: step={steps} xy_err={xy_error:.3f} yaw_err={yaw_error:.3f} "
                    f"object={np.round(carried_pos, 3).tolist()} left_N={left_n:.2f} right_N={right_n:.2f}",
                    flush=True,
                )
        if carry_guard is not None and carry_guard.reason is not None:
            good = 0
            if carry_guard.should_abort:
                break
        if good >= settle_steps or terminated or truncated:
            break
    print(
        f"{label}: steps={steps} xy_error={xy_error:.4f} yaw_error={yaw_error:.4f} "
        f"base={np.round(backend._base_pose(), 3).tolist()} "
        f"target={np.round(backend._target_base, 3).tolist()}",
        flush=True,
    )

    result: dict[str, Any] = {
        "steps": steps,
        "base_path_m": base_path_m,
        "xy_error_m": xy_error if steps else None,
        "yaw_error_rad": yaw_error if steps else None,
        "settled": good >= settle_steps,
        "terminated": terminated,
        "truncated": truncated,
        "timed_out": steps >= limit and good < settle_steps and not (terminated or truncated),
    }
    if resolved_carried is not None and object_start is not None:
        object_end, _ = _body_pose(env, resolved_carried)
        result["retention"] = {
            "object_xy_displacement_m": float(np.linalg.norm(object_end[:2] - object_start[:2])),
            "minimum_finger_force_n": minimum_forces.tolist() if steps else None,
            "longest_bilateral_contact_gap_s": longest_gap_steps * wbc.control_dt,
            "lost_contact": longest_gap_steps >= contact_loss_limit,
        }
    return result


def _run_until(
    wbc: WbcGymEnv,
    backend: RoboCasaPandaBackend,
    *,
    action_source,
    target_tolerance_m: float,
    timeout_s: float,
    label: str,
    settle_steps: int = 3,
) -> dict[str, Any]:
    steps = 0
    good = 0
    last: dict[str, Any] = {}
    terminated = truncated = False
    limit = int(round(timeout_s / wbc.control_dt))
    while steps < limit:
        _, _, terminated, truncated, info = wbc.step(action_source())
        last = info
        terms = info.get("reward_terms", {})
        error = float(terms.get("pos_err", float("inf")))
        good = good + 1 if error <= target_tolerance_m else 0
        steps += 1
        if good >= settle_steps or terminated or truncated:
            break
    print(
        f"{label}: steps={steps} pos_err={float(last.get('reward_terms', {}).get('pos_err', float('nan'))):.4f} "
        f"quat_err={float(last.get('reward_terms', {}).get('quat_err', float('nan'))):.4f} "
        f"base={np.round(backend._base_pose(), 3).tolist()}",
        flush=True,
    )
    terms = last.get("reward_terms", {})
    return {
        "steps": steps,
        "position_error_m": terms.get("pos_err"),
        "orientation_error_rad": terms.get("quat_err"),
        "settled": good >= settle_steps,
        "terminated": terminated,
        "truncated": truncated,
        "timed_out": good < settle_steps and not (terminated or truncated),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("logs/eval/wbc_multirobot_20261126/pandaomron_robust/best.pt"))
    parser.add_argument("--env-name", default="PickPlaceCounterToSink")
    parser.add_argument("--layout", type=int, default=1)
    parser.add_argument("--style", type=int, default=1)
    parser.add_argument("--object-body", default="obj_main")
    parser.add_argument("--receptacle-body", default="sink_main")
    parser.add_argument("--obj-groups", default="all", help="RoboCasa object group for deterministic object selection")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base-standoff", type=float, default=0.55)
    parser.add_argument("--place-standoff", type=float, default=0.58)
    parser.add_argument("--observe-contact", action="store_true", help="include wrist and finger measurements in WBC inputs")
    controller_mode = parser.add_mutually_exclusive_group()
    controller_mode.add_argument("--feedback-carry", action="store_true", help="use guarded robot feedback for loaded transport")
    controller_mode.add_argument("--teacher", action="store_true", help="use the privileged teacher; no checkpoint")
    controller_mode.add_argument(
        "--policy-transport-only",
        action="store_true",
        help="use the checkpoint during loaded base transport and the privileged teacher for other stages",
    )
    parser.add_argument("--teleport-base", action="store_true", help="teacher-only: snap unloaded base approach")
    parser.add_argument("--grasp-z-offset", type=float, default=0.02, help="EEF offset above object center in offset mode")
    parser.add_argument(
        "--grasp-mode",
        choices=("auto", "topdown", "side"),
        default="auto",
        help="geometry-aware top-down grasp or tilted grasp",
    )
    parser.add_argument(
        "--grasp-height-mode",
        choices=("geometry", "offset"),
        default="geometry",
        help="choose grasp height/yaw from collision geometry or fixed offset",
    )
    parser.add_argument("--gripper-opening", type=float, default=0.078, help="clear inner pad opening in meters")
    parser.add_argument("--grasp-margin", type=float, default=0.004, help="total finger-to-object clearance margin")
    parser.add_argument("--pregrasp-height", type=float, default=0.12, help="wrist standoff above the grasp")
    parser.add_argument("--grasp-tilt-deg", type=float, default=25.0, help="tilt from vertical in side mode")
    parser.add_argument("--descent-steps", type=int, default=60, help="steps for the final grasp descent")
    parser.add_argument("--grasp-force-n", type=float, default=1.0, help="per-finger force required to accept the grasp")
    parser.add_argument("--grip-hold-squeeze", type=float, default=0.0, help="optional measured-opening squeeze offset")
    parser.add_argument("--bilateral-hold-s", type=float, default=0.9, help="bilateral contact hold before lifting")
    parser.add_argument("--lift-height", type=float, default=0.03, help="verification lift height")
    parser.add_argument("--min-lift-m", type=float, default=0.01, help="object rise required to accept the grasp")
    parser.add_argument("--transport-height", type=float, default=0.14, help="carry height above the grasp")
    parser.add_argument("--carry-speed", type=float, default=0.05, help="bounded EE speed while carrying")
    parser.add_argument("--retract-m", type=float, default=0.22, help="pull the carried object back from the counter")
    parser.add_argument("--transport-base-scale", type=float, default=0.45, help="base speed scale while carrying")
    parser.add_argument("--place-height", type=float, default=0.14, help="clearance above receptacle rim before lowering")
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--json-out", type=Path, default=None, help="write structured episode summary JSON")
    parser.add_argument("--save-rollout", type=Path, default=None, help="save observations, expert labels, and requested actions as .npz")
    snapshot_mode = parser.add_mutually_exclusive_group()
    snapshot_mode.add_argument("--save-transport-state", type=Path, help="save the grasped carry handoff")
    snapshot_mode.add_argument("--replay-transport-state", type=Path, help="run only transport from a saved handoff")
    parser.add_argument("--replay-policy", choices=("both", "base", "arm"), default="both")
    parser.add_argument("--teacher-slip-monitor", choices=("off", "label", "guard"), default="off")
    parser.add_argument("--slip-translation-m", type=float, default=0.005)
    parser.add_argument("--slip-rotation-rad", type=float, default=0.15)
    args = parser.parse_args(argv)
    if args.teacher_slip_monitor == "guard" and not (args.teacher or args.feedback_carry):
        parser.error("oracle braking requires --teacher or --feedback-carry")
    if any(not np.isfinite(v) or v <= 0 for v in (args.slip_translation_m, args.slip_rotation_rad)):
        parser.error("slip thresholds must be positive and finite")
    if args.replay_policy != "both" and (args.replay_transport_state is None or args.teacher or args.feedback_carry):
        parser.error("--replay-policy base/arm requires policy replay")
    paths = [args.json_out, args.save_rollout, args.save_transport_state, args.replay_transport_state]
    resolved_paths = [
        (Path(f"{path}.npz") if path == args.save_rollout and path.suffix != ".npz" else path).resolve()
        for path in paths if path is not None
    ]
    if len(set(resolved_paths)) != len(resolved_paths):
        parser.error("snapshot, summary and rollout paths must be distinct")
    if args.teleport_base and not args.teacher:
        parser.error("--teleport-base requires --teacher")
    if not 0.0 < args.transport_base_scale <= 1.0:
        parser.error("--transport-base-scale must be in (0, 1]")
    if args.save_rollout is not None and args.save_rollout.suffix != ".npz":
        args.save_rollout = Path(f"{args.save_rollout}.npz")
    teacher_outside_transport = args.teacher or args.policy_transport_only or args.feedback_carry
    label_with_teacher = teacher_outside_transport or args.save_rollout is not None

    snapshot = None
    if args.replay_transport_state is not None:
        from emet.app.wbc_robocasa_snapshot import load_transport_snapshot

        env, snapshot = load_transport_snapshot(args.replay_transport_state)
        args.object_body = snapshot["object_body"]
        args.observe_contact = snapshot.get("observe_contact", args.observe_contact)
        args.grasp_force_n = snapshot["force_n"]
        args.transport_base_scale = snapshot["controller"]["_base_speed_scale"]
    else:
        import robocasa  # noqa: F401
        import robosuite
        from robosuite import load_part_controller_config

        env = robosuite.make(
            env_name=args.env_name,
            robots="PandaOmron",
            controller_configs=load_part_controller_config(default_controller="OSC_POSE"),
            translucent_robot=False,
            layout_and_style_ids=[[args.layout, args.style]],
            has_offscreen_renderer=False,
            render_camera=None,
            ignore_done=True,
            use_camera_obs=False,
            control_freq=20,
            obj_groups=args.obj_groups,
            seed=args.seed,
        )
    args.observe_contact = args.observe_contact or args.feedback_carry or args.teacher_slip_monitor == "guard"
    backend = RoboCasaPandaBackend(env, base_backoff=0.45, target_mode="offset", observe_contact=args.observe_contact)
    horizon_s = max(180.0, args.steps * 0.05)
    if snapshot is not None:
        horizon_s = snapshot.get("horizon_s", horizon_s)
    wbc = WbcGymEnv(
        backend,
        horizon_s=horizon_s,
        control_dt=0.05,
        success_hold_s=horizon_s,
        collision_force_n=1e9,
        hold_base=False,
    )
    policy = None
    device = args.device

    rollout_obs: list[np.ndarray] = []
    rollout_teacher_act: list[np.ndarray] = []
    rollout_requested_act: list[np.ndarray] = []
    rollout_used_teacher: list[bool] = []
    rollout_loaded_transport: list[bool] = []

    carry_guard = None
    slip_oracle = None
    rollout_slip: list[tuple[float, float, bool]] = []

    def action(*, loaded_transport: bool = False) -> np.ndarray:
        use_teacher = (args.teacher or args.feedback_carry) if loaded_transport else teacher_outside_transport
        observation = backend._observation()
        obs_vec = wbc.encode(observation)
        teacher_vec = None
        if use_teacher or args.save_rollout is not None or args.replay_policy != "both":
            teacher_vec = np.asarray(backend.teacher_action(), dtype=np.float32)
        if use_teacher:
            assert teacher_vec is not None
            exec_vec = teacher_vec
        else:
            assert policy is not None
            import torch

            with torch.no_grad():
                exec_vec = (
                    policy.deterministic_action(
                        torch.as_tensor(obs_vec, dtype=torch.float32, device=device).unsqueeze(0)
                    )[0]
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                )
        if loaded_transport and args.replay_policy != "both":
            assert teacher_vec is not None
            base_end = backend.profile.base.action_dim
            if args.replay_policy == "base":
                exec_vec[base_end:] = teacher_vec[base_end:]
            else:
                exec_vec[:base_end] = teacher_vec[:base_end]
        slip = (float("nan"), float("nan"), False)
        if loaded_transport and slip_oracle is not None:
            slip = slip_oracle.sample()
        if loaded_transport and carry_guard is not None:
            oracle_slip = args.teacher_slip_monitor == "guard" and slip[2]
            if carry_guard.update(observation, oracle_slip=oracle_slip) is not None:
                exec_vec = exec_vec.copy()
                exec_vec[:backend.profile.base.action_dim] = 0.0
        if args.save_rollout is not None and teacher_vec is not None:
            rollout_obs.append(obs_vec.copy())
            rollout_teacher_act.append(teacher_vec.copy())
            rollout_requested_act.append(exec_vec.copy())
            rollout_used_teacher.append(use_teacher)
            rollout_loaded_transport.append(loaded_transport)
            if args.teacher_slip_monitor != "off":
                rollout_slip.append(slip)
        return exec_vec

    source_revision = None
    if args.json_out is not None or args.save_rollout is not None:
        try:
            source_revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                stderr=subprocess.DEVNULL, text=True,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            pass

    controller = "wbc_policy"
    if args.feedback_carry:
        controller = "feedback_carry"
    elif args.teacher:
        controller = "privileged_teacher"
    elif args.policy_transport_only:
        controller = "wbc_policy_transport_only"

    stages: dict[str, Any] = {}
    summary: dict[str, Any] = {
        "source_revision": source_revision,
        "observation_layout_version": OBSERVATION_LAYOUT_VERSION,
        "observe_contact": args.observe_contact,
        "stages": stages,
        "env_name": args.env_name,
        "layout": args.layout,
        "style": args.style,
        "obj_groups": args.obj_groups,
        "seed": args.seed,
        "controller": controller,
        "checkpoint": None if args.teacher or args.feedback_carry else str(args.checkpoint),
        "target_source": "privileged_gt_metadata",
        "teleport_base": bool(args.teleport_base),
        "object_weld": False,
        "task_success": False,
        "failure_stage": "incomplete",
    }

    scenario_fields = ("env_name", "layout", "style", "obj_groups", "seed", "teleport_base")

    def run_transport() -> bool:
        nonlocal carry_guard, slip_oracle
        if args.teacher_slip_monitor != "off":
            slip_oracle = _SlipOracle(
                env, args.object_body, translation_m=args.slip_translation_m, rotation_rad=args.slip_rotation_rad
            )
        if args.feedback_carry or args.teacher_slip_monitor == "guard":
            carry_guard = _CarryGuard(backend._observation(), force_n=args.grasp_force_n, control_dt=wbc.control_dt)
        stages["transport"] = _run_base(
            wbc,
            backend,
            env=env,
            action_source=lambda: action(loaded_transport=True),
            timeout_s=25.0,
            label="transport",
            teleport=False,
            carried_object=args.object_body,
            carry_force_n=args.grasp_force_n,
            carry_guard=carry_guard,
        )
        carried, _ = _body_pose(env, args.object_body)
        carried_left, carried_right = backend.finger_target_forces(_resolve_body(env, args.object_body))
        print(
            f"transport_check: object={np.round(carried, 3).tolist()} "
            f"left_N={carried_left:.2f} right_N={carried_right:.2f}",
            flush=True,
        )
        summary["post_transport_left_N"] = round(float(carried_left), 3)
        summary["post_transport_right_N"] = round(float(carried_right), 3)
        transport = stages["transport"]
        transport["base_speed_scale"] = args.transport_base_scale
        transport["controller"] = "privileged_teacher" if args.teacher else f"wbc_policy_{args.replay_policy}"
        final_oracle_slip = False
        if slip_oracle is not None:
            _, _, final_oracle_slip = slip_oracle.sample()
            transport["slip_oracle"] = {
                "mode": args.teacher_slip_monitor,
                "translation_threshold_m": slip_oracle.translation_m,
                "rotation_threshold_rad": slip_oracle.rotation_rad,
                "first_crossing_step": slip_oracle.first_crossing_step,
                "peak_translation_m": slip_oracle.peak_translation_m,
                "peak_rotation_rad": slip_oracle.peak_rotation_rad,
            }
        if carry_guard is not None:
            if args.feedback_carry:
                transport["controller"] = "feedback_carry"
            transport["guard"] = {
                "paused_steps": carry_guard.paused_steps,
                "peak_wrist_error_m": carry_guard.peak_wrist_error_m,
                "minimum_measured_finger_force_n": carry_guard.minimum_finger_force_n,
            }
            if carry_guard.should_abort:
                summary["failure_stage"] = "transport"
                summary["transport_failure"] = carry_guard.reason
                return False
        if args.teacher_slip_monitor == "guard" and final_oracle_slip:
            summary["failure_stage"] = "transport"
            summary["transport_failure"] = "oracle_slip"
            return False
        if transport["retention"]["lost_contact"] or min(carried_left, carried_right) < args.grasp_force_n:
            summary["failure_stage"] = "transport"
            summary["transport_failure"] = "lost_bilateral_contact"
            print("TRANSPORT FAILED: bilateral target contact was lost", flush=True)
            return False
        if not transport["settled"] or transport["terminated"] or transport["truncated"]:
            summary["failure_stage"] = "transport"
            summary["transport_failure"] = "base_did_not_settle"
            print("TRANSPORT FAILED: loaded base did not settle at the destination", flush=True)
            return False

        return True

    try:
        if not args.teacher and not args.feedback_carry:
            trainer, _ = WbcPPO.load(args.checkpoint, pandaomron_sim_profile(), device=args.device)
            policy = trainer.policy
            device = str(trainer.device)
        if snapshot is not None:
            from emet.app.wbc_robocasa_snapshot import restore_transport_controller

            restore_transport_controller(backend, wbc, snapshot)
            for field in scenario_fields:
                summary.pop(field)
            summary.update(snapshot.get("scenario", {}))
            summary["task_success"] = None
            summary["evaluation_scope"] = "loaded_transport_replay"
            summary["transport_snapshot"] = str(args.replay_transport_state)
            summary["model_fingerprint"] = backend.model_fingerprint
            success = run_transport()
            summary["transport_success"] = success
            if success:
                summary["failure_stage"] = None
            return 0 if success else 1
        wbc.reset(seed=args.seed)
        lang = env.get_ep_meta().get("lang", "")
        object_pos, _ = _body_pose(env, args.object_body)
        summary["lang"] = lang
        summary["model_fingerprint"] = backend.model_fingerprint
        summary["object_start"] = [round(float(v), 4) for v in object_pos]
        base_world = backend._world_base_pose()

        # Estimate counter front normal from robot spawn -> counter object direction
        # (spawn faces the counter perpendicularly in RoboCasa).
        spawn_forward = np.array([np.cos(base_world[2]), np.sin(base_world[2])], dtype=np.float64)

        def base_target_for(target_xy: np.ndarray, *, standoff: float) -> np.ndarray:
            current_base = backend._world_base_pose()
            # Blend radial direction with the aisle normal (-spawn_forward) so a
            # recessed fixture like a sink does not pull the pedestal into the counter face.
            radial = np.asarray(current_base[:2], dtype=np.float64) - target_xy
            norm = float(np.linalg.norm(radial))
            radial_unit = radial / norm if norm > 1e-6 else -spawn_forward
            outward = radial_unit - 0.5 * spawn_forward
            outward /= max(float(np.linalg.norm(outward)), 1e-6)
            xy = target_xy + outward * standoff
            yaw = float(np.arctan2(target_xy[1] - xy[1], target_xy[0] - xy[0]))
            return np.array([xy[0], xy[1], yaw], dtype=np.float64)

        # Keep the collision-free ready posture (z_hand ~ 1.16 m) locked in the
        # base frame during unloaded base approach.
        ready_local = backend._observation().arms[0].ee_pose
        backend.set_local_ee_target(ready_local)
        if label_with_teacher:
            backend._target_q = np.asarray(backend.data.qpos[backend._arm_q], dtype=np.float64).copy()
        backend.hold_ee_in_base_frame(True)
        base_target = base_target_for(object_pos[:2], standoff=args.base_standoff)
        backend.set_world_base_target(tuple(float(v) for v in base_target))
        wbc.hold_base = False
        wbc._observation = backend._observation()
        print(
            f"lang={lang!r} object={args.object_body} pos={np.round(object_pos, 3).tolist()} "
            f"base_world={np.round(base_world, 3).tolist()} base_target={np.round(base_target, 3).tolist()}",
            flush=True,
        )
        stages["base_approach"] = _run_base(
            wbc,
            backend,
            env=env,
            action_source=action,
            timeout_s=15.0,
            label="base_approach",
            teleport=args.teleport_base,
        )
        backend.set_base_target(None)
        backend.hold_ee_in_base_frame(False)
        backend.reanchor_origin()
        wbc.hold_base = True
        wbc._observation = backend._observation()

        from emet.controller.task.tamp.grasp_frames import top_down_grasp_T

        grasp_object_pos, _ = _body_pose(env, args.object_body)
        resolved_object = _resolve_body(env, args.object_body)
        points, edges = _body_geometry(env, args.object_body)
        object_low = points.min(axis=0)
        object_high = points.max(axis=0)

        base_world = backend._world_base_pose()
        base_yaw = float(
            np.arctan2(grasp_object_pos[1] - base_world[1], grasp_object_pos[0] - base_world[0])
        )
        if args.grasp_height_mode == "geometry":
            grasp_z, grasp_xy, grasp_yaw, section_width, table = _plan_topdown_grasp(
                points,
                edges,
                base_yaw=base_yaw,
                opening_m=args.gripper_opening,
                margin_m=args.grasp_margin,
            )
        else:
            grasp_xy = grasp_object_pos[:2].copy()
            grasp_z = float(grasp_object_pos[2] + args.grasp_z_offset)
            grasp_yaw = base_yaw + 0.5 * np.pi
            section_width = 0.0
            table = []

        under_cabinet = "cab" in args.receptacle_body
        tall_under_cabinet = under_cabinet and float(object_high[2] - object_low[2]) > 0.08
        side = args.grasp_mode == "side" or tall_under_cabinet
        if side:
            tilt = float(np.deg2rad(48.0 if tall_under_cabinet else args.grasp_tilt_deg))
            forward_vec = np.array([np.cos(base_yaw), np.sin(base_yaw), 0.0], dtype=np.float64)
            lateral_vec = np.array([-np.sin(base_yaw), np.cos(base_yaw), 0.0], dtype=np.float64)
            down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            approach = np.sin(tilt) * forward_vec + np.cos(tilt) * down
            approach /= max(float(np.linalg.norm(approach)), 1e-9)
            y_axis = np.cross(approach, lateral_vec)
            if tall_under_cabinet:
                grasp_xy = 0.5 * (object_low[:2] + object_high[:2])
                grasp_z = float(0.5 * (object_low[2] + object_high[2]))
            T_eef_grasp = np.eye(4, dtype=np.float64)
            T_eef_grasp[:3, :3] = np.column_stack([lateral_vec, y_axis, approach])
            T_eef_grasp[:3, 3] = np.array([grasp_xy[0], grasp_xy[1], grasp_z]) - (
                0.004 * approach if tall_under_cabinet else 0.0
            )
        else:
            T_eef_grasp = top_down_grasp_T(
                np.array([grasp_xy[0], grasp_xy[1], grasp_z], dtype=np.float64),
                z_offset_m=0.0,
            )
            R_grasp = Rotation.from_euler("z", grasp_yaw).as_matrix() @ T_eef_grasp[:3, :3]
            if under_cabinet:
                lateral_axis = np.array([-np.sin(base_yaw), np.cos(base_yaw), 0.0], dtype=np.float64)
                R_grasp = Rotation.from_rotvec(-np.deg2rad(15.0) * lateral_axis).as_matrix() @ R_grasp
            T_eef_grasp[:3, :3] = R_grasp

        T_hand_eef = np.linalg.inv(_body_T(env, "robot0_right_hand")) @ _body_T(env, "gripper0_right_eef")
        eef_in_hand = np.linalg.inv(T_hand_eef)
        T_hand_grasp = T_eef_grasp @ eef_in_hand
        T_hand_pregrasp = T_hand_grasp.copy()
        effective_pregrasp_h = min(args.pregrasp_height, 0.08) if under_cabinet else args.pregrasp_height
        if side:
            T_hand_pregrasp[:3, 3] -= T_eef_grasp[:3, 2] * effective_pregrasp_h
        else:
            # Always descend straight vertically so open pads straddle without lateral sweep.
            T_hand_pregrasp[2, 3] += effective_pregrasp_h
        grasp_pos = T_hand_grasp[:3, 3].copy()
        grasp_quat = Rotation.from_matrix(T_hand_grasp[:3, :3]).as_quat()
        pregrasp = T_hand_pregrasp[:3, 3].copy()
        print(
            f"grasp_plan object={np.round(grasp_object_pos, 3).tolist()} "
            f"aabb_z={[round(float(object_low[2]), 3), round(float(object_high[2]), 3)]} "
            f"grasp_xy={np.round(grasp_xy, 3).tolist()} z={grasp_z:.4f} "
            f"pinch_width={section_width:.4f} yaw={grasp_yaw:.3f} "
            f"hand_grasp={np.round(grasp_pos, 3).tolist()} "
            f"table={[(round(z, 3), round(w, 3)) for z, w in table[::4]]}",
            flush=True,
        )
        if under_cabinet:
            backend.set_torso_target(0.04 if tall_under_cabinet else 0.14)
            for _ in range(25):
                _, _, terminated, truncated, _ = wbc.step(action())
                if terminated or truncated:
                    break
        elif float(object_high[2]) > 1.06:
            backend.set_torso_target(0.32)
            for _ in range(20):
                _, _, terminated, truncated, _ = wbc.step(action())
                if terminated or truncated:
                    break

        backend.set_gripper(True)
        T_hand_start = _body_T(env, "robot0_right_hand")
        _ramp_ee(
            wbc,
            backend,
            action_source=action,
            start_pos=T_hand_start[:3, 3].copy(),
            end_pos=pregrasp,
            quat=grasp_quat,
            start_quat=Rotation.from_matrix(T_hand_start[:3, :3]).as_quat(),
            speed_m_s=0.14,
            solve_ik=label_with_teacher,
        )
        stages["pregrasp"] = _run_until(
            wbc,
            backend,
            action_source=action,
            target_tolerance_m=min(args.tolerance, 0.01),
            timeout_s=4.0,
            label="pregrasp",
        )

        pregrasp_object, _ = _body_pose(env, args.object_body)
        for index in range(1, args.descent_steps + 1):
            alpha = 0.5 - 0.5 * float(np.cos(np.pi * index / args.descent_steps))
            position = pregrasp + (grasp_pos - pregrasp) * alpha
            backend.set_ee_target(_pose(position, grasp_quat), solve_ik=label_with_teacher)
            _, _, terminated, truncated, _ = wbc.step(action())
            if terminated or truncated:
                break
        grasp_object_pos, _ = _body_pose(env, args.object_body)
        print(
            f"descent: object_moved={np.linalg.norm(grasp_object_pos - pregrasp_object):.4f} "
            f"object={np.round(grasp_object_pos, 3).tolist()}",
            flush=True,
        )

        backend.set_gripper(False)
        accepted, left_force, right_force, hold = _close_gate(
            wbc,
            backend,
            object_body=resolved_object,
            action_source=action,
            force_n=args.grasp_force_n,
            hold_s=args.bilateral_hold_s,
            timeout_s=2.5,
        )
        reading = backend._contact_sensor.read(backend.data)
        print(
            f"close state: accepted={accepted} fingers_q={np.round(backend.data.qpos[backend._grip_q], 4).tolist()} "
            f"left_N={left_force:.2f} right_N={right_force:.2f} hold_s={hold:.2f} "
            f"finger_force={np.round(reading.finger_force, 3).tolist()} "
            f"breakdown={ {k: round(v, 3) for k, v in backend.contact_breakdown(resolved_object).items()} }",
            flush=True,
        )
        summary.update(
            {
                "grasp_xy": [round(float(v), 4) for v in grasp_xy],
                "grasp_z": round(float(grasp_z), 4),
                "grasp_yaw": round(float(grasp_yaw), 4),
                "pinch_width_m": round(float(section_width), 4),
                "close_accepted": bool(accepted),
                "close_hold_s": round(float(hold), 3),
                "close_left_N": round(float(left_force), 3),
                "close_right_N": round(float(right_force), 3),
            }
        )
        if not accepted:
            summary["failure_stage"] = "close_gate"
            print("GRASP FAILED: no bilateral finger contact on the target", flush=True)
            return 1
        if args.grip_hold_squeeze > 0:
            measured = np.asarray(backend.data.qpos[backend._grip_q], dtype=np.float64).copy()
            hold_q = measured + np.array([-args.grip_hold_squeeze, args.grip_hold_squeeze])
            backend.set_gripper_target((float(hold_q[0]), float(hold_q[1])))

        # Stage 1: vertical verification lift.
        lift_start, _ = _body_pose(env, args.object_body)
        verify_pos = grasp_pos + np.array([0.0, 0.0, args.lift_height])
        _ramp_ee(
            wbc,
            backend,
            action_source=action,
            start_pos=grasp_pos,
            end_pos=verify_pos,
            quat=grasp_quat,
            speed_m_s=0.03,
            solve_ik=label_with_teacher,
        )
        lift_end, _ = _body_pose(env, args.object_body)
        rise = float(lift_end[2] - lift_start[2])
        print(
            f"lift_check: object_rise={rise:.4f} object={np.round(lift_end, 3).tolist()}",
            flush=True,
        )
        summary["lift_rise_m"] = round(float(rise), 4)
        if rise < args.min_lift_m:
            summary["failure_stage"] = "lift_check"
            print("GRASP FAILED: object was not retained through the lift", flush=True)
            return 1

        # Stage 2: pull out from any overhead cabinet while rising to carry pose.
        forward_xy = np.array([np.cos(base_yaw), np.sin(base_yaw), 0.0], dtype=np.float64)
        if under_cabinet:
            # With torso at 0.02 m, a 10 cm vertical lift clears counter distractors
            # while staying >25 cm below the 1.42 m upper cabinet floor.
            clear_pos = grasp_pos + np.array([0.0, 0.0, 0.10])
            s1 = _ramp_ee(
                wbc,
                backend,
                action_source=action,
                start_pos=verify_pos,
                end_pos=clear_pos,
                quat=grasp_quat,
                speed_m_s=args.carry_speed,
                solve_ik=label_with_teacher,
            )
            retract_pos = clear_pos - forward_xy * max(args.retract_m, 0.25)
            s2 = _ramp_ee(
                wbc,
                backend,
                action_source=action,
                start_pos=clear_pos,
                end_pos=retract_pos,
                quat=grasp_quat,
                speed_m_s=args.carry_speed,
                solve_ik=label_with_teacher,
            )
        else:
            high_pos = grasp_pos + np.array([0.0, 0.0, args.transport_height])
            s1 = _ramp_ee(
                wbc,
                backend,
                action_source=action,
                start_pos=verify_pos,
                end_pos=high_pos,
                quat=grasp_quat,
                speed_m_s=args.carry_speed,
                solve_ik=label_with_teacher,
            )
            retract_pos = high_pos - forward_xy * args.retract_m
            s2 = _ramp_ee(
                wbc,
                backend,
                action_source=action,
                start_pos=high_pos,
                end_pos=retract_pos,
                quat=grasp_quat,
                speed_m_s=args.carry_speed,
                solve_ik=label_with_teacher,
            )
        carried, _ = _body_pose(env, args.object_body)
        carry_left, carry_right = backend.finger_target_forces(resolved_object)
        print(
            f"lift_to_transport: steps={s1 + s2} object={np.round(carried, 3).tolist()} "
            f"left_N={carry_left:.2f} right_N={carry_right:.2f}",
            flush=True,
        )
        if carry_left < args.grasp_force_n or carry_right < args.grasp_force_n:
            summary["failure_stage"] = "retract_to_transport"
            print("GRASP FAILED: object was not retained while retracting to transport", flush=True)
            return 1

        # Stage 3: dynamic physics-integrated base transport (never teleport qpos while carrying!).
        object_bottom_offset = max(0.015, float(grasp_z - object_low[2]))
        place_xy, preplace_eef_xyz, place_eef_xyz, front_out = _receptacle_place_target(
            env,
            args.receptacle_body,
            object_bottom_offset_m=object_bottom_offset,
            place_height_m=args.place_height,
        )
        if front_out is not None:
            # Elevate torso in the open aisle (holding arm joints steady) so the
            # shoulder is already settled at shelf height before transport/place.
            if label_with_teacher:
                backend._target_q = np.asarray(backend.data.qpos[backend._arm_q], dtype=np.float64).copy()
            backend.set_torso_target(0.34)
            for _ in range(40):
                _, _, terminated, truncated, _ = wbc.step(action())
                if terminated or truncated:
                    break
            retract_pos = _body_T(env, "robot0_right_hand")[:3, 3].copy()
            cab_standoff = max(args.place_standoff, 0.65)
            standoff_xy = place_xy + front_out * cab_standoff
            place_base_yaw = float(np.arctan2(place_xy[1] - standoff_xy[1], place_xy[0] - standoff_xy[0]))
            place_base_target = np.array([standoff_xy[0], standoff_xy[1], place_base_yaw], dtype=np.float64)
        else:
            place_base_target = base_target_for(place_xy, standoff=args.place_standoff)
        backend.set_ee_target(_pose(retract_pos, grasp_quat), solve_ik=label_with_teacher)
        backend.hold_ee_in_base_frame(True)
        backend.set_base_speed_scale(args.transport_base_scale)
        backend.set_world_base_target(tuple(float(v) for v in place_base_target))
        wbc.hold_base = False
        wbc._observation = backend._observation()
        if args.save_transport_state is not None:
            from emet.app.wbc_robocasa_snapshot import save_transport_snapshot

            save_transport_snapshot(
                args.save_transport_state,
                backend,
                wbc,
                object_body=args.object_body,
                force_n=args.grasp_force_n,
                scenario={field: summary[field] for field in scenario_fields},
            )
        summary["transport_success"] = run_transport()
        if not summary["transport_success"]:
            return 1
        backend.set_base_target(None)
        backend.set_base_speed_scale(1.0)
        backend.hold_ee_in_base_frame(False)
        backend.reanchor_origin()
        wbc.hold_base = True
        wbc._observation = backend._observation()

        # Stage 4: move to preplace, then into place & release.
        T_eef_now = _body_T(env, "gripper0_right_eef")
        T_hand_now = _body_T(env, "robot0_right_hand")
        if front_out is not None:
            # Front-open cabinet: pitch forearm forward 55 deg with EEF X (col 0)
            # horizontal lateral so hand/forearm enter through the open door.
            into_cab = np.array([-front_out[0], -front_out[1], 0.0], dtype=np.float64)
            lat_cab = np.array([-into_cab[1], into_cab[0], 0.0], dtype=np.float64)
            cab_tilt = float(np.deg2rad(55.0))
            cab_approach = np.sin(cab_tilt) * into_cab + np.cos(cab_tilt) * np.array([0.0, 0.0, -1.0])
            cab_approach /= max(float(np.linalg.norm(cab_approach)), 1e-9)
            cab_y = np.cross(cab_approach, lat_cab)
            T_eef_preplace = np.eye(4, dtype=np.float64)
            T_eef_preplace[:3, :3] = np.column_stack([lat_cab, cab_y, cab_approach])
            T_eef_preplace[:3, 3] = preplace_eef_xyz
        else:
            eef_x_horiz = np.array([T_eef_now[0, 0], T_eef_now[1, 0]], dtype=np.float64)
            place_yaw = (
                float(np.arctan2(eef_x_horiz[1], eef_x_horiz[0]))
                if float(np.linalg.norm(eef_x_horiz)) > 1e-4
                else float(backend._world_base_pose()[2] + 0.5 * np.pi)
            )
            T_eef_preplace = top_down_grasp_T(preplace_eef_xyz, z_offset_m=0.0)
            T_eef_preplace[:3, :3] = Rotation.from_euler("z", place_yaw).as_matrix() @ T_eef_preplace[:3, :3]
        T_eef_place = T_eef_preplace.copy()
        T_eef_place[:3, 3] = place_eef_xyz

        T_hand_preplace = T_eef_preplace @ eef_in_hand
        T_hand_place = T_eef_place @ eef_in_hand
        preplace_hand_pos = T_hand_preplace[:3, 3].copy()
        if front_out is None:
            preplace_hand_pos[2] = max(preplace_hand_pos[2], float(T_hand_now[2, 3]))
        place_hand_pos = T_hand_place[:3, 3].copy()
        place_quat = Rotation.from_matrix(T_hand_place[:3, :3]).as_quat()

        _ramp_ee(
            wbc,
            backend,
            action_source=action,
            start_pos=T_hand_now[:3, 3].copy(),
            end_pos=preplace_hand_pos,
            quat=place_quat,
            start_quat=Rotation.from_matrix(T_hand_now[:3, :3]).as_quat(),
            speed_m_s=args.carry_speed,
            solve_ik=label_with_teacher,
        )
        stages["preplace"] = _run_until(
            wbc,
            backend,
            action_source=action,
            target_tolerance_m=0.03,
            timeout_s=3.0,
            label="preplace",
        )
        _ramp_ee(
            wbc,
            backend,
            action_source=action,
            start_pos=preplace_hand_pos,
            end_pos=place_hand_pos,
            quat=place_quat,
            speed_m_s=args.carry_speed,
            solve_ik=label_with_teacher,
        )
        stages["place"] = _run_until(
            wbc,
            backend,
            action_source=action,
            target_tolerance_m=0.03,
            timeout_s=3.0,
            label="place",
        )

        # Stage 5: release and retreat >25 cm from the placed object for _check_success().
        backend.set_gripper(True)
        for _ in range(15):
            _, _, terminated, truncated, _ = wbc.step(action())
            if terminated or truncated:
                break
        print("release: opened gripper", flush=True)

        if front_out is not None:
            retreat_hand_pos = place_hand_pos + np.array(
                [0.30 * front_out[0], 0.30 * front_out[1], 0.02], dtype=np.float64
            )
        else:
            arrived_base = backend._world_base_pose()
            away_from_place = np.array(
                [np.cos(arrived_base[2]), np.sin(arrived_base[2]), 0.0], dtype=np.float64
            )
            retreat_hand_pos = preplace_hand_pos + np.array([0.0, 0.0, 0.14]) - away_from_place * 0.22
        _ramp_ee(
            wbc,
            backend,
            action_source=action,
            start_pos=place_hand_pos,
            end_pos=retreat_hand_pos,
            quat=place_quat,
            speed_m_s=0.08,
            solve_ik=label_with_teacher,
        )
        stages["retreat"] = _run_until(
            wbc,
            backend,
            action_source=action,
            target_tolerance_m=0.05,
            timeout_s=3.0,
            label="retreat",
        )

        final_pos, _ = _body_pose(env, args.object_body)
        displacement = float(np.linalg.norm(final_pos - object_pos))
        placement_error = float(np.linalg.norm(final_pos[:2] - place_xy))
        task_success = bool(env._check_success()) if hasattr(env, "_check_success") else (
            displacement > 0.05 and placement_error < 0.25
        )
        summary.update(
            {
                "object_final": [round(float(v), 4) for v in final_pos],
                "place_xy": [round(float(v), 4) for v in place_xy],
                "displacement_m": round(displacement, 4),
                "receptacle_xy_error_m": round(placement_error, 4),
                "task_success": bool(task_success),
                "failure_stage": None if task_success else "place_or_retreat",
            }
        )
        print(
            f"object={args.object_body} start={np.round(object_pos, 3).tolist()} "
            f"final={np.round(final_pos, 3).tolist()} place_xy={np.round(place_xy, 3).tolist()} "
            f"displacement_m={displacement:.4f} receptacle_xy_error_m={placement_error:.4f} "
            f"task_success={task_success}",
            flush=True,
        )
        return 0 if task_success else 1
    finally:
        wbc.close()
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
        if args.save_rollout is not None and rollout_obs:
            args.save_rollout.parent.mkdir(parents=True, exist_ok=True)
            slip_fields = {}
            if rollout_slip:
                slip_array = np.asarray(rollout_slip)
                slip_fields = {
                    "oracle_slip_translation_m": slip_array[:, 0],
                    "oracle_slip_rotation_rad": slip_array[:, 1],
                    "oracle_slip": slip_array[:, 2].astype(bool),
                }
            np.savez_compressed(
                args.save_rollout,
                observations=np.stack(rollout_obs, axis=0),
                teacher_actions=np.stack(rollout_teacher_act, axis=0),
                requested_actions=np.stack(rollout_requested_act, axis=0),
                used_teacher=np.asarray(rollout_used_teacher, dtype=bool),
                loaded_transport=np.asarray(rollout_loaded_transport, dtype=bool),
                observation_layout_version=np.asarray(OBSERVATION_LAYOUT_VERSION),
                source_revision=np.asarray(source_revision or ""),
                transport_replay=np.asarray(snapshot is not None),
                transport_success=np.asarray([bool(summary.get("transport_success", False))]),
                task_success=np.asarray([bool(summary.get("task_success", False))]),
                **slip_fields,
            )


if __name__ == "__main__":
    raise SystemExit(main())
