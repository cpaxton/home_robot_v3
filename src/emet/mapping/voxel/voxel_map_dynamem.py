# Copyright (c) Hello Robot, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the LICENSE file in the root directory
# of this source tree.
#
# Some code may be adapted from other open-source works with their respective licenses. Original
# license information maybe found below, if so.

# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import matplotlib.pyplot as plt
import numpy as np
import torch

from emet.motion import Footprint
from emet.utils.logger import Logger

from .voxel import SparseVoxelMapProxy
from .voxel_dynamem import SparseVoxelMap
from .voxel_map import SparseVoxelMapNavigationSpace as SparseVoxelMapNavigationSpaceBase

logger = Logger(__name__)


class SparseVoxelMapNavigationSpace(SparseVoxelMapNavigationSpaceBase):
    # Used for making sure we do not divide by zero anywhere
    tolerance: float = 1e-8

    def __init__(
        self,
        voxel_map: SparseVoxelMap | SparseVoxelMapProxy,
        step_size: float = 0.1,
        rotation_step_size: float = 0.5,
        use_orientation: bool = False,
        orientation_resolution: int = 64,
        dilate_frontier_size: int = 12,
        dilate_obstacle_size: int = 2,
        extend_mode: str = "separate",
        obstacle_map_mode: str = "legacy_padded",
        footprint: Footprint | None = None,
    ):
        if obstacle_map_mode not in {"legacy_padded", "physical"}:
            raise ValueError("obstacle_map_mode must be legacy_padded or physical")
        self.obstacle_map_mode = obstacle_map_mode
        self._navigation_footprint = footprint
        super().__init__(
            voxel_map=voxel_map,
            robot=None,
            step_size=step_size,
            rotation_step_size=rotation_step_size,
            use_orientation=use_orientation,
            orientation_resolution=orientation_resolution,
            dilate_frontier_size=dilate_frontier_size,
            dilate_obstacle_size=dilate_obstacle_size,
            extend_mode=extend_mode,
        )
        self.create_collision_masks(orientation_resolution)
        self.traj = None

    def get_navigation_map(self):
        if self.obstacle_map_mode == "physical":
            return self.voxel_map.get_navigation_map()
        return self.voxel_map.get_2d_map()

    def is_valid(self, state, is_safe_threshold=1.0, debug=False, verbose=False, obstacles=None, explored=None):
        if self.obstacle_map_mode != "physical":
            return super().is_valid(state, is_safe_threshold, debug, verbose, obstacles, explored)
        # Physical mode always requires the entire measured footprint to be known.
        self.last_validity = {"reason": "invalid_navigation_pose"}
        try:
            origin = self.voxel_map.grid.grid_origin
            if hasattr(origin, "cpu"):
                origin = origin.cpu().numpy()
            pose = state.detach().cpu().numpy() if hasattr(state, "detach") else state
            cells = self._footprint.grid_cells(self.voxel_map.grid_resolution, pose, origin)
        except (TypeError, ValueError):
            return False
        if obstacles is None or explored is None:
            obstacles, explored = self.get_navigation_map()
        if hasattr(obstacles, "cpu"):
            obstacles = obstacles.cpu().numpy()
        if hasattr(explored, "cpu"):
            explored = explored.cpu().numpy()
        obstacles, explored = np.asarray(obstacles), np.asarray(explored)
        if obstacles.ndim != 2 or explored.shape != obstacles.shape:
            self.last_validity = {"reason": "invalid_navigation_map"}
            return False
        if not len(cells) or np.any(cells < 0) or np.any(cells >= np.asarray(obstacles.shape)):
            self.last_validity = {"reason": "footprint_out_of_map"}
            return False
        occupied = np.asarray(obstacles)[cells[:, 0], cells[:, 1]].astype(bool)
        observed = np.asarray(explored)[cells[:, 0], cells[:, 1]].astype(bool)
        floor_layers = getattr(self.voxel_map, "_floor_evidence", None)
        terrain_hazards = []
        if floor_layers is not None:
            for name, label in (("drops", "drop"), ("raised", "raised_surface")):
                layer = np.asarray(getattr(floor_layers, name))
                if layer.shape != obstacles.shape:
                    self.last_validity = {"reason": "terrain_map_shape_mismatch"}
                    return False
                hits = layer[cells[:, 0], cells[:, 1]].astype(bool)
                occupied |= hits  # Caller-supplied maps cannot suppress measured hazards.
                if hits.any():
                    terrain_hazards.append(label)
        self.last_validity = {
            "reason": "occupied_footprint"
            if occupied.any()
            else ("unobserved_footprint" if not observed.all() else "ok"),
            "coverage": float(observed.mean()),
            "unknown_cells": cells[~observed].tolist(),
            "occupied_cells": cells[occupied].tolist(),
            "checked_pose": np.asarray(pose).tolist(),
            "footprint_cells": len(cells),
            "unknown_footprint_cells": int((~observed).sum()),
            "unknown_cell_offsets_frame": "world_xy_from_checked_pose",
            "unknown_cell_offsets_m": (
                (cells[~observed][:16] - np.asarray(origin)[:2]) * self.voxel_map.grid_resolution - np.asarray(pose)[:2]
            ).tolist(),
        }
        if terrain_hazards:
            self.last_validity["terrain_hazard"] = terrain_hazards[0]  # Compatibility summary.
            self.last_validity["terrain_hazards"] = terrain_hazards
        ambiguous = getattr(floor_layers, "ambiguous", None)
        if ambiguous is not None:
            ambiguous = np.asarray(ambiguous)
            if ambiguous.shape != obstacles.shape:
                self.last_validity = {"reason": "terrain_map_shape_mismatch"}
                return False
            conflicts = ambiguous[cells[:, 0], cells[:, 1]].astype(bool) & ~observed
            self.last_validity["floor_evidence"] = {
                "height_conflict_cells": cells[conflicts].tolist(),
                "missing_return_cells": cells[~observed & ~conflicts & ~occupied].tolist(),
            }
        return bool(not occupied.any() and observed.all())

    def get_oriented_mask(self, theta):
        if self.obstacle_map_mode == "physical":
            return torch.from_numpy(
                self._footprint.get_conservative_rotated_mask(self.voxel_map.grid_resolution, float(theta))
            )
        return super().get_oriented_mask(theta)

    def create_collision_masks(self, orientation_resolution: int):
        """Create a set of orientation masks

        Args:
            orientation_resolution: number of bins to break it into
        """
        self._footprint = self._navigation_footprint or Footprint(
            width=0.34, length=0.33, width_offset=0.0, length_offset=-0.1
        )
        self._orientation_resolution = orientation_resolution
        self._oriented_masks = []

        for i in range(orientation_resolution):
            theta = i * 2 * np.pi / orientation_resolution
            rasterize = (
                self._footprint.get_conservative_rotated_mask
                if self.obstacle_map_mode == "physical"
                else self._footprint.get_rotated_mask
            )
            mask = rasterize(self.voxel_map.grid_resolution, angle_radians=theta)
            # Footprint returns numpy; store as tensor for get_oriented_mask / collision checks
            mask_t = torch.from_numpy(np.asarray(mask)).bool() if not hasattr(mask, "cuda") else mask
            self._oriented_masks.append(mask_t)

    def compute_theta(self, cur_x, cur_y, end_x, end_y):
        theta = 0
        if end_x == cur_x and end_y >= cur_y:
            theta = np.pi / 2
        elif end_x == cur_x and end_y < cur_y:
            theta = -np.pi / 2
        else:
            theta = np.arctan((end_y - cur_y) / (end_x - cur_x))
            if end_x < cur_x:
                theta = theta + np.pi
            if theta > np.pi:
                theta = theta - 2 * np.pi
            if theta < -np.pi:
                theta = theta + 2 * np.pi
        return theta

    def _line_of_sight_clear(self, obstacles, i0: int, j0: int, i1: int, j1: int) -> bool:
        """True if the straight grid ray from (i0, j0) to (i1, j1) avoids observed obstacles.

        Unexplored cells are unknown (free for planning), so only confirmed obstacle
        cells block the line of sight. Out-of-map samples are treated as clear.
        """
        h, w = int(obstacles.shape[0]), int(obstacles.shape[1])
        di, dj = int(i1) - int(i0), int(j1) - int(j0)
        steps = max(abs(di), abs(dj))
        if steps <= 1:
            return True
        for k in range(1, steps):
            i = int(round(int(i0) + k * di / steps))
            j = int(round(int(j0) + k * dj / steps))
            if not (0 <= i < h and 0 <= j < w):
                continue
            if bool(obstacles[i, j]):
                return False
        return True

    def sample_target_point(
        self,
        start: torch.Tensor,
        point: torch.Tensor,
        planner,
        exploration: bool = False,
        blocked=None,
        *,
        require_planar_visibility: bool = True,
        retain_heading: bool = False,
        distance_range: tuple[float, float] | None = None,
    ) -> np.ndarray | None:
        """Sample a position near the mask and return.

        Args:
            look_at_any_point(bool): robot should look at the closest point on target mask instead of average pt
        """

        if distance_range is not None:
            if exploration or len(distance_range) != 2 or not np.isfinite(distance_range).all():
                raise ValueError("A finite object-approach distance range is required")
            if not 0 <= distance_range[0] < distance_range[1]:
                raise ValueError("Object-approach distance range must be ordered and nonnegative")

        self.last_target_sampling = {"status": "no_reachable_workspace", "reachable_cells": 0}
        obstacles, explored = self.get_navigation_map()

        # Extract edges from our explored mask
        start_pt = planner.to_pt(start)
        reachable_points = planner.get_reachable_points(start_pt)
        if len(reachable_points) == 0:
            print("No target point find, maybe no point is reachable")
            return None
        reachable_xs, reachable_ys = zip(*reachable_points, strict=False)
        # # type: ignore comments used to bypass mypy check
        reachable_xs = torch.tensor(reachable_xs)  # type: ignore
        reachable_ys = torch.tensor(reachable_ys)  # type: ignore
        reachable = torch.empty(obstacles.shape, dtype=torch.bool).fill_(False)
        reachable[reachable_xs, reachable_ys] = True

        obstacles, explored = self.get_navigation_map()
        reachable = reachable & ~obstacles

        target_x, target_y = planner.to_pt(point)

        xs, ys = torch.where(reachable)
        if len(xs) < 1:
            print("No target point find, maybe no point is reachable")
            return None
        dist_to_goal = torch.linalg.norm(
            (torch.stack([xs, ys], dim=-1) - torch.tensor([target_x, target_y], dtype=torch.float32)).float(),
            dim=-1,
        )
        selected_targets = torch.stack([xs, ys], dim=-1)[dist_to_goal.topk(k=len(xs), largest=False).indices]

        px = float(point[0].item() if hasattr(point[0], "item") else point[0])
        py = float(point[1].item() if hasattr(point[1], "item") else point[1])
        # Frontiers are coverage goals, not objects to stand away from. Pick the
        # nearest valid reachable cell; retain footprint and visibility checks.
        standoffs = [0.0] if exploration else [0.35, 0.24, 0.14, 0.08]
        if distance_range is not None:
            # A manipulation workspace is a hard constraint, not a preference
            # that may fall back to successively closer viewing locations.
            standoffs = [distance_range[0]]
        obs_h, obs_w = int(obstacles.shape[0]), int(obstacles.shape[1])
        rejected = {"blocked": 0, "outside_range": 0, "footprint": 0, "visibility": 0}
        nearest_reachable_m = float("inf")
        footprint_reasons = {}
        prospective_xyt = None
        initial_distance = float(np.hypot(float(start[0]) - px, float(start[1]) - py))

        for min_standoff in standoffs:
            for selected_target in selected_targets:
                sx_i, sy_i = int(selected_target[0]), int(selected_target[1])
                selected_x, selected_y = planner.to_xy([sx_i, sy_i])
                dist_xy = float(np.hypot(selected_x - px, selected_y - py))
                nearest_reachable_m = min(nearest_reachable_m, dist_xy)
                if blocked and (round(float(selected_x), 2), round(float(selected_y), 2)) in blocked:
                    rejected["blocked"] += 1
                    continue
                if retain_heading and dist_xy + 0.05 >= initial_distance:
                    continue
                theta = float(start[2]) if retain_heading else self.compute_theta(selected_x, selected_y, px, py)

                if not exploration and dist_xy <= min_standoff:
                    rejected["outside_range"] += 1
                    continue
                if distance_range is not None and dist_xy > distance_range[1]:
                    rejected["outside_range"] += 1
                    continue
                self.last_validity = {}
                if not self.is_valid(np.array([selected_x, selected_y, theta])):
                    rejected["footprint"] += 1
                    reason = self.last_validity.get("reason", "unknown")
                    footprint_reasons[reason] = footprint_reasons.get(reason, 0) + 1
                    if reason == "unobserved_footprint" and prospective_xyt is None:
                        prospective_xyt = [float(selected_x), float(selected_y), float(theta)]
                    continue

                ok = True
                if require_planar_visibility and dist_xy <= 0.5:
                    step_i = int(np.sign(target_x - sx_i)) if target_x != sx_i else 0
                    step_j = int(np.sign(target_y - sy_i)) if target_y != sy_i else 0
                    ni, nj = sx_i + step_i, sy_i + step_j
                    if 0 <= ni < obs_h and 0 <= nj < obs_w and bool(obstacles[ni, nj]):
                        ok = False

                # A 2D collision map cannot establish camera visibility of a
                # raised object: its supporting table projects into the same
                # cells. Object approaches retain footprint/path safety, while
                # the caller must verify the target from the resulting view.
                # Keep this planar visibility heuristic for free-space frontiers.
                if (
                    require_planar_visibility
                    and ok
                    and not self._line_of_sight_clear(obstacles, sx_i, sy_i, target_x, target_y)
                ):
                    ok = False

                if ok:
                    self.last_target_sampling = {"status": "ok"}
                    return np.array([selected_x, selected_y, theta])
                rejected["visibility"] += 1

        # No useful approach exists in the currently reachable map. Let the caller
        # explore; do not silently bypass footprint/visibility checks to claim arrival.
        # Do not infer obstacles (or missing floor) from a reachability failure.
        # Only label missing coverage when the actual footprint checks prove it.
        status = "no_reachable_workspace"
        if footprint_reasons and set(footprint_reasons) == {"unobserved_footprint"}:
            status = "insufficient_floor_coverage"
        elif footprint_reasons and set(footprint_reasons) <= {"obstacle", "occupied_footprint"}:
            status = "workspace_obstructed"
        self.last_target_sampling = {
            "status": status,
            "reachable_cells": len(xs),
            "nearest_reachable_m": nearest_reachable_m,
            "distance_range_m": list(distance_range) if distance_range is not None else None,
            "rejected": rejected,
            "footprint_reasons": footprint_reasons,
        }
        if prospective_xyt is not None:
            self.last_target_sampling["unvalidated_approach_xyt"] = prospective_xyt
        if distance_range is not None:
            # Distinguish missing observations from disconnected approach space.
            # These are center-cell diagnostics, NOT full-footprint certificates.
            counts = {"unknown": 0, "occupied": 0, "below_clearance": 0, "disconnected": 0, "reachable": 0}
            radius = int(np.ceil(distance_range[1] / self.voxel_map.grid_resolution)) + 1
            clearance = getattr(planner, "_clearance_m", None)
            for i in range(max(0, target_x - radius), min(obs_h, target_x + radius + 1)):
                for j in range(max(0, target_y - radius), min(obs_w, target_y + radius + 1)):
                    x, y = planner.to_xy([i, j])
                    if not distance_range[0] < np.hypot(x - px, y - py) <= distance_range[1]:
                        continue
                    if bool(obstacles[i, j]):
                        key = "occupied"
                    elif not bool(explored[i, j]):
                        key = "unknown"
                    elif clearance is not None and clearance[i, j] < getattr(planner, "min_clearance_m", 0):
                        key = "below_clearance"
                    else:
                        key = "reachable" if bool(reachable[i, j]) else "disconnected"
                    counts[key] += 1
            self.last_target_sampling["in_range_center_cells"] = counts
            self.last_target_sampling["obstacle_map_mode"] = self.obstacle_map_mode
            logger.warning(
                f"Grasp approach sampling failed: target_xy=({px:.3f},{py:.3f}) "
                f"range={distance_range} reachable_cells={len(xs)} "
                f"nearest_reachable_m={nearest_reachable_m:.3f} rejected={rejected}"
            )
        # Sensor-map replay inputs for inspection as well as manipulation.
        # Unique files preserve repeated failures; no private simulator state.
        import json
        import os
        import time
        from pathlib import Path

        evidence_dir = os.environ.get("EMET_EQA_EPISODE_DIR")
        if evidence_dir:
            directory = Path(evidence_dir) / "navigation"
            directory.mkdir(parents=True, exist_ok=True)
            stem = directory / f"failed_approach_{time.time_ns()}"
            np.savez_compressed(
                stem.with_suffix(".npz"),
                obstacles=obstacles.detach().cpu().numpy(),
                explored=explored.detach().cpu().numpy(),
                reachable=reachable.detach().cpu().numpy(),
                reachable_ij=selected_targets.detach().cpu().numpy(),
                reachable_xy=np.asarray([planner.to_xy([int(i), int(j)]) for i, j in selected_targets]),
                grid_resolution_m=float(self.voxel_map.grid_resolution),
                target_xy=np.asarray([px, py]),
                start_xy=np.asarray([float(start[0]), float(start[1])]),
                distance_range=np.asarray(distance_range if distance_range is not None else [], dtype=float),
                require_planar_visibility=bool(require_planar_visibility),
                exploration=bool(exploration),
                clearance_m=np.asarray(getattr(planner, "_clearance_m", None), dtype=float),
                min_clearance_m=float(getattr(planner, "min_clearance_m", 0.0)),
            )
            stem.with_suffix(".json").write_text(json.dumps(self.last_target_sampling) + "\n")
        return None

    def sample_exploration(self, xyt, planner, text=None, debug=False, blocked=None):
        """
        Sample an exploration target
        """
        obstacles, explored, history_soft = self.voxel_map.get_2d_map(return_history_id=True, kernel=5)
        if self.obstacle_map_mode == "physical":
            obstacles, explored = self.get_navigation_map()
        outside_frontier = self.voxel_map.get_outside_frontier(xyt, planner)

        time_heuristics = self._time_heuristic(history_soft, outside_frontier, debug=debug)

        keyword_weight = self._frontier_keyword_weight()
        keywords: list[str] = []
        if text and keyword_weight > 0:
            from emet.memory.graph_eqa.frontier_nodes import exploration_keywords_from_text

            keywords = exploration_keywords_from_text(text)

        # Earlier VLM-cluster / semantic-alignment frontier heuristics were tried and discarded.

        from emet.memory.graph_eqa.frontier_nodes import _as_bool_numpy

        unexplored = _as_bool_numpy(outside_frontier) & ~_as_bool_numpy(explored)

        alignments_heuristics = None
        total_heuristics = np.asarray(time_heuristics, dtype=np.float64)
        if keywords:
            from emet.memory.graph_eqa.frontier_nodes import keyword_score_map

            kw_scores = keyword_score_map(
                unexplored,
                getattr(self.voxel_map, "image_descriptions", None),
                keywords,
            )
            if float(kw_scores.max()) > 0:
                kw_norm = kw_scores / float(kw_scores.max())
                alignments_heuristics = kw_norm
                total_heuristics = total_heuristics + keyword_weight * kw_norm

        # SigLIP activation sampling: bias frontiers toward unexplored cells adjacent to
        # observations whose SigLIP features align with the query. Complements caption keyword
        # overlap (which is partial and misses mislabeled objects) and works even when keyword
        # extraction is empty. No-ops without a live SigLIP encoder (clean GraphEQA baseline).
        sig_norm = self._siglip_activation_map(text, unexplored)
        if sig_norm is not None:
            siglip_weight = self._frontier_siglip_weight()
            if siglip_weight > 0:
                alignments_heuristics = (
                    sig_norm if alignments_heuristics is None else np.maximum(alignments_heuristics, sig_norm)
                )
                total_heuristics = total_heuristics + siglip_weight * sig_norm

        rounded_heuristics = np.ceil(total_heuristics * 200) / 200
        # Apply exclusions in the final fallback too, before selecting its maximum.
        for xy in blocked or ():
            i, j = planner.to_pt(xy)
            if 0 <= i < rounded_heuristics.shape[0] and 0 <= j < rounded_heuristics.shape[1]:
                rounded_heuristics[i, j] = -np.inf
        if not np.isfinite(rounded_heuristics).any():
            return None, time_heuristics, alignments_heuristics, total_heuristics
        max_heuristic = rounded_heuristics.max()
        indices = np.column_stack(np.where(rounded_heuristics == max_heuristic))
        closest_index = np.argmin(np.linalg.norm(indices - np.asarray(planner.to_pt(xyt)), axis=-1))
        index = indices[closest_index]
        if debug:
            from matplotlib import pyplot as plt

            plt.subplot(221)
            plt.imshow(obstacles.int() * 5 + outside_frontier.int() * 10)
            plt.subplot(222)
            plt.imshow(explored.int() * 5)
            plt.subplot(223)
            plt.imshow(total_heuristics)
            plt.scatter(index[1], index[0], s=15, c="g")
            plt.subplot(224)
            plt.imshow(history_soft)
            plt.scatter(index[1], index[0], s=15, c="g")
            plt.show()
        return index, time_heuristics, alignments_heuristics, total_heuristics

    def _siglip_activation_map(self, text, frontier_mask, radius_cells: int = 10, min_similarity: float = 0.20):
        """2D SigLIP-activation heuristic over the frontier (``None`` if unavailable).

        Scatters per-observed-point cosine similarity to *text* onto the 2D grid, spreads it to
        the ``radius_cells`` neighborhood (so unexplored frontier cells next to a strong match are
        boosted), keeps only the most-aligned region, and normalizes to ``[0, 1]``. Caption-
        independent, so it heads toward a basket that was captioned "decorative plant".

        Gated by ``min_similarity``: SigLIP cosine has a high floor (most points ~0.1), so without
        an absolute threshold a max-normalize turns floor noise into a spurious bias that perturbs
        the trajectory. The heuristic stays inert (returns ``None``) unless something genuinely
        matches near the frontier, so it only redirects exploration on a real visual hint.
        """
        if not text:
            return None
        vm = self.voxel_map
        if getattr(vm, "encoder", None) is None:
            return None
        if not hasattr(vm, "find_alignment_over_model"):
            return None
        try:
            alignments = vm.find_alignment_over_model(text)
        except Exception:
            return None
        if alignments is None:
            return None
        points, _, _, _ = vm.semantic_memory.get_pointcloud()
        if points is None:
            return None
        a = alignments.detach().cpu().squeeze().reshape(-1).numpy()
        pts = points.detach().cpu().numpy()
        if pts.shape[0] == 0 or pts.shape[0] != a.shape[0]:
            return None

        from scipy.ndimage import maximum_filter

        from emet.memory.graph_eqa.frontier_nodes import _as_bool_numpy

        res = float(vm.grid_resolution)
        origin = np.asarray(vm.grid_origin, dtype=float).reshape(-1)
        mask = _as_bool_numpy(frontier_mask)
        h, w = mask.shape
        gi = np.floor(pts[:, 0] / res + origin[0] + 0.5).astype(np.int64)
        gj = np.floor(pts[:, 1] / res + origin[1] + 0.5).astype(np.int64)
        valid = (gi >= 0) & (gi < h) & (gj >= 0) & (gj < w)
        gi, gj, av = gi[valid], gj[valid], a[valid].astype(np.float32)
        if av.size == 0:
            return None
        score = np.zeros((h, w), dtype=np.float32)
        np.maximum.at(score, (gi, gj), av)
        score = maximum_filter(score, size=int(radius_cells))
        score = score * mask
        peak = float(score.max())
        # Absolute gate: only bias the trajectory when a genuine match sits near the frontier;
        # below the floor this is noise and should not perturb keyword/time exploration.
        if peak < float(min_similarity):
            return None
        # Focus on the most-aligned frontier region (the high similarity floor would otherwise
        # light up the whole boundary).
        score[score < 0.6 * peak] = 0.0
        return score / peak

    def _frontier_siglip_weight(self) -> float:
        vm = self.voxel_map
        params = getattr(vm, "parameters", None)
        if params is not None and hasattr(params, "get"):
            blk = params.get("graph_eqa_frontier_nodes")
            if not isinstance(blk, dict):
                eqa = params.get("graph_eqa")
                if isinstance(eqa, dict):
                    blk = eqa.get("frontier_nodes")
            if isinstance(blk, dict) and blk.get("siglip_score_weight") is not None:
                return max(0.0, float(blk["siglip_score_weight"]))
        # Default: match the keyword weight so SigLIP and caption keywords contribute equally.
        return self._frontier_keyword_weight()

    def _frontier_keyword_weight(self) -> float:
        vm = self.voxel_map
        params = getattr(vm, "parameters", None)
        if params is None:
            return 1.0
        blk = None
        if hasattr(params, "get"):
            blk = params.get("graph_eqa_frontier_nodes")
            if not isinstance(blk, dict):
                eqa = params.get("graph_eqa")
                if isinstance(eqa, dict):
                    blk = eqa.get("frontier_nodes")
        if isinstance(blk, dict) and blk.get("keyword_score_weight") is not None:
            return max(0.0, float(blk["keyword_score_weight"]))
        return 1.0

    def _time_heuristic(self, history_soft, outside_frontier, time_smooth=0.1, time_threshold=10, debug=False):
        frontier = np.asarray(outside_frontier, dtype=bool)
        if frontier.any():
            history_soft = np.ma.masked_array(history_soft, ~frontier)
        else:
            # No frontier cells (e.g. empty map); avoid masking the entire grid.
            history_soft = np.asarray(history_soft, dtype=float)
        time_heuristics = history_soft.max() - history_soft
        time_heuristics[history_soft < 1] = float("inf")
        time_heuristics = 1 / (1 + np.exp(-time_smooth * (time_heuristics - time_threshold)))
        index = np.unravel_index(np.argmax(time_heuristics), history_soft.shape)
        # return index
        # debug = True
        if debug:
            # plt.clf()
            plt.title("time")
            plt.imshow(history_soft)
            plt.scatter(index[1], index[0], s=15, c="r")
            plt.show()
        return time_heuristics

    def to_pt(self, xy: tuple[float, float]) -> tuple[int, int]:
        """Converts a point from continuous, world xy coordinates to grid coordinates.

        Args:
            xy: The point in continuous xy coordinates.

        Returns:
            The point in discrete grid coordinates.
        """
        # # type: ignore to bypass mypy checking
        xy = np.array([xy[0], xy[1]], dtype=float)  # type: ignore
        if self.obstacle_map_mode == "physical":
            cell = self.voxel_map.grid.xy_to_grid_cell(xy)
            # A* treats an out-of-bounds index as occupied. Do not snap a pose
            # outside the allocated map into a seemingly reachable edge cell.
            return cell if cell is not None else (-1, -1)
        pt = self.voxel_map.xy_to_grid_coords(xy)  # type: ignore
        if pt is None:
            # Base pose can be outside the allocated grid (world vs map frame); snap for planning.
            pt_t = self.voxel_map.grid.xy_to_grid_coords_clamped(torch.tensor(xy, dtype=torch.float32))
            pt = pt_t.detach().cpu().numpy()
        return int(pt[0]), int(pt[1])

    def to_xy(self, pt: tuple[int, int]) -> tuple[float, float]:
        """Converts a point from grid coordinates to continuous, world xy coordinates.

        Args:
            pt: The point in grid coordinates.

        Returns:
            The point in continuous xy coordinates.
        """
        # # type: ignore to bypass mypy checking
        pt = np.array([pt[0], pt[1]])  # type: ignore
        xy = self.voxel_map.grid_coords_to_xy(pt)  # type: ignore
        return float(xy[0]), float(xy[1])

    def sample_navigation(
        self,
        start,
        planner,
        point,
        mode="navigation",
        *,
        blocked=None,
        require_planar_visibility=True,
        retain_heading=False,
        distance_range=None,
    ):
        plt.clf()
        if point is None:
            start_pt = self.to_pt(start)
            return None
        goal = self.sample_target_point(
            start,
            point,
            planner,
            exploration=mode != "navigation",
            blocked=blocked,
            require_planar_visibility=require_planar_visibility,
            retain_heading=retain_heading,
            distance_range=distance_range,
        )
        logger.debug("sample_navigation point=%s goal=%s", point, goal)
        obstacles, explored = self.get_navigation_map()
        plt.imshow(obstacles)
        start_pt = self.to_pt(start)
        plt.scatter(start_pt[1], start_pt[0], s=15, c="b")
        point_pt = self.to_pt(point)
        plt.scatter(point_pt[1], point_pt[0], s=15, c="r")
        if goal is not None:
            goal_pt = self.to_pt(goal)
            plt.scatter(goal_pt[1], goal_pt[0], s=10, c="g")
        # plt.show()
        return goal

    def sample_frontier(self, planner, start_pose=None, text=None, *, blocked=None):
        if start_pose is None:
            start_pose = [0, 0, 0]
        (
            index,
            time_heuristics,
            alignments_heuristics,
            total_heuristics,
        ) = self.sample_exploration(
            start_pose,
            planner,
            text=text,
            debug=False,
            blocked=blocked,
        )

        if index is None:
            return None
        obstacles, explored = self.get_navigation_map()
        return self.voxel_map.grid_coords_to_xyt(torch.tensor([index[0], index[1]]))
