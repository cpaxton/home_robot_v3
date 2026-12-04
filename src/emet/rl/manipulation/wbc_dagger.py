# Copyright (c) Chris Paxton 2026
#
# Licensed under the Apache License, Version 2.0 (see LICENSE in the repository root).

"""DAgger over the whole-body contract subtask suite.

The privileged teacher runs only during collection: it labels the states the
current actor actually visits. The exported actor sees the contract
observation only. Subtasks are arm-only, base-only, and combined base+arm.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from emet.controller.manipulation.wbc_robots import get_wbc_robot
from emet.rl.manipulation.wbc_backends import make_wbc_backend
from emet.rl.manipulation.wbc_env import WbcGymEnv, WbcPerturbation
from emet.rl.manipulation.wbc_hard_cases import hard_case_split, load_hard_cases
from emet.rl.manipulation.wbc_training import (
    WbcActorCritic,
    WbcPPO,
    WbcPPOConfig,
    collect_teacher_data,
)

# Tracking quality is measured over the last half-second at 20 Hz after the
# first successful step (or the last half-second of a failed episode). A
# successful episode's single final step is almost always inside the success
# tolerance, so the settled window is what distinguishes a clean reach from a
# transient near-tolerance success.
TRACKING_WINDOW_STEPS = 10


@dataclass(frozen=True)
class WbcSubtask:
    """One task distribution in the DAgger suite."""

    name: str
    arm_goal: bool
    base_goal: bool
    hold_base: bool
    target_range: float
    horizon_s: float
    base_goal_mode: str = "forward"
    weight: float = 1.0
    active_arms: tuple[str, ...] | None = None
    payload_mass_range: tuple[float, float] = (0.0, 0.0)
    gripper_close: bool = False
    torso_range: tuple[float, float] | None = None
    arm_goal_mode: str = "joint"

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("subtask name must be non-empty")
        if not self.arm_goal and not self.base_goal:
            raise ValueError(f"{self.name} must enable an arm or base goal")
        if self.arm_goal and (not np.isfinite(self.target_range) or self.target_range <= 0):
            raise ValueError(f"{self.name} target_range must be positive")
        if not np.isfinite(self.horizon_s) or self.horizon_s <= 0:
            raise ValueError(f"{self.name} horizon must be positive")
        if self.base_goal_mode not in {"forward", "any", "turn_in_place"}:
            raise ValueError(f"{self.name} has invalid base_goal_mode")
        if self.arm_goal_mode not in {"joint", "pregrasp", "pinch_hold"}:
            raise ValueError(f"{self.name} has invalid arm_goal_mode")
        if self.arm_goal_mode != "joint" and (self.base_goal or not self.arm_goal or not self.hold_base):
            raise ValueError(f"{self.name} {self.arm_goal_mode} requires an arm goal and a held base")
        if not np.isfinite(self.weight) or self.weight <= 0:
            raise ValueError(f"{self.name} weight must be positive")
        if self.active_arms is not None:
            if not self.active_arms or any(not str(name) for name in self.active_arms):
                raise ValueError(f"{self.name} active_arms must be non-empty arm names")
            if len(set(self.active_arms)) != len(self.active_arms):
                raise ValueError(f"{self.name} active_arms must be unique")
        if len(self.payload_mass_range) != 2:
            raise ValueError(f"{self.name} payload_mass_range must contain two values")
        low, high = (float(v) for v in self.payload_mass_range)
        if not np.isfinite([low, high]).all() or low < 0 or low > high:
            raise ValueError(f"{self.name} payload_mass_range must be finite and ordered")
        if not isinstance(self.gripper_close, bool):
            raise ValueError(f"{self.name} gripper_close must be a bool")
        if self.torso_range is not None:
            if len(self.torso_range) != 2:
                raise ValueError(f"{self.name} torso_range must contain two values")
            low, high = (float(v) for v in self.torso_range)
            if not np.isfinite([low, high]).all() or low > high:
                raise ValueError(f"{self.name} torso_range must be finite and ordered")


def default_subtasks(robot: str = "innate_mars") -> tuple[WbcSubtask, ...]:
    """Core suite: arm-only, base-only, and combined base+arm.

    Stretch's underdamped position-servo wrists need a longer reach window;
    the Mars protocol is unchanged so earlier results stay comparable. Robots
    with two arms use single-arm subtasks: a simultaneous ten-plus-DOF reach is
    a much harder imitation target than either arm alone.
    """
    robot = get_wbc_robot(robot).name
    if robot in {"sourccey", "rby1"}:
        return (
            WbcSubtask("arm_left", True, False, True, 0.15, 3.0, "forward", 0.15, ("left",)),
            WbcSubtask("arm_right", True, False, True, 0.15, 3.0, "forward", 0.15, ("right",)),
            WbcSubtask("base", False, True, False, 0.0, 5.0, "forward", 0.1),
            WbcSubtask("combined_left", True, True, False, 0.15, 5.0, "forward", 0.3, ("left",)),
            WbcSubtask("combined_right", True, True, False, 0.15, 5.0, "forward", 0.3, ("right",)),
        )
    if robot == "innate_mars":
        return (
            WbcSubtask("arm", True, False, True, 0.15, 3.0, "forward", 0.4),
            WbcSubtask("base", False, True, False, 0.0, 5.0, "forward", 0.2),
            WbcSubtask("combined", True, True, False, 0.15, 5.0, "forward", 0.4),
        )
    # Stretch and PandaOmron: the combined task is the weak gate, so give it
    # most of the collection budget while retaining arm/base rehearsal.
    return (
        WbcSubtask("arm", True, False, True, 0.15, 5.0, "forward", 0.25),
        WbcSubtask("base", False, True, False, 0.0, 5.0, "forward", 0.15),
        WbcSubtask("combined", True, True, False, 0.15, 8.0, "forward", 0.6),
    )


def contact_subtasks(robot: str = "pandaomron") -> tuple[WbcSubtask, ...]:
    """Contact/payload curriculum for robots with an inertial payload body.

    The free-space suite stays the default so promoted checkpoints keep their
    stored contract. This suite adds a wide posture and a closed-gripper carry
    task whose payload load is visible only through measured wrench/torque and
    finger force, not through the observation.
    """
    robot = get_wbc_robot(robot).name
    if robot == "stretch":
        return (
            WbcSubtask("arm", True, False, True, 0.15, 5.0, "forward", 0.15),
            WbcSubtask("base", False, True, False, 0.0, 5.0, "forward", 0.05),
            WbcSubtask("combined", True, True, False, 0.15, 8.0, "forward", 0.2),
            WbcSubtask("wide_arm", True, False, True, 0.55, 8.0, "forward", 0.2),
            WbcSubtask(
                "carry_easy",
                True,
                False,
                True,
                0.10,
                6.0,
                "forward",
                0.2,
                payload_mass_range=(0.2, 0.4),
                gripper_close=True,
            ),
            WbcSubtask(
                "carry_medium",
                True,
                False,
                True,
                0.15,
                7.0,
                "forward",
                0.2,
                payload_mass_range=(0.1, 0.6),
                gripper_close=True,
            ),
            WbcSubtask(
                "carry",
                True,
                True,
                False,
                0.35,
                8.0,
                "forward",
                0.2,
                payload_mass_range=(0.05, 0.8),
                gripper_close=True,
            ),
        )
    if robot != "pandaomron":
        raise ValueError(f"no contact curriculum for {robot!r}")
    return (
        WbcSubtask("arm", True, False, True, 0.15, 5.0, "forward", 0.15),
        WbcSubtask("base", False, True, False, 0.0, 5.0, "forward", 0.05),
        WbcSubtask("combined", True, True, False, 0.15, 8.0, "forward", 0.15),
        WbcSubtask(
            "wide_arm",
            True,
            False,
            True,
            0.55,
            8.0,
            "forward",
            0.15,
            torso_range=(0.12, 0.32),
        ),
        WbcSubtask(
            "carry_easy",
            True,
            False,
            True,
            0.10,
            6.0,
            "forward",
            0.2,
            payload_mass_range=(0.4, 0.6),
            gripper_close=True,
            torso_range=(0.24, 0.26),
        ),
        WbcSubtask(
            "carry_medium",
            True,
            False,
            True,
            0.15,
            7.0,
            "forward",
            0.2,
            payload_mass_range=(0.2, 1.0),
            gripper_close=True,
            torso_range=(0.20, 0.30),
        ),
        WbcSubtask(
            "carry",
            True,
            True,
            False,
            0.35,
            8.0,
            "forward",
            0.2,
            payload_mass_range=(0.1, 1.2),
            gripper_close=True,
            torso_range=(0.15, 0.32),
        ),
    )


def subtasks_from_contract(contract: dict[str, Any]) -> tuple[WbcSubtask, ...]:
    """Reconstruct a task suite from a checkpoint contract.

    Evaluators must use the stored contract instead of silently rebuilding the
    default suite: a checkpoint trained with a different target range, base-goal
    probability, or hold-base setting would otherwise be evaluated on a task it
    never saw.
    """
    if not isinstance(contract, dict):
        raise ValueError("checkpoint contract must be a mapping")
    if int(contract.get("schema_version", 0)) != 1:
        raise ValueError(f"unsupported checkpoint contract schema: {contract.get('schema_version')!r}")
    raw_tasks = contract.get("subtasks")
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise ValueError("checkpoint contract has no subtasks")
    tasks: list[WbcSubtask] = []
    for raw in raw_tasks:
        if not isinstance(raw, dict):
            raise ValueError("checkpoint contract subtask must be a mapping")
        try:
            task = WbcSubtask(
                name=str(raw["name"]),
                arm_goal=bool(raw["arm_goal"]),
                base_goal=bool(raw["base_goal"]),
                hold_base=bool(raw["hold_base"]),
                target_range=float(raw["target_range"]),
                horizon_s=float(raw["horizon_s"]),
                base_goal_mode=str(raw["base_goal_mode"]),
                weight=float(raw["weight"]),
                active_arms=None if raw.get("active_arms") is None else tuple(str(v) for v in raw["active_arms"]),
                payload_mass_range=tuple(float(v) for v in raw.get("payload_mass_range", (0.0, 0.0))),
                gripper_close=bool(raw.get("gripper_close", False)),
                torso_range=None if raw.get("torso_range") is None else tuple(float(v) for v in raw["torso_range"]),
                arm_goal_mode=str(raw.get("arm_goal_mode", "joint")),
            )
        except KeyError as exc:
            raise ValueError(f"checkpoint contract subtask is missing {exc.args[0]!r}") from exc
        tasks.append(task)
    if len({task.name for task in tasks}) != len(tasks):
        raise ValueError("checkpoint contract has duplicate subtask names")
    return tuple(tasks)


class WbcTaskSuiteEnv(gym.Env):
    """Sample one subtask environment per episode and preserve its identity."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        subtasks: tuple[WbcSubtask, ...] | None = None,
        *,
        robot: str = "innate_mars",
        seed: int = 0,
        control_dt: float = 0.05,
        success_hold_s: float = 0.25,
        collision_force_n: float = 10.0,
        hard_cases: Sequence[Any] = (),
        hard_case_probability: float = 0.0,
    ) -> None:
        robot = get_wbc_robot(robot).name
        if subtasks is None:
            subtasks = default_subtasks(robot)
        if not subtasks:
            raise ValueError("at least one subtask is required")
        names = [task.name for task in subtasks]
        if len(set(names)) != len(names):
            raise ValueError("duplicate subtask names")
        if not 0.0 <= float(hard_case_probability) <= 1.0:
            raise ValueError("hard_case_probability must be in [0, 1]")
        for task in subtasks:
            if task.base_goal_mode == "turn_in_place" and (robot != "pandaomron" or not task.base_goal or task.hold_base):
                raise ValueError("turn_in_place requires an enabled PandaOmron base goal")
            if (task.payload_mass_range[1] > 0 or task.gripper_close) and robot not in {"pandaomron", "stretch"}:
                raise ValueError(f"payload and gripper perturbations are unsupported for {robot}")
            if task.torso_range is not None and robot != "pandaomron":
                raise ValueError(f"torso perturbations are unsupported for {robot}")
            if task.arm_goal_mode != "joint" and robot != "pandaomron":
                raise ValueError(f"arm_goal_mode={task.arm_goal_mode} is unsupported for {robot}")
        self.robot = robot
        self.control_dt = float(control_dt)
        self.success_hold_s = float(success_hold_s)
        self.collision_force_n = float(collision_force_n)
        self.hard_cases = tuple(hard_cases)
        self.hard_case_probability = float(hard_case_probability)
        self.subtasks = tuple(subtasks)
        self.names = tuple(task.name for task in subtasks)
        self.weights = np.asarray([task.weight for task in subtasks], dtype=np.float64)
        self.weights /= self.weights.sum()
        self.envs: dict[str, WbcGymEnv] = {}
        for index, task in enumerate(self.subtasks):
            kwargs: dict[str, Any] = {
                "seed": seed + index,
                "control_dt": control_dt,
                "target_range": task.target_range,
                "arm_goal_probability": float(task.arm_goal),
                "base_goal_probability": float(task.base_goal),
                "base_goal_mode": task.base_goal_mode,
            }
            if task.active_arms is not None:
                kwargs["active_arms"] = task.active_arms
            if task.torso_range is not None and robot == "pandaomron":
                kwargs["torso_range"] = task.torso_range
            if task.arm_goal_mode != "joint":
                kwargs["arm_goal_mode"] = task.arm_goal_mode
            backend = make_wbc_backend(robot, sim="mujoco", **kwargs)
            self.envs[task.name] = WbcGymEnv(
                backend,
                horizon_s=task.horizon_s,
                control_dt=control_dt,
                success_hold_s=success_hold_s,
                collision_force_n=collision_force_n,
                hold_base=task.hold_base,
            )
        first = next(iter(self.envs.values()))
        self.action_space = first.action_space
        self.observation_space = first.observation_space
        if any(
            not np.array_equal(env.action_space.low, self.action_space.low)
            or not np.array_equal(env.action_space.high, self.action_space.high)
            or env.observation_space.shape != self.observation_space.shape
            for env in self.envs.values()
        ):
            raise ValueError("subtask environments must share observation/action contracts")
        self.active_name: str | None = None

    def contract(self) -> dict[str, Any]:
        """Task contract stored with a checkpoint and checked by evaluators."""
        return {
            "schema_version": 1,
            "robot": self.robot,
            "control_dt": self.control_dt,
            "success_hold_s": self.success_hold_s,
            "collision_force_n": self.collision_force_n,
            "subtasks": [asdict(task) for task in self.subtasks],
        }

    @property
    def profile(self):
        """Shared contract profile; all subtask environments must match it."""
        return next(iter(self.envs.values())).profile

    @property
    def active(self) -> WbcGymEnv:
        if self.active_name is None:
            raise RuntimeError("reset the suite before accessing the active environment")
        return self.envs[self.active_name]

    def teacher_action(self) -> np.ndarray:
        return self.active.backend.teacher_action()

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        forced = None if options is None else options.get("subtask")
        if forced is not None:
            if forced not in self.envs:
                raise ValueError(f"unknown subtask: {forced!r}")
            name = str(forced)
        else:
            index = int(self.np_random.choice(len(self.names), p=self.weights))
            name = self.names[index]
        self.active_name = name
        task = next(task for task in self.subtasks if task.name == name)
        perturbation = None
        if task.payload_mass_range[1] > 0 or task.gripper_close:
            mass = float(self.np_random.uniform(task.payload_mass_range[0], task.payload_mass_range[1]))
            perturbation = WbcPerturbation(
                payload_mass=mass,
                gripper_close=task.gripper_close,
            )
        setter = getattr(self.envs[name].backend, "set_perturbation", None)
        if setter is not None:
            setter(perturbation)
        observation, info = self.envs[name].reset(seed=seed)
        use_hard_case = options is None or options.get("hard_case", True) is not False
        if use_hard_case and self.hard_cases and self.np_random.random() < self.hard_case_probability:
            task = next(task for task in self.subtasks if task.name == name)
            active_arms = set(task.active_arms or ())
            candidates = (
                []
                if not task.arm_goal
                else [
                    case for case in self.hard_cases if not active_arms or str(getattr(case, "arm", "")) in active_arms
                ]
            )
            if candidates:
                case = candidates[int(self.np_random.integers(len(candidates)))]
                loaded = self.envs[name].load_hard_case(case)
                if loaded is not None:
                    observation, hard_info = loaded
                    info = {**info, **hard_info, "hard_case": getattr(case, "name", "")}
        return observation, {**info, "subtask": name}

    def step(self, action):
        if self.active_name is None:
            raise RuntimeError("reset required")
        observation, reward, terminated, truncated, info = self.active.step(action)
        return observation, reward, terminated, truncated, {**info, "subtask": self.active_name}

    def close(self) -> None:
        for env in self.envs.values():
            env.close()


def _cap_dataset(
    observations: np.ndarray,
    actions: np.ndarray,
    limit: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly subsample an aggregated DAgger buffer to bound BC cost."""
    if len(observations) <= limit:
        return observations, actions
    rng = np.random.default_rng(seed)
    index = np.sort(rng.choice(len(observations), size=limit, replace=False))
    return observations[index], actions[index]


def collect_dagger_data(
    env: WbcTaskSuiteEnv,
    policy: WbcActorCritic,
    *,
    steps: int,
    seed: int = 0,
    noise_std: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Run the actor and label every visited state with the teacher action."""
    if type(steps) is not int or steps < 1:
        raise ValueError("dagger steps must be positive")
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be nonnegative")
    device = next(policy.parameters()).device
    rng = np.random.default_rng(seed)
    episode = 0
    observation, _ = env.reset(seed=seed + episode)
    observations, actions = [], []
    counts = dict.fromkeys(env.names, 0)
    for _ in range(steps):
        with torch.no_grad():
            action = (
                policy.deterministic_action(
                    torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
                )[0]
                .cpu()
                .numpy()
            )
        if noise_std:
            action = np.clip(action + rng.normal(0.0, noise_std, size=action.shape), -1.0, 1.0)
        teacher = np.asarray(env.teacher_action(), dtype=np.float32)
        observations.append(observation)
        actions.append(teacher)
        counts[env.active_name] += 1
        observation, _, terminated, truncated, _ = env.step(action.astype(np.float32))
        if terminated or truncated:
            episode += 1
            observation, _ = env.reset(seed=seed + episode)
    return np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.float32), counts


@torch.no_grad()
def evaluate_suite(
    env: WbcTaskSuiteEnv,
    policy: WbcActorCritic | None,
    *,
    episodes_per_task: int = 10,
    seed: int = 0,
    teacher: bool = False,
) -> dict[str, Any]:
    """Evaluate each subtask separately; ``teacher=True`` measures the ceiling."""
    if type(episodes_per_task) is not int or episodes_per_task <= 0:
        raise ValueError("episodes_per_task must be positive")
    device = None if policy is None else next(policy.parameters()).device
    results: dict[str, Any] = {}
    all_returns, all_success = [], []
    all_contact_available, all_contact_steps = 0, 0
    all_collisions, all_tracking, all_durations = [], [], []
    all_tracking_final, all_tracking_settled_max, all_tracking_episode_max = [], [], []
    all_collision_measured: list[bool] = []
    for name in env.names:
        returns, successes, lengths = [], [], []
        collisions, tracking_errors, durations = [], [], []
        tracking_final, tracking_settled_max, tracking_episode_max = [], [], []
        collision_measured = True
        contact_available, contact_steps = 0, 0
        turn_metrics = name == "turn_in_place"
        peak_drift = final_yaw_error = 0.0
        control_dt = float(env.envs[name].control_dt)
        for episode in range(episodes_per_task):
            observation, _ = env.reset(
                seed=seed + episode,
                options={"subtask": name, "hard_case": False},
            )
            total, steps, success = 0.0, 0, False
            collision = False
            collision_is_measured = True
            pos_errors: list[float] = []
            first_success_index: int | None = None
            info: dict = {}
            done = False
            while not done:
                if teacher:
                    action = env.teacher_action()
                else:
                    assert policy is not None
                    action = (
                        policy.deterministic_action(
                            torch.as_tensor(observation, dtype=torch.float32, device=device).unsqueeze(0)
                        )[0]
                        .cpu()
                        .numpy()
                    )
                observation, reward, terminated, truncated, info = env.step(action)
                total += float(reward)
                steps += 1
                contact_steps += 1
                contact_available += bool(info.get("contact_state_available", False))
                collision |= bool(info.get("collision", False))
                collision_is_measured &= bool(info.get("collision_measured", True))
                collision_measured &= bool(info.get("collision_measured", False))
                reward_terms = info.get("reward_terms", {})
                if turn_metrics:
                    peak_drift = max(peak_drift, reward_terms["base_xy_err"])
                pos_error = float(reward_terms.get("pos_err", float("nan")))
                if np.isfinite(pos_error):
                    pos_errors.append(pos_error)
                if info.get("success", False) and first_success_index is None:
                    first_success_index = max(0, len(pos_errors) - 1)
                success |= bool(info.get("success", False))
                done = bool(terminated or truncated)
            if turn_metrics:
                final_yaw_error = max(final_yaw_error, reward_terms["base_heading_err"])
            elapsed = float(info.get("elapsed_s", steps * control_dt))
            settled_errors = pos_errors if first_success_index is None else pos_errors[first_success_index:]
            settled = settled_errors[-TRACKING_WINDOW_STEPS:]
            returns.append(total)
            successes.append(float(success))
            lengths.append(steps)
            collisions.append(int(collision))
            collision_measured_episode = bool(collision_is_measured)
            collision_measured = collision_measured and collision_measured_episode
            tracking_errors.append(float(np.mean(settled)) if settled else float("inf"))
            tracking_final.append(pos_errors[-1] if pos_errors else float("inf"))
            tracking_settled_max.append(max(settled) if settled else float("inf"))
            tracking_episode_max.append(max(pos_errors) if pos_errors else float("inf"))
            durations.append(elapsed if np.isfinite(elapsed) else steps * control_dt)
        results[name] = {
            "episodes": float(episodes_per_task),
            "success_rate": float(np.mean(successes)),
            "mean_return": float(np.mean(returns)),
            "mean_steps": float(np.mean(lengths)),
            "collisions": int(sum(collisions)) if collision_measured else None,
            "collision_measured": bool(collision_measured),
            "tracking_error_m": float(np.mean(tracking_errors)),
            "tracking_error_max_m": float(max(tracking_settled_max)),
            "tracking_error_final_m": float(np.mean(tracking_final)),
            "tracking_error_settled_max_m": float(max(tracking_settled_max)),
            "tracking_error_episode_max_m": float(max(tracking_episode_max)),
            "duration_s": float(np.mean(durations)),
            "contact_state_rate": float(contact_available / max(contact_steps, 1)),
        }
        if turn_metrics:
            results[name].update(peak_xy_drift_m=peak_drift, max_final_yaw_error_rad=final_yaw_error)
        all_returns.extend(returns)
        all_success.extend(successes)
        all_contact_available += contact_available
        all_contact_steps += contact_steps
        all_collisions.extend(collisions)
        all_tracking.extend(tracking_errors)
        all_tracking_final.extend(tracking_final)
        all_tracking_settled_max.extend(tracking_settled_max)
        all_tracking_episode_max.extend(tracking_episode_max)
        all_collision_measured.append(bool(collision_measured))
        all_durations.extend(durations)
    results["aggregate"] = {
        "episodes": float(len(all_returns)),
        "success_rate": float(np.mean(all_success)),
        "mean_return": float(np.mean(all_returns)),
        "collisions": int(sum(all_collisions)) if all(all_collision_measured) else None,
        "collision_measured": bool(all(all_collision_measured)),
        "tracking_error_m": float(np.mean(all_tracking)),
        "tracking_error_max_m": float(max(all_tracking_settled_max)),
        "tracking_error_final_m": float(np.mean(all_tracking_final)),
        "tracking_error_settled_max_m": float(max(all_tracking_settled_max)),
        "tracking_error_episode_max_m": float(max(all_tracking_episode_max)),
        "duration_s": float(np.mean(all_durations)),
        "contact_state_rate": float(all_contact_available / max(all_contact_steps, 1)),
    }
    return results


def _selection_score(evaluation: dict[str, Any], mode: str) -> float:
    """Rank checkpoints by aggregate or by a balance-aware score."""
    aggregate = float(evaluation["aggregate"]["success_rate"])
    if mode == "aggregate":
        return aggregate
    if mode == "balanced":
        tasks = [float(value["success_rate"]) for key, value in evaluation.items() if key != "aggregate"]
        if not tasks:
            raise ValueError("balanced selection requires per-task evaluation results")
        return aggregate + 0.25 * min(tasks)
    raise ValueError(f"unknown checkpoint selection mode: {mode!r}")


def dagger_train(
    *,
    output: str | Path,
    robot: str = "innate_mars",
    subtasks: tuple[WbcSubtask, ...] | None = None,
    init: str | Path | None = None,
    iterations: int = 4,
    teacher_steps: int = 2048,
    dagger_steps: int = 1024,
    bc_epochs: int = 200,
    bc_learning_rate: float = 1e-3,
    batch_size: int = 64,
    hidden: int = 128,
    eval_episodes: int = 10,
    max_bc_samples: int = 20000,
    selection: str = "aggregate",
    contact_curriculum: bool = False,
    seed: int = 0,
    device: str = "cpu",
    noise_std: float = 0.05,
    hard_cases: Sequence[Any] = (),
    hard_case_probability: float = 0.0,
) -> dict[str, Any]:
    """Teacher warm start, then DAgger iterations over the subtask suite."""
    if type(iterations) is not int or iterations < 0:
        raise ValueError("iterations must be nonnegative")
    if type(max_bc_samples) is not int or max_bc_samples < 1:
        raise ValueError("max_bc_samples must be positive")
    if subtasks is None:
        subtasks = contact_subtasks(robot) if contact_curriculum else default_subtasks(robot)
    if selection not in {"aggregate", "balanced"}:
        raise ValueError(f"unknown checkpoint selection mode: {selection!r}")
    output = Path(output).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    # Seed before constructing the actor; WbcPPO.train seeds only its rollouts.
    torch.manual_seed(seed)
    np.random.seed(seed)
    env = WbcTaskSuiteEnv(
        subtasks,
        robot=robot,
        seed=seed,
        hard_cases=hard_cases,
        hard_case_probability=hard_case_probability,
    )
    contract = env.contract()
    config = WbcPPOConfig(
        hidden=hidden,
        batch_size=batch_size,
        bc_kl_coefficient=0.1,
        seed=seed,
    )
    if init is None:
        policy = WbcActorCritic(env.observation_space.shape[0], env.action_space.shape[0], hidden=hidden)
        trainer = WbcPPO(policy, config, device=device)
    else:
        profile = env.envs[env.names[0]].profile
        trainer, _ = WbcPPO.load(init, profile, device=device)
        policy = trainer.policy
        config = trainer.config
    metrics_path = output / "dagger_metrics.jsonl"
    best_score = -1.0
    best_path = output / "best.pt"
    history: list[dict[str, Any]] = []

    if init is not None:
        initial = evaluate_suite(env, policy, episodes_per_task=eval_episodes, seed=seed + 10_000)
        history.append({"stage": "init_eval", **initial})
        best_score = _selection_score(initial, selection)
        trainer.save(
            best_path,
            env.envs[env.names[0]],
            metadata={"stage": "init", "contract": contract, "evaluation": initial},
        )
        print(
            f"DAgger init_eval aggregate={initial['aggregate']['success_rate']:.2f} score={best_score:.2f}",
            flush=True,
        )

    teacher_evaluation = evaluate_suite(
        env,
        None,
        episodes_per_task=eval_episodes,
        seed=seed + 20_000,
        teacher=True,
    )
    history.append({"stage": "teacher_eval", **teacher_evaluation})
    print(
        f"DAgger teacher_eval aggregate={teacher_evaluation['aggregate']['success_rate']:.2f}",
        flush=True,
    )

    teacher_observations, teacher_actions = collect_teacher_data(env, steps=teacher_steps, seed=seed)
    dataset_observations = [teacher_observations]
    dataset_actions = [teacher_actions]
    bc_observations, bc_actions = _cap_dataset(teacher_observations, teacher_actions, max_bc_samples, seed + 1)
    bc = trainer.pretrain(
        bc_observations,
        bc_actions,
        epochs=bc_epochs,
        batch_size=batch_size,
        learning_rate=bc_learning_rate,
    )
    evaluation = evaluate_suite(env, policy, episodes_per_task=eval_episodes, seed=seed + 10_000)
    history.append({"stage": "teacher_bc", **bc, **evaluation})
    print(
        f"DAgger teacher_bc loss={bc['bc_loss']:.5f} aggregate={evaluation['aggregate']['success_rate']:.2f}",
        flush=True,
    )
    if _selection_score(evaluation, selection) >= best_score:
        best_score = _selection_score(evaluation, selection)
        trainer.save(
            best_path,
            env.envs[env.names[0]],
            metadata={"stage": "teacher_bc", "contract": contract, "evaluation": evaluation},
        )

    for iteration in range(1, iterations + 1):
        observations, actions, counts = collect_dagger_data(
            env,
            policy,
            steps=dagger_steps,
            seed=seed + iteration,
            noise_std=noise_std,
        )
        dataset_observations.append(observations)
        dataset_actions.append(actions)
        all_observations = np.concatenate(dataset_observations, axis=0)
        all_actions = np.concatenate(dataset_actions, axis=0)
        bc_observations, bc_actions = _cap_dataset(all_observations, all_actions, max_bc_samples, seed + iteration)
        bc = trainer.pretrain(
            bc_observations,
            bc_actions,
            epochs=bc_epochs,
            batch_size=batch_size,
            learning_rate=bc_learning_rate,
        )
        evaluation = evaluate_suite(env, policy, episodes_per_task=eval_episodes, seed=seed + 10_000)
        record = {
            "stage": f"dagger_{iteration}",
            "samples": int(len(all_observations)),
            "subtask_counts": counts,
            **bc,
            **evaluation,
        }
        history.append(record)
        with metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        trainer.save(
            output / f"policy_iter{iteration}.pt",
            env.envs[env.names[0]],
            metadata={**record, "contract": contract},
        )
        print(
            f"DAgger iter={iteration} samples={record['samples']} loss={bc['bc_loss']:.5f} "
            f"aggregate={evaluation['aggregate']['success_rate']:.2f} counts={counts}",
            flush=True,
        )
        score = _selection_score(evaluation, selection)
        if score >= best_score:
            best_score = score
            trainer.save(best_path, env.envs[env.names[0]], metadata={**record, "contract": contract})

    final = history[-1]
    trainer.save(output / "final.pt", env.envs[env.names[0]], metadata={**final, "contract": contract})
    (output / "dagger_report.json").write_text(json.dumps(history, indent=2, sort_keys=True) + "\n")
    env.close()
    return history


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DAgger over the WBC subtask suite")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot", default="innate_mars")
    parser.add_argument("--init", type=Path, help="profile-checked checkpoint to fine-tune from")
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--teacher-steps", type=int, default=2048)
    parser.add_argument("--dagger-steps", type=int, default=1024)
    parser.add_argument("--bc-epochs", type=int, default=200)
    parser.add_argument("--bc-learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--max-bc-samples", type=int, default=20000)
    parser.add_argument(
        "--selection",
        choices=("aggregate", "balanced"),
        default="aggregate",
        help="checkpoint ranking: aggregate success or aggregate + 0.25 * weakest subtask",
    )
    parser.add_argument(
        "--contact-curriculum",
        action="store_true",
        help="use the payload/wide-posture suite instead of the default free-space suite",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--subtasks", default=None,
        help="comma-separated suite; PandaOmron also supports turn_in_place, pregrasp, and pinch_hold",
    )
    parser.add_argument("--hard-cases", type=Path, help="JSON hard cases exported from manipulation failures")
    parser.add_argument("--hard-case-probability", type=float, default=0.0)
    args = parser.parse_args(argv)

    suite = contact_subtasks(args.robot) if args.contact_curriculum else default_subtasks(args.robot)
    tasks = {task.name: task for task in suite}
    requested = (
        list(tasks) if args.subtasks is None else [name.strip() for name in args.subtasks.split(",") if name.strip()]
    )
    if get_wbc_robot(args.robot).name == "pandaomron":
        tasks["turn_in_place"] = WbcSubtask("turn_in_place", False, True, False, 0.0, 8.0, "turn_in_place", 0.2)
        tasks["pregrasp"] = WbcSubtask(
            "pregrasp", True, False, True, 0.15, 5.0, weight=0.65,
            torso_range=(0.0, 0.12), arm_goal_mode="pregrasp",
        )
        tasks["pinch_hold"] = WbcSubtask(
            "pinch_hold", True, False, True, 0.15, 5.0, weight=0.65,
            torso_range=(0.0, 0.12), arm_goal_mode="pinch_hold",
        )
    unknown = set(requested) - set(tasks)
    if unknown:
        parser.error(f"unknown subtasks: {sorted(unknown)}")
    subtasks = tuple(tasks[name] for name in requested)
    if args.hard_case_probability < 0.0 or args.hard_case_probability > 1.0:
        parser.error("--hard-case-probability must be in [0, 1]")
    hard_cases = []
    if args.hard_cases is not None:
        if hard_case_split(args.hard_cases) != "train":
            parser.error("--hard-cases must be a file with split='train'")
        hard_cases = load_hard_cases(args.hard_cases)
        if not hard_cases:
            parser.error("--hard-cases train file contains no cases")
    if args.hard_case_probability > 0 and not hard_cases:
        parser.error("--hard-case-probability requires non-empty --hard-cases")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but torch.cuda.is_available() is false")
    print(f"DAgger device={device} robot={args.robot} subtasks={requested}", flush=True)
    dagger_train(
        output=args.output,
        robot=args.robot,
        subtasks=subtasks,
        init=args.init,
        iterations=args.iterations,
        teacher_steps=args.teacher_steps,
        dagger_steps=args.dagger_steps,
        bc_epochs=args.bc_epochs,
        bc_learning_rate=args.bc_learning_rate,
        batch_size=args.batch_size,
        hidden=args.hidden,
        eval_episodes=args.eval_episodes,
        max_bc_samples=args.max_bc_samples,
        selection=args.selection,
        contact_curriculum=args.contact_curriculum,
        seed=args.seed,
        device=device,
        noise_std=args.noise_std,
        hard_cases=hard_cases,
        hard_case_probability=args.hard_case_probability,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "WbcSubtask",
    "WbcTaskSuiteEnv",
    "collect_dagger_data",
    "dagger_train",
    "contact_subtasks",
    "default_subtasks",
    "evaluate_suite",
    "main",
    "subtasks_from_contract",
]
