# Copyright (c) Chris Paxton 2026
#
# Licensed under the Apache License, Version 2.0 (see LICENSE in the repository root).

"""Direct-MuJoCo PandaOmron contract smoke tests."""

from __future__ import annotations

import numpy as np
import pytest

from emet.controller.manipulation.wbc_profiles import pandaomron_sim_profile
from emet.rl.manipulation.wbc_env import WbcGymEnv, WbcPerturbation
from emet.rl.manipulation.wbc_pandaomron import PandaOmronWbcBackend


@pytest.mark.sim
def test_pandaomron_reset_observation_and_action_shapes():
    backend = PandaOmronWbcBackend(seed=0, base_goal_probability=0.0)
    env = WbcGymEnv(backend, horizon_s=3.0, control_dt=0.05, success_hold_s=0.1)
    observation, info = env.reset(seed=0)
    assert observation.shape == env.observation_space.shape
    assert backend.profile.action_dim == 13
    assert env.action_space.shape == (13,)
    assert info["profile_fingerprint"] == pandaomron_sim_profile().fingerprint
    env.close()


@pytest.mark.sim
def test_pandaomron_zero_servo_commands_are_finite():
    backend = PandaOmronWbcBackend(seed=0, base_goal_probability=0.0)
    env = WbcGymEnv(backend, horizon_s=3.0, control_dt=0.05, success_hold_s=0.1)
    env.reset(seed=0)
    for _ in range(2):
        observation, reward, terminated, truncated, info = env.step(np.zeros(env.action_space.shape))
        assert np.isfinite(observation).all()
        assert np.isfinite(reward)
        assert "reward_terms" in info
        if terminated or truncated:
            break
    env.close()


@pytest.mark.sim
def test_pandaomron_teacher_action_shape_and_bounds():
    backend = PandaOmronWbcBackend(seed=0, base_goal_probability=0.0)
    backend.reset(seed=0)
    action = backend.teacher_action()
    assert action.shape == (13,)
    assert np.isfinite(action).all()
    assert np.all(np.abs(action) <= 1.0)
    backend.close()


@pytest.mark.sim
def test_pregrasp_suite_replays_top_down_waypoints_at_low_torso_height():
    from scipy.spatial.transform import Rotation

    from emet.rl.manipulation.wbc_dagger import WbcSubtask, WbcTaskSuiteEnv, subtasks_from_contract

    task = WbcSubtask("pregrasp", True, False, True, 0.15, 5.0,
                      torso_range=(0.0, 0.12), arm_goal_mode="pregrasp")
    suite = WbcTaskSuiteEnv((task,), robot="pandaomron")
    try:
        assert subtasks_from_contract(suite.contract()) == (task,)
        backend = suite.envs[task.name].backend
        observation = backend.reset(seed=137)
        arm = observation.arm("right")
        rotation = Rotation.from_quat(arm.ee_target[3:]).as_matrix()
        assert rotation[2, 2] < -0.8
        assert 0.0 <= observation.torso.position[0] <= 0.12
        assert observation.base_target is None
        assert not np.allclose(arm.ee_pose, arm.ee_target)
        assert not backend._posture_blocked()
        assert backend.reset(seed=137).arm("right").ee_target == arm.ee_target
    finally:
        suite.close()


@pytest.mark.sim
def test_pinch_hold_moves_the_fingers_before_reporting_a_settled_reach():
    backend = PandaOmronWbcBackend(
        seed=137, base_goal_probability=0.0, torso_range=(0.0, 0.12),
        arm_goal_mode="pinch_hold",
    )
    env = WbcGymEnv(backend, horizon_s=5.0, control_dt=0.05)
    try:
        env.reset(seed=137)
        opened = backend.data.qpos[backend._grip_q].copy()
        _, _, terminated, _, info = env.step(backend.teacher_action())
        assert info["goal_ready"] is False
        assert info["success"] is False and not terminated
        for _ in range(80):
            _, _, terminated, truncated, info = env.step(backend.teacher_action())
            if terminated or truncated:
                break
        assert info["goal_ready"] and info["success"] and terminated
        measured = backend.data.qpos[backend._grip_q]
        assert np.all(np.abs(measured) < np.abs(opened))
        np.testing.assert_allclose(measured, backend._grip_command, atol=0.003)
    finally:
        env.close()


@pytest.mark.sim
def test_pandaomron_reports_measured_contact_state():
    backend = PandaOmronWbcBackend(seed=0, base_goal_probability=0.0)
    observation = backend.reset(seed=0)
    arm = observation.arm("right")
    assert arm.contact is not None
    assert arm.contact.source == "ft_sensor"
    assert len(arm.contact.wrench) == 6
    assert np.isfinite(arm.contact.wrench).all()
    assert arm.gripper is not None
    assert len(arm.gripper.force) == 2
    assert np.isfinite(arm.gripper.force).all()
    backend.close()


def test_robocasa_target_and_base_frames_share_the_reset_origin():
    from emet.rl.manipulation.wbc_robocasa_panda import RoboCasaPandaBackend

    backend = RoboCasaPandaBackend(None, base_backoff=0.0)
    backend._origin_xy = np.asarray((1.0, 2.0))
    backend._origin_yaw = np.pi / 2
    backend._world_base_pose = lambda: (2.0, 2.0, np.pi / 2)  # type: ignore[method-assign]
    assert np.allclose(backend._base_pose(), (0.0, -1.0, 0.0), atol=1e-9)
    local = backend._local_pose((2.0, 2.0, 1.0, 1.0, 0.0, 0.0, 0.0))
    assert np.allclose(local[:3], (0.0, -1.0, 1.0), atol=1e-9)
    world, _ = backend._world_pose(local)
    assert np.allclose(world, (2.0, 2.0, 1.0), atol=1e-9)


@pytest.mark.sim
def test_pandaomron_env_reports_contact_availability():
    backend = PandaOmronWbcBackend(seed=0, base_goal_probability=0.0)
    env = WbcGymEnv(backend, horizon_s=3.0, control_dt=0.05, success_hold_s=0.1)
    _, info = env.reset(seed=0)
    assert info["contact_state_available"] is True
    _, _, _, _, info = env.step(np.zeros(env.action_space.shape))
    assert info["contact_state_available"] is True
    assert np.isfinite(info["contact_force"])
    assert np.isfinite(info["hand_contact_force"])
    env.close()


@pytest.mark.sim
def test_pandaomron_payload_mass_changes_measured_wrench():
    baseline = PandaOmronWbcBackend(seed=0, base_goal_probability=0.0)
    baseline_observation = baseline.reset(seed=0)
    baseline_wrench = abs(float(baseline_observation.arm("right").contact.wrench[2]))
    baseline.close()

    loaded = PandaOmronWbcBackend(seed=0, base_goal_probability=0.0, torso_range=(0.20, 0.32))
    loaded.set_perturbation(WbcPerturbation(payload_mass=1.0, payload_com=(0.01, 0.0, 0.0), gripper_close=True))
    observation = loaded.reset(seed=0)
    loaded_wrench = abs(float(observation.arm("right").contact.wrench[2]))
    assert loaded.model.body_mass[loaded._payload_body] == pytest.approx(1.0)
    assert loaded.model.body_ipos[loaded._payload_body] == pytest.approx((0.01, 0.0, 0.0))
    assert loaded_wrench > baseline_wrench + 2.0
    action = loaded.teacher_action()
    assert action[-2] < -0.5
    assert action[-1] > 0.5
    loaded.set_perturbation(None)
    loaded.reset(seed=0)
    assert loaded.model.body_mass[loaded._payload_body] == pytest.approx(1e-9)
    assert loaded.model.body_ipos[loaded._payload_body] == pytest.approx((0.0, 0.0, 0.0))
    loaded.close()


@pytest.mark.sim
def test_turn_in_place_teacher_holds_chassis_xy_across_signed_goals():
    from emet.rl.manipulation.wbc_dagger import WbcSubtask, WbcTaskSuiteEnv, evaluate_suite

    task = WbcSubtask("turn_in_place", False, True, False, 0.0, 8.0, "turn_in_place")
    env = WbcTaskSuiteEnv((task,), robot="pandaomron")
    try:
        headings = []
        for seed in range(10000, 10012):
            env.reset(seed=seed, options={"subtask": task.name})
            backend = env.envs[task.name].backend
            x, y, yaw = backend._base_pose()
            tx, ty, tyaw = backend._target_base
            np.testing.assert_allclose([tx, ty], [x, y])
            headings.append(np.arctan2(np.sin(tyaw - yaw), np.cos(tyaw - yaw)))
        assert min(headings) < 0 < max(headings)
        result = evaluate_suite(env, None, teacher=True, episodes_per_task=12, seed=10000)[task.name]
        assert result["success_rate"] == 1.0
        assert result["peak_xy_drift_m"] < 0.04
    finally:
        env.close()
