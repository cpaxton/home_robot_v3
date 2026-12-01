# Copyright (c) Chris Paxton 2026
#
# Licensed under the Apache License, Version 2.0 (see LICENSE in the repository root).

"""RoboCasa Panda task-target plumbing tests (no scene construction)."""

from __future__ import annotations

import numpy as np
import pytest

from emet.rl.manipulation.wbc_robocasa_panda import RoboCasaPandaBackend


def _backend() -> RoboCasaPandaBackend:
    backend = object.__new__(RoboCasaPandaBackend)
    backend._origin_xy = np.array([1.0, 2.0], dtype=np.float64)
    backend._origin_yaw = np.pi / 2
    backend._target_base = None
    backend._teacher_phase = "arm"
    backend._gripper_target = np.array([0.04, -0.04])
    backend._force_gripper = False
    return backend


def test_base_pose_uses_the_reset_anchored_yaw():
    backend = _backend()
    backend._world_base_pose = lambda: (1.0, 3.0, np.pi)
    pose = backend._base_pose()
    np.testing.assert_allclose(pose[:2], [1.0, 0.0], atol=1e-9)
    assert pose[2] == pytest.approx(np.pi / 2)


def test_world_base_target_is_converted_to_reset_frame():
    backend = _backend()
    backend.set_world_base_target((1.0, 4.0, np.pi))
    assert backend._target_base is not None
    np.testing.assert_allclose(backend._target_base[:2], [2.0, 0.0], atol=1e-9)
    assert backend._target_base[2] == pytest.approx(np.pi / 2)
    assert backend._teacher_phase == "base"


def test_local_base_target_round_trips_and_clears():
    backend = _backend()
    backend.set_base_target((0.5, -0.2, 0.3))
    assert backend._target_base == (0.5, -0.2, 0.3)
    backend.set_base_target(None)
    assert backend._target_base is None
    assert backend._teacher_phase == "arm"


def test_scripted_gripper_target_is_forced():
    backend = _backend()
    backend.set_gripper(False)
    assert backend._force_gripper is True
    np.testing.assert_allclose(backend._gripper_target, [0.0, 0.0])
    backend.set_gripper(True)
    np.testing.assert_allclose(backend._gripper_target, [0.04, -0.04])


def test_body_twist_joint_velocity_round_trip_with_rotated_yaw_and_lever():
    from pathlib import Path

    import mujoco
    import robosuite

    xml_path = Path(robosuite.__file__).resolve().parent / "models/assets/bases/omron_mobile_base.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    backend = _backend()
    backend.model = model
    backend.data = data
    backend._base_jnt = np.asarray(
        [model.joint(n).id for n in ("joint_mobile_forward", "joint_mobile_side", "joint_mobile_yaw")], dtype=int
    )
    backend._base_q = np.asarray([model.jnt_qposadr[j] for j in backend._base_jnt], dtype=int)
    backend._base_v = np.asarray([model.jnt_dofadr[j] for j in backend._base_jnt], dtype=int)
    backend._base_body = int(model.body("base").id)
    data.qpos[backend._base_q] = [0.4, -0.3, 2.1]
    mujoco.mj_forward(model, data)

    desired = (0.18, -0.07, 0.35)
    qdot = backend._body_twist_to_joint_vel(*desired)
    data.qvel[backend._base_v] = qdot
    recovered = backend._joint_vel_to_body_twist()
    np.testing.assert_allclose(recovered, desired, atol=1e-9)


def test_reanchor_origin_preserves_world_ee_target():
    backend = _backend()
    backend.model = object()
    backend.data = object()
    backend._ee_in_base_T = None
    backend._target_q = None
    backend.set_ee_target((2.0, 3.5, 1.1, 0.0, 0.0, 0.0, 1.0))
    before_pos, before_rot = backend._world_pose(backend._target_ee)
    backend._world_base_pose = lambda: (1.8, 2.4, -0.7)
    backend.reanchor_origin()
    np.testing.assert_allclose(backend._base_pose(), [0.0, 0.0, 0.0], atol=1e-9)
    after_pos, after_rot = backend._world_pose(backend._target_ee)
    np.testing.assert_allclose(after_pos, before_pos, atol=1e-9)
    np.testing.assert_allclose(after_rot.as_matrix(), before_rot.as_matrix(), atol=1e-9)


def test_topdown_grasp_planner_slices_8_vertex_box_and_aligns_eef_x_to_narrow_axis():
    from emet.app.wbc_robocasa_pick_place import _BOX_CORNERS, _BOX_EDGE_INDICES, _plan_topdown_grasp

    # 8-vertex bar of soap (10 cm x 5 cm x 3.2 cm) rotated 37 deg on a z=0.92 m counter;
    # zero vertices exist between z=0.920 and z=0.952, so edge-plane slicing is required.
    half = np.array([0.05, 0.025, 0.016], dtype=np.float64)
    theta = np.deg2rad(37.0)
    rot_z = np.array(
        [[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    center = np.array([0.70, -0.55, 0.936], dtype=np.float64)
    corners = (_BOX_CORNERS * half) @ rot_z.T + center
    edges = corners[_BOX_EDGE_INDICES]

    grasp_z, grasp_xy, grasp_yaw, width, _ = _plan_topdown_grasp(
        corners,
        edges,
        base_yaw=1.96,
        opening_m=0.078,
        margin_m=0.004,
    )
    assert 0.934 <= grasp_z <= 0.942
    np.testing.assert_allclose(grasp_xy, center[:2], atol=2e-3)
    assert width == pytest.approx(0.05, abs=4e-3)
    # EEF X ([cos(yaw), sin(yaw)]) must align with the 5 cm minor axis of the rotated box.
    eef_x = np.array([np.cos(grasp_yaw), np.sin(grasp_yaw)])
    minor_axis = rot_z[:2, 1]
    assert abs(float(np.dot(eef_x, minor_axis))) > 0.98


@pytest.mark.parametrize(
    ("forces", "expected_gap", "lost_contact"),
    [
        ([(2.0, 2.0), (0.0, 2.0)] + [(2.0, 2.0)] * 4, 0.05, False),
        ([(0.0, 2.0)] * 6, 0.2, True),
    ],
)
def test_loaded_base_distinguishes_brief_contact_loss_from_a_drop(
    monkeypatch, forces, expected_gap, lost_contact
):
    from emet.app import wbc_robocasa_pick_place as runner

    class Plant:
        _target_base = (0.3, 0.0, 0.0)
        step_count = 0
        control_dt = 0.05

        def step(self, action):
            self.step_count += 1
            return None, 0.0, False, False, {}

        def _base_pose(self):
            return min(self.step_count * 0.1, 0.3), 0.0, 0.0

        def finger_target_forces(self, body):
            assert body == "carried"
            return forces[self.step_count - 1]

    plant = Plant()
    monkeypatch.setattr(runner, "_resolve_body", lambda env, name: "carried")
    monkeypatch.setattr(runner, "_body_pose", lambda env, name: (np.array(plant._base_pose()), None))

    result = runner._run_base(
        plant, plant, env=None, action_source=lambda: None, timeout_s=0.3, label="transport", carried_object="obj_main"
    )

    assert result["base_path_m"] == pytest.approx(0.3)
    assert result["settled"] is not lost_contact
    assert not result["timed_out"]
    assert result["steps"] == (4 if lost_contact else 6)
    retention = result["retention"]
    assert retention["object_xy_displacement_m"] == pytest.approx(0.3)
    assert retention["longest_bilateral_contact_gap_s"] == pytest.approx(expected_gap)
    assert retention["lost_contact"] is lost_contact



def test_loaded_base_speed_scale_reduces_the_contract_velocity_limits():
    backend = RoboCasaPandaBackend(None)
    original_limits = backend._base_velocity_limits()
    backend.set_base_speed_scale(0.45)
    np.testing.assert_allclose(backend._base_velocity_limits(), 0.45 * original_limits)
    backend.set_base_speed_scale(1.0)
    np.testing.assert_array_equal(backend._base_velocity_limits(), original_limits)


def test_transport_snapshot_replays_physics_from_the_saved_state(tmp_path):
    from types import SimpleNamespace

    mujoco = pytest.importorskip("mujoco")
    pytest.importorskip("robosuite")
    from robosuite.utils.binding_utils import MjSim

    from emet.app.wbc_robocasa_snapshot import (
        _ARRAYS,
        _FIELDS,
        load_transport_snapshot,
        save_transport_snapshot,
    )

    sim = MjSim.from_xml_string(
        '<mujoco><worldbody><geom type="plane" size="1 1 .1"/>'
        '<body name="obj_main" pos="0 0 .2"><freejoint/>'
        '<geom type="sphere" size=".05" mass="1"/></body></worldbody></mujoco>'
    )
    for _ in range(200):
        sim.step()
    sim.forward()
    backend = SimpleNamespace(
        model=sim.model, data=sim.data, model_fingerprint="scene", observe_contact=True,
        **dict.fromkeys((*_FIELDS, *_ARRAYS)),
    )
    path = tmp_path / "carry.npz"
    save_transport_snapshot(
        path,
        backend,
        SimpleNamespace(_elapsed=1.0, horizon_s=180.0),
        object_body="obj_main",
        force_n=1.0,
        scenario={"seed": 3},
    )
    restored, metadata = load_transport_snapshot(path)
    assert metadata["scenario"] == {"seed": 3}
    assert metadata["mujoco"] == mujoco.__version__
    for _ in range(10):
        sim.step()
        restored.sim.step()
        np.testing.assert_array_equal(restored.sim.data.qpos, sim.data.qpos)
        np.testing.assert_array_equal(restored.sim.data.qvel, sim.data.qvel)


def test_carry_guard_pauses_for_tracking_error_and_aborts_on_persistent_slip():
    from types import SimpleNamespace

    from emet.controller.manipulation.carry_retention import CarryGuard

    def observation(*, error_m=0.0, jaw_gap=0.05, force=(20.0, 20.0)):
        gripper = SimpleNamespace(position=(jaw_gap / 2, -jaw_gap / 2), force=force)
        arm = SimpleNamespace(gripper=gripper, ee_target=(0, 0, 0, 0, 0, 0, 1),
                              ee_pose=(error_m, 0, 0, 0, 0, 0, 1))
        return SimpleNamespace(arms=(arm,))

    guard = CarryGuard(observation(), force_n=1.0, control_dt=0.05)
    assert guard.update(observation(error_m=0.06)) == "wrist_tracking_error"
    assert not guard.should_abort
    assert guard.update(observation()) is None
    for _ in range(3):
        assert guard.update(observation(force=(0.0, 20.0))) == "suspected_slip"
        assert not guard.should_abort
    assert guard.update(observation(jaw_gap=0.044)) == "suspected_slip"
    assert guard.should_abort


def test_slip_oracle_ignores_rigid_gripper_motion_and_labels_relative_translation(monkeypatch):
    from emet.app import wbc_robocasa_pick_place as runner

    hand = np.eye(4)
    relative = np.eye(4)
    relative[0, 3] = 0.1
    monkeypatch.setattr(runner, "_resolve_body", lambda env, body: body)
    monkeypatch.setattr(
        runner, "_body_T", lambda env, body: hand if body == "gripper0_right_eef" else hand @ relative
    )
    oracle = runner._SlipOracle(None, "obj_main", translation_m=0.005, rotation_rad=0.15)
    hand[:3, :3] = runner.Rotation.from_euler("z", 0.7).as_matrix()
    hand[:3, 3] = (0.4, -0.2, 0.1)
    assert oracle.sample()[2] is False
    relative[1, 3] += 0.006
    shift, angle, slip = oracle.sample()
    assert shift == pytest.approx(0.006)
    assert angle == pytest.approx(0.0)
    assert slip
    assert oracle.first_crossing_step == 1
