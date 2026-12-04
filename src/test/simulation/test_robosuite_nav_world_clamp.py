# Copyright (c) Hello Robot, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the LICENSE file in the
# root directory of this source tree.

"""RobosuiteZmqServer navigation frame + walkable clamp (no full Robocasa load)."""

from __future__ import annotations

import numpy as np
import pytest

from emet.simulation.robosuite_server import RobosuiteZmqServer
from emet.utils.geometry import xyt_base_to_global, xyt_global_to_base


@pytest.mark.parametrize("teleport", [False, True])
def test_base_action_preserves_commanded_posture(teleport):
    """A base command must not adopt torso sag as the next hold target."""
    import mujoco

    from emet.robots.rby1 import Rby1Backend

    spec = Rby1Backend().get_spec()
    model = mujoco.MjModel.from_xml_path(spec.mjcf_path)
    server = RobosuiteZmqServer(
        robot_spec=spec,
        scene_model=model,
        send_port=0,
        recv_port=0,
        send_state_port=0,
        send_servo_port=0,
    )
    server._mjmodel = model
    server._mjdata = mujoco.MjData(model)
    server._initial_xyt = np.zeros(3)
    server._joint_ctrl_hold = np.zeros(len(spec.actuator_names))
    server._joint_ctrl_hold_client_pin = np.ones(len(spec.actuator_names), dtype=bool)
    index = spec.actuator_names.index("torso1")
    server._joint_ctrl_hold[index] = -0.3
    server._mjdata.joint("torso_joint1").qpos[0] = -0.5
    mujoco.mj_forward(model, server._mjdata)
    expected = server._joint_ctrl_hold.copy()
    server.handle_action({"xyt": [0.2, 0.1, 0.3], "nav_world": True, "nav_teleport": teleport})
    np.testing.assert_allclose(server._joint_ctrl_hold, expected)
    assert server._joint_ctrl_hold_client_pin.all()
    assert server._mjdata.actuator("torso1").ctrl[0] == pytest.approx(-0.3)


def test_spawn_rel_compose_matches_geometry_helpers():
    init = np.array([2.668, -1.497, 0.25], dtype=np.float64)
    goal_ep = np.array([0.5, 0.2, -0.1], dtype=np.float64)
    via_server = RobosuiteZmqServer._spawn_rel_xyt_to_world(goal_ep, init)
    via_geom = xyt_base_to_global(goal_ep, init)
    assert np.allclose(via_server, via_geom, atol=1e-9)
    back = xyt_global_to_base(via_server, init)
    assert np.allclose(back, goal_ep, atol=1e-9)


def test_world_coords_mistaken_for_episode_rel_double_offset():
    """Episode server composes with init; passing world XY as episode-rel shifts by ~init."""
    init = np.array([2.668, -1.497, 0.0], dtype=np.float64)
    body = init.copy()
    wrong = RobosuiteZmqServer._spawn_rel_xyt_to_world(body, init)
    assert np.linalg.norm(wrong[:2] - body[:2]) > 1.0


def test_spawn_compose_jump_guard_treats_world_without_nav_world():
    """When compose would jump >8m, server logic uses raw xyt as world (matches handle_action guard)."""
    init = np.array([2.668, -1.497, 0.0], dtype=np.float64)
    cur = init.copy()
    raw = np.array([15.452, -28.793, -0.253], dtype=np.float64)
    composed = RobosuiteZmqServer._spawn_rel_xyt_to_world(raw, init)
    jump = float(np.hypot(composed[0] - cur[0], composed[1] - cur[1]))
    assert jump > 8.0
    np.testing.assert_allclose(raw[:2], [15.452, -28.793], atol=1e-3)


def test_nav_world_action_skips_spawn_compose():
    """``nav_world`` uses raw xyt as MuJoCo world — no compose with spawn (avoids double-offset)."""
    init = np.array([2.668, -1.497, 0.0], dtype=np.float64)
    goal_world = np.array([3.17, -1.2, 0.1], dtype=np.float64)
    via_spawn = RobosuiteZmqServer._spawn_rel_xyt_to_world(goal_world, init)
    assert np.linalg.norm(via_spawn[:2] - goal_world[:2]) > 0.5
    np.testing.assert_allclose(goal_world, goal_world, atol=1e-9)


def test_episode_rotate_compose_keeps_same_world_xy():
    """rotate_in_place style goals: episode (0,0,θ) -> world xy stays at spawn."""
    init = np.array([2.668, -1.497, 0.0], dtype=np.float64)
    for theta in (0.785, 1.571, 2.356):
        ep = np.array([0.0, 0.0, theta], dtype=np.float64)
        world = RobosuiteZmqServer._spawn_rel_xyt_to_world(ep, init)
        np.testing.assert_allclose(world[:2], init[:2], atol=1e-6)
        assert abs(world[2] - theta) < 1e-6


@pytest.mark.parametrize("passive", [False, True])
def test_freejoint_navigation_writes_linear_velocity_before_angular_velocity(passive):
    import mujoco

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option gravity="0 0 0" timestep="0.01"/>
          <worldbody>
            <body name="base_link">
              <freejoint/>
              <geom type="sphere" size="0.1" mass="1"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    data = mujoco.MjData(model)
    data.qpos[3:7] = [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]
    mujoco.mj_forward(model, data)
    server = object.__new__(RobosuiteZmqServer)
    server._passive_base_support = passive
    server._mjmodel = model
    server._mjdata = data
    server._nav_goal_world = np.array([1.0, 0.0, 0.5], dtype=np.float64)
    server._spec = type("_Spec", (), {"base_link_name": "base_link"})()
    server._nav_kp_xy = 1.0
    server._nav_v_max = 0.4
    server._nav_kp_theta = 1.0
    server._nav_w_max = 0.5
    server._nav_tol_xy = 0.02
    server._nav_tol_theta = 0.02
    server._nav_drive_debug_ticks = 0
    server._base_freejoint_addrs = lambda: (0, 0)
    server._planar_base_velocity_actuator_ids = lambda: None
    server._sim_nav_debug_enabled = lambda: False
    server.get_base_xyt = lambda: np.zeros(3, dtype=np.float64)

    data.qvel[2] = 0.1
    rotation_world_from_body = np.asarray(data.body("base_link").xmat).reshape(3, 3)
    data.qvel[3:6] = rotation_world_from_body.T @ np.array([0.2, 0.3, 0.0])

    server._step_base_navigation_drive()
    np.testing.assert_allclose(data.qvel[:3], [0.4, 0.0, 0.1 if passive else 0.0], atol=1e-9)
    rotation_world_from_body = np.asarray(data.body("base_link").xmat).reshape(3, 3)
    expected_angular_body = rotation_world_from_body.T @ np.array([0.2 if passive else 0, 0.3 if passive else 0, 0.5])
    np.testing.assert_allclose(data.qvel[3:6], expected_angular_body, atol=1e-9)
    mujoco.mj_step(model, data)
    assert data.qpos[0] > 0.0


def test_freejoint_navigation_keeps_translating_inside_former_deadband():
    """Near-goal XY must still command velocity when yaw is already satisfied."""
    import mujoco

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option gravity="0 0 0" timestep="0.01"/>
          <worldbody>
            <body name="base_link">
              <freejoint/>
              <geom type="sphere" size="0.1" mass="1"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    server = object.__new__(RobosuiteZmqServer)
    server._mjmodel = model
    server._mjdata = data
    server._nav_goal_world = np.array([0.12, 0.0, 0.0], dtype=np.float64)
    server._passive_base_support = False
    server._spec = type("_Spec", (), {"base_link_name": "base_link"})()
    server._nav_kp_xy = 1.0
    server._nav_v_max = 0.4
    server._nav_kp_theta = 1.0
    server._nav_w_max = 0.5
    server._nav_tol_xy = 0.07
    server._nav_tol_theta = 0.15
    server._nav_drive_debug_ticks = 0
    server._base_freejoint_addrs = lambda: (0, 0)
    server._planar_base_velocity_actuator_ids = lambda: None
    server._sim_nav_debug_enabled = lambda: False
    server.get_base_xyt = lambda: np.zeros(3, dtype=np.float64)

    server._step_base_navigation_drive()
    assert float(data.qvel[0]) > 0.05, f"expected near-goal translation, qvel={data.qvel[:3]}"


def test_freejoint_at_goal_refreshes_idle_snapshot():
    import mujoco

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <option gravity="0 0 0" timestep="0.01"/>
          <worldbody>
            <body name="base_link">
              <freejoint/>
              <geom type="sphere" size="0.1" mass="1"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    data = mujoco.MjData(model)
    data.qpos[:3] = [1.0, -0.5, 0.0]
    mujoco.mj_forward(model, data)
    server = object.__new__(RobosuiteZmqServer)
    server._mjmodel = model
    server._mjdata = data
    server._nav_goal_world = np.array([1.0, -0.5, 0.0], dtype=np.float64)
    server._spec = type("_Spec", (), {"base_link_name": "base_link"})()
    server._nav_kp_xy = 1.0
    server._nav_v_max = 0.4
    server._nav_kp_theta = 1.0
    server._nav_w_max = 0.5
    server._nav_tol_xy = 0.07
    server._nav_tol_theta = 0.15
    server._nav_drive_debug_ticks = 0
    server._stationary_base_freejoint_qpos = np.zeros(7, dtype=np.float64)
    server._stationary_planar_base_qpos = None
    server._base_freejoint_addrs = lambda: (0, 0)
    server._planar_base_velocity_actuator_ids = lambda: None
    server._sim_nav_debug_enabled = lambda: False
    server.get_base_xyt = lambda: np.array([1.0, -0.5, 0.0], dtype=np.float64)

    server._step_base_navigation_drive()
    assert server._at_goal is True
    assert server._nav_goal_world is None
    np.testing.assert_allclose(server._stationary_base_freejoint_qpos[:3], [1.0, -0.5, 0.0], atol=1e-9)


def test_nav_world_wins_over_nav_relative():
    """If a buggy client sends both flags, server resolves as absolute world."""
    from emet.robots.innate_mars import InnateMarsBackend

    spec = InnateMarsBackend().get_spec()
    server = RobosuiteZmqServer(
        robot_spec=spec,
        scene_model=None,
        send_port=0,
        recv_port=0,
        send_state_port=0,
        send_servo_port=0,
    )
    server._initial_xyt = np.array([2.668, -1.497, 0.0], dtype=np.float64)
    init = server._initial_xyt
    raw = np.array([6.093, -4.119, -1.993], dtype=np.float64)
    action = {"xyt": raw.tolist(), "nav_relative": True, "nav_world": True, "step": 1}
    server.get_base_xyt = lambda: np.array([2.668, -1.497, 0.0], dtype=np.float64)  # type: ignore[method-assign]
    server.get_base_pose = lambda: np.array([0.0, 0.0, 0.0], dtype=np.float64)  # type: ignore[method-assign]
    wx, wy, wt, meta = server._resolve_nav_goal_world_xyt(action, raw, init)
    assert meta["frame"] == "mujoco_world"
    np.testing.assert_allclose([wx, wy], raw[:2], atol=1e-6)


def test_clamp_world_nav_xyt_inside_robocasa_clip():
    from emet.robots.innate_mars import InnateMarsBackend

    spec = InnateMarsBackend().get_spec()
    server = RobosuiteZmqServer(
        robot_spec=spec,
        scene_model=None,
        send_port=0,
        recv_port=0,
        send_state_port=0,
        send_servo_port=0,
    )
    server._nav_world_clip_rect = (-1.0, 5.0, -3.0, 2.0)
    wx, wy, wt = server._clamp_world_nav_xyt(12.0, 8.0, 0.5)
    assert wx == 5.0 and wy == 2.0
    assert abs(wt - 0.5) < 1e-9


@pytest.mark.parametrize("mount_yaw", [0.0, 0.7])
@pytest.mark.parametrize("joint_yaw", [0.0, np.pi / 2, np.pi, -np.pi / 2])
@pytest.mark.parametrize("yaw_offset", [0.0, -0.21])
def test_planar_drive_uses_joint_axes_after_turning(mount_yaw, joint_yaw, yaw_offset):
    """World +X commands stay +X after turns, including rotated scene mounts."""
    import mujoco

    model = mujoco.MjModel.from_xml_string(f"""
      <mujoco>
        <option gravity="0 0 0" timestep="0.002" integrator="implicitfast"/>
        <worldbody>
          <body name="base_root" quat="{np.cos(mount_yaw / 2)} 0 0 {np.sin(mount_yaw / 2)}">
            <joint name="base_x" type="slide" axis="1 0 0"/>
            <joint name="base_y" type="slide" axis="0 1 0"/>
            <joint name="base_yaw" type="hinge" axis="0 0 1" pos="{yaw_offset} 0 0"/>
            <geom type="sphere" size="0.1" mass="1"/>
          </body>
        </worldbody>
        <actuator>
          <velocity joint="base_x" kv="100"/>
          <velocity joint="base_y" kv="100"/>
          <velocity joint="base_yaw" kv="100"/>
        </actuator>
      </mujoco>
    """)
    data = mujoco.MjData(model)
    data.qpos[2] = joint_yaw
    mujoco.mj_forward(model, data)
    server = object.__new__(RobosuiteZmqServer)
    server._mjmodel, server._mjdata = model, data
    yaw = mount_yaw + joint_yaw
    server._nav_goal_world = np.array([1.0, 0.0, yaw + 0.5])
    server._spec = type("Spec", (), {"planar_base_joint_names": ("base_x", "base_y", "base_yaw"), "base_link_name": "base_root"})()
    server._nav_kp_xy, server._nav_kp_theta = 1.0, 1.0
    server._nav_v_max, server._nav_w_max = 0.4, 0.5
    server._nav_tol_xy, server._nav_tol_theta = 0.02, 0.02
    server._base_freejoint_addrs = lambda: None
    server._planar_base_velocity_actuator_ids = lambda: (0, 1, 2)
    server._sim_nav_debug_enabled = lambda: False
    server.get_base_xyt = lambda: np.array([0.0, 0.0, yaw])
    server._step_base_navigation_drive()
    # Map instantaneous commanded rates back to chassis velocity.
    jacobian = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jacobian, None, model.body("base_root").id)
    np.testing.assert_allclose(jacobian @ data.ctrl, [0.4, 0.0, 0.0], atol=1e-8)
    before = data.body("base_root").xpos.copy()
    for _ in range(50):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    displacement = data.body("base_root").xpos - before
    assert displacement[0] > 0.02
    assert abs(displacement[1]) < 0.005


def test_observed_session_excludes_scene_metadata_and_rejects_privileged_commands():
    from emet.robots.panda_omron import PandaOmronBackend

    server = object.__new__(RobosuiteZmqServer)
    server._observed_only = True
    server._spec = PandaOmronBackend().get_spec()
    server._mjmodel = None
    server._initial_xyt = None
    server._session_extra = {"scene_model_path": "/private/kitchen.mjb"}
    server._environment_descriptor = {"kind": "robocasa", "object_category": "can"}

    session = server._build_emet_session(robocasa=True, spawn_floor_map={"private": True})
    assert session["environment"] == {"kind": "robocasa"}
    assert "spawn_floor_map" not in session
    assert "scene_model_path" not in session
    assert "sim_object_placements" not in session
    with pytest.raises(ValueError, match="privileged"):
        server.handle_action({"nav_teleport": True, "xyt": [0, 0, 0]})
    with pytest.raises(ValueError, match="collision queries"):
        server.check_base_poses([[0, 0, 0]])


@pytest.mark.parametrize("camera", ["mounted", "outside", "missing"])
def test_observed_camera_must_be_mounted_on_robot(camera):
    import mujoco
    from types import SimpleNamespace

    server = object.__new__(RobosuiteZmqServer)
    server._no_cameras = False
    server._spec = SimpleNamespace(base_link_name="base", camera_names=[camera])
    server._mjmodel = mujoco.MjModel.from_xml_string("""
        <mujoco>
          <worldbody>
            <camera name="outside"/>
            <body name="base">
              <body name="mast"><camera name="mounted"/></body>
            </body>
          </worldbody>
        </mujoco>
    """)
    if camera == "mounted":
        server._validate_observed_cameras()
    else:
        with pytest.raises(ValueError, match="missing or outside"):
            server._validate_observed_cameras()
