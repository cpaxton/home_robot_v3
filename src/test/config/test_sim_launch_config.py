# Copyright (c) Hello Robot, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the LICENSE file in the root directory
# of this source tree.
#
# Some code may be adapted from other open-source works with their respective licenses. Original
# license information maybe found below, if so.

# Copyright (c) Hello Robot, Inc.
# All rights reserved.
#
# This source code is licensed under the LICENSE file in the root directory of this source tree.

from __future__ import annotations

import textwrap
from pathlib import Path

import pytest
import yaml

from emet.config.sim_launch_config import (
    SimLaunchDefaultMujoco,
    SimLaunchMolmospaces,
    SimLaunchRobocasa,
    apply_sim_launch_cli_overrides,
    build_sim_launch_config_from_serve_cli,
    classify_scene_selector,
    decode_sim_launch_config,
    load_sim_launch_config_from_path,
    load_sim_launch_from_agent_yaml,
    resolve_sim_launch_for_agent,
)
from emet.simulation.mujoco_serve_argv import prepare_mujoco_server_argv


def test_load_default_table_yaml():
    cfg = load_sim_launch_config_from_path("configs/sim/default_table_rby1.yaml")
    assert isinstance(cfg, SimLaunchDefaultMujoco)
    assert cfg.robot == "rby1"
    assert cfg.headless is True
    argv = prepare_mujoco_server_argv(cfg)
    assert "--robot" in argv and "rby1" in argv
    assert "--headless" in argv


def test_load_robocasa_yaml():
    cfg = load_sim_launch_config_from_path("configs/sim/robocasa_pick_place.yaml")
    assert isinstance(cfg, SimLaunchRobocasa)
    argv = prepare_mujoco_server_argv(cfg)
    assert "--use-robocasa" in argv
    assert "PickPlaceCounterToCabinet" in argv


@pytest.mark.parametrize("robot_flag", [[], ["--robot", "PandaOmron"], ["--robot", "stretch"]])
def test_agent_start_sim_uses_robocasa_robot_and_ports(tmp_path, monkeypatch, robot_flag):
    from click.testing import CliRunner

    from emet.app import run_agent
    from emet.simulation import sim_subprocess

    config = tmp_path / "sim.yaml"
    config.write_text("kind: robocasa\nrobot: PandaOmron\nport_offset: 11\n")
    launches = []
    agents = []
    monkeypatch.setattr(sim_subprocess, "spawn_mujoco_server_subprocess", lambda cfg, **_: launches.append(cfg))
    monkeypatch.setattr(run_agent, "run_agent_with_robot", lambda **kwargs: agents.append(kwargs))
    result = CliRunner().invoke(
        run_agent.main,
        ["--start-sim", "--sim-config", str(config), "--no-llm", "--no-discord", *robot_flag],
    )

    if robot_flag == ["--robot", "stretch"]:
        assert result.exit_code == 2
        assert "does not match sim robot" in result.output
        assert not launches and not agents
        return

    assert result.exit_code == 0, result.exception
    assert launches[0].robot == agents[0]["robot"] == "panda_omron"
    assert launches[0].port_offset == agents[0]["port_offset"] == 11


def test_load_innate_mars_default_table_yaml():
    cfg = load_sim_launch_config_from_path("configs/sim/innate_mars.yaml")
    assert isinstance(cfg, SimLaunchDefaultMujoco)
    assert cfg.robot == "innate_mars"
    argv = prepare_mujoco_server_argv(cfg)
    assert "--robot" in argv and "innate_mars" in argv


def test_load_innate_mars_robocasa_yaml():
    cfg = load_sim_launch_config_from_path("configs/sim/innate_mars_robocasa.yaml")
    assert isinstance(cfg, SimLaunchRobocasa)
    assert cfg.robot == "innate_mars"
    argv = prepare_mujoco_server_argv(cfg)
    assert "--use-robocasa" in argv


def test_decode_inline_molmospaces():
    raw = {"kind": "molmospaces", "scene": "ithor", "split": "val", "index": 2, "headless": True}
    cfg = decode_sim_launch_config(raw)
    assert isinstance(cfg, SimLaunchMolmospaces)
    assert cfg.split == "val" and cfg.index == 2


def test_agent_yaml_sim_inline(tmp_path: Path):
    p = tmp_path / "agent.yaml"
    p.write_text(
        textwrap.dedent(
            """
            encoder: siglip
            sim:
              kind: default_mujoco
              robot: galaxea_r1
              headless: true
            """
        ).strip(),
        encoding="utf-8",
    )
    cfg = load_sim_launch_from_agent_yaml(str(p))
    assert isinstance(cfg, SimLaunchDefaultMujoco)
    assert cfg.robot == "galaxea_r1"


def test_agent_yaml_sim_config_path_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """CLI --sim-config wins over agent sim_config key."""
    sim1 = tmp_path / "sim_a.yaml"
    sim1.write_text("kind: default_mujoco\nrobot: rby1\nheadless: true\n", encoding="utf-8")
    sim2 = tmp_path / "sim_b.yaml"
    sim2.write_text("kind: default_mujoco\nrobot: stretch\nheadless: true\n", encoding="utf-8")
    agent = tmp_path / "agent.yaml"
    agent.write_text(
        yaml.dump({"encoder": "x", "sim_config": str(sim1)}),
        encoding="utf-8",
    )
    cfg = resolve_sim_launch_for_agent(
        agent_config_path=str(agent),
        sim_config_cli=str(sim2),
        port_offset_cli=0,
    )
    assert isinstance(cfg, SimLaunchDefaultMujoco)
    assert cfg.robot == "stretch"


def test_port_offset_override_from_cli(tmp_path: Path):
    agent = tmp_path / "agent.yaml"
    agent.write_text(
        yaml.dump({"sim": {"kind": "default_mujoco", "robot": "rby1", "port_offset": 0}}),
        encoding="utf-8",
    )
    cfg = resolve_sim_launch_for_agent(
        agent_config_path=str(agent),
        sim_config_cli=None,
        port_offset_cli=50,
    )
    assert cfg.port_offset == 50


def test_resolve_raises_without_sim_when_no_fallback(tmp_path: Path):
    agent = tmp_path / "agent.yaml"
    agent.write_text(yaml.dump({"encoder": "siglip"}), encoding="utf-8")
    with pytest.raises(ValueError, match="No sim launch configuration"):
        resolve_sim_launch_for_agent(
            agent_config_path=str(agent),
            sim_config_cli=None,
            port_offset_cli=0,
            default_mujoco_table_if_missing=False,
        )


def test_resolve_default_mujoco_fallback(tmp_path: Path):
    agent = tmp_path / "agent.yaml"
    agent.write_text(yaml.dump({"encoder": "siglip"}), encoding="utf-8")
    cfg = resolve_sim_launch_for_agent(
        agent_config_path=str(agent),
        sim_config_cli=None,
        port_offset_cli=7,
        default_mujoco_table_if_missing=True,
        default_robot="galaxea_r1",
        default_headless=True,
    )
    assert isinstance(cfg, SimLaunchDefaultMujoco)
    assert cfg.robot == "galaxea_r1"
    assert cfg.headless is True
    assert cfg.port_offset == 7


def test_get_robot_mjcf_path_stretch():
    from emet.utils.assets import get_robot_mjcf_path

    path = get_robot_mjcf_path("stretch")
    assert path is not None and path.name == "stretch.xml"


def test_molmospaces_prepare_argv_forward_stretch_merge_robot(monkeypatch: pytest.MonkeyPatch):
    called: dict[str, str | int] = {}

    def fake_merge(**kwargs):
        called.update({k: kwargs[k] for k in ("robot", "scene", "index")})

        return "/tmp/molmospaces_fake_merged.xml"

    monkeypatch.setattr(
        "emet.simulation.mujoco_serve_argv._merge_molmospaces_scene",
        fake_merge,
    )
    cfg = SimLaunchMolmospaces(robot="stretch", scene="ithor", split="val", index=3)
    argv = prepare_mujoco_server_argv(cfg)
    assert called["robot"] == "stretch"
    assert called["scene"] == "ithor"
    assert called["index"] == 3
    assert "--robot" not in argv


def test_classify_scene_selector():
    assert classify_scene_selector(None).kind == "default"
    assert classify_scene_selector("robocasa").kind == "robocasa"
    assert classify_scene_selector("ithor").kind == "molmospaces"
    assert classify_scene_selector("ithor").molmo_scene == "ithor"
    table = load_sim_launch_config_from_path("configs/sim/default_table_rby1.yaml")
    assert isinstance(table, SimLaunchDefaultMujoco)


def test_classify_scene_selector_path(tmp_path: Path):
    mjcf = tmp_path / "scene.xml"
    mjcf.write_text("<mujoco><worldbody/></mujoco>", encoding="utf-8")
    resolved = classify_scene_selector(str(mjcf))
    assert resolved.kind == "path"
    assert resolved.scene_path == str(mjcf.resolve())


def test_build_sim_launch_from_serve_cli_matches_molmospaces():
    cfg = build_sim_launch_config_from_serve_cli(
        scene="ithor",
        split="val",
        index=3,
        install_scene_if_missing=False,
        robot="rby1",
        headless=True,
        show_viewer_ui=False,
        no_cameras=False,
        use_glx=False,
        seed=1,
        steps=None,
        debug_molmospaces_spawn=False,
        port_offset=0,
        robocasa_task="",
    )
    assert isinstance(cfg, SimLaunchMolmospaces)
    assert cfg.scene == "ithor" and cfg.split == "val" and cfg.index == 3


def test_build_sim_launch_from_serve_cli_robocasa():
    cfg = build_sim_launch_config_from_serve_cli(
        scene="robocasa",
        split="train",
        index=0,
        install_scene_if_missing=False,
        robot="stretch",
        headless=True,
        show_viewer_ui=False,
        no_cameras=False,
        use_glx=False,
        seed=0,
        steps=None,
        debug_molmospaces_spawn=False,
        port_offset=0,
        robocasa_task="PickPlaceCounterToCabinet",
    )
    assert isinstance(cfg, SimLaunchRobocasa)


def test_apply_sim_seed_on_existing_default():
    base = SimLaunchDefaultMujoco(robot="stretch", headless=False, seed=0)
    out = apply_sim_launch_cli_overrides(base, seed=99)
    assert isinstance(out, SimLaunchDefaultMujoco)
    assert out.seed == 99
    assert out.robot == "stretch"
