#!/usr/bin/env python3
"""Measure contacts at the original RoboCasa target-split Panda Omron resets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from emet.rl.contact import solved_contact_force
from emet.rl.manipulation.wbc_contact import MuJoCoContactSensor


def check_start(task: str, seed: int) -> dict:
    import robocasa  # noqa: F401
    import robosuite
    from robosuite.controllers import load_composite_controller_config

    robot = "PandaOmron"
    env = robosuite.make(
        env_name=task,
        robots=robot,
        seed=seed,
        obj_instance_split="target",
        layout_and_style_ids=[(i, i) for i in range(1, 11)],
        controller_configs=load_composite_controller_config(controller=None, robot=robot),
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
    )
    try:
        env.reset()
        model, data = env.sim.model._model, env.sim.data._data
        sensor = MuJoCoContactSensor(
            model,
            base_body="mobilebase0_base",
            ee_body="robot0_right_hand",
            support_bodies=("mobilebase0_fixed_support", "mobilebase0_support", "mobilebase0_wheeled_base"),
        )
        reading = sensor.read(data)
        contacts = []
        for index, contact in enumerate(data.contact):
            geoms = (int(contact.geom1), int(contact.geom2))
            bodies = [int(model.geom_bodyid[geom]) for geom in geoms]
            if not sensor.robot_bodies.intersection(bodies):
                continue
            normal, _ = solved_contact_force(model, data, index)
            contacts.append({
                "bodies": [model.body(body).name for body in bodies],
                "distance_m": float(contact.dist),
                "normal_force_n": normal,
            })
        metadata = env.get_ep_meta()
        base = data.body(sensor.base_body)
        return {
            "task": task,
            "seed": seed,
            "layout": metadata["layout_id"],
            "style": metadata["style_id"],
            "instruction": metadata["lang"],
            "base_xyt": [*base.xpos[:2].tolist(), float(np.arctan2(base.xmat[3], base.xmat[0]))],
            "robot_contacts": contacts,
            "collision_force_n": reading.collision_force,
            "self_collision": reading.self_collision,
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=["PickPlaceCounterToSink", "PickPlaceCounterToCabinet"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for task in args.tasks:
            for seed in args.seeds:
                row = check_start(task, seed)
                output.write(json.dumps(row, allow_nan=False) + "\n")
                output.flush()
                print(task, seed, row["layout"], row["style"], row["collision_force_n"], flush=True)


if __name__ == "__main__":
    main()
