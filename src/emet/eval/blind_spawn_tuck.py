"""Private simulator qualification for a tuck followed by a short recovery step."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from emet.motion.mujoco_collision import MujocoSceneCollisionChecker
from emet.robots import get_robot_spec
from emet.simulation.spawn_planar import write_planar_base_xyt

from emet.robots.panda_omron import PANDA_OMRON_RECOVERY_TUCK_Q


def validate_layout_splits(cases):
    """Prevent resets or object variants of a layout crossing the split."""
    splits = {}
    ids = set()
    for case in cases:
        if case["id"] in ids:
            raise ValueError(f"duplicate case {case['id']!r}")
        ids.add(case["id"])
        layout, split = case["layout"], case["split"]
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"invalid split {split!r}")
        if splits.setdefault(layout, split) != split:
            raise ValueError(f"layout {layout!r} appears in multiple splits")


def evaluate_case(case, root: Path):
    model = mujoco.MjModel.from_binary_path(str(root / case["model"]))
    data = mujoco.MjData(model)
    spec = get_robot_spec("panda_omron")
    joints = [model.joint(name) for name in spec.arm_chains["right"].joint_names]
    addresses = [int(joint.qposadr[0]) for joint in joints]
    xy_yaw = np.asarray(case["start_xyt"], dtype=float)
    if xy_yaw.shape != (3,) or not np.isfinite(xy_yaw).all():
        raise ValueError("start_xyt must contain three finite values")
    if "qpos" in case:
        qpos = np.load(root / case["qpos"], allow_pickle=False)
        if qpos.shape != (model.nq,) or not np.isfinite(qpos).all():
            raise ValueError(f"invalid qpos for {case['id']}")
        data.qpos[:] = qpos
    if "arm_q" in case:
        arm_q = np.asarray(case["arm_q"], dtype=float)
        if arm_q.shape != (7,) or not np.isfinite(arm_q).all():
            raise ValueError(f"invalid arm_q for {case['id']}")
        data.qpos[addresses] = arm_q

    def set_pose(distance):
        x, y, yaw = xy_yaw
        if not write_planar_base_xyt(
            model, data, joint_names=spec.planar_base_joint_names,
            world_x=x + distance * np.cos(yaw), world_y=y + distance * np.sin(yaw),
            world_yaw=yaw, base_body_name=spec.base_link_name,
        ):
            raise ValueError(f"cannot place the private model for {case['id']}")

    set_pose(0.0)
    checker = MujocoSceneCollisionChecker(model, robot_body=spec.base_link_name)
    initial = data.qpos.copy()
    start_arm = initial[addresses].copy()
    target = np.asarray(PANDA_OMRON_RECOVERY_TUCK_Q)

    def sweep_step():
        for offset in np.linspace(0.0, 0.05, 51):
            set_pose(offset)
            if checker.configuration_collides(model, data):
                return {"clear": False, "distance_m": float(offset), "contacts": checker.last_contacts}
        return {"clear": True}

    direct = sweep_step()
    data.qpos[:] = initial
    samples = 1 + max(1, int(np.ceil(np.max(np.abs(target - start_arm)) / 0.025)))
    tuck = {"clear": True}
    for fraction in np.linspace(0.0, 1.0, samples):
        data.qpos[addresses] = start_arm + fraction * (target - start_arm)
        if checker.configuration_collides(model, data):
            tuck = {"clear": False, "fraction": float(fraction), "contacts": checker.last_contacts}
            break
    tucked_step = sweep_step() if tuck["clear"] else None
    return {
        "id": case["id"], "layout": case["layout"], "split": case["split"],
        "start_source": "snapshot" if "qpos" in case and "arm_q" not in case else "nominal",
        "direct": direct, "tuck": tuck, "tucked_step": tucked_step,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    cases = json.loads(args.manifest.read_text())
    validate_layout_splits(cases)
    results = [evaluate_case(case, args.manifest.parent) for case in cases]
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
