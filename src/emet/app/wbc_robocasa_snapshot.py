# Copyright (c) Chris Paxton 2026
# Licensed under the Apache License, Version 2.0.

"""Save and restore the physics and controller state at a loaded carry handoff."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mujoco
import numpy as np

_ARRAYS = ("_origin_xy", "_base_command", "_grip_command", "_gripper_target", "_target_q", "_ee_in_base_T")
_FIELDS = (
    "_origin_yaw", "_target_base", "_target_ee", "_target_ee_override",
    "_target_torso", "_base_speed_scale", "_force_gripper", "_teacher_phase", "_elapsed",
)
_STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def save_transport_snapshot(path: Path, backend, wbc, *, object_body: str, force_n: float, scenario: dict) -> None:
    model, data = backend.model._model, backend.data._data
    state = np.empty(mujoco.mj_stateSize(model, _STATE), dtype=np.float64)
    mujoco.mj_getState(model, data, state, _STATE)
    controller = {field: getattr(backend, field) for field in _FIELDS}
    for field in _ARRAYS:
        value = getattr(backend, field)
        controller[field] = None if value is None else value.tolist()
    metadata = {
        "version": 1,
        "mujoco": mujoco.__version__,
        "model_fingerprint": backend.model_fingerprint,
        "object_body": object_body,
        "scenario": scenario,
        "observe_contact": backend.observe_contact,
        "horizon_s": wbc.horizon_s,
        "force_n": force_n,
        "controller": controller,
        "elapsed_s": wbc._elapsed,
    }
    with TemporaryDirectory() as directory:
        binary = Path(directory) / "scene.mjb"
        mujoco.mj_saveModel(model, str(binary), None)
        model_bytes = np.frombuffer(binary.read_bytes(), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        archive = Path(directory) / "snapshot.npz"
        np.savez_compressed(archive, model=model_bytes, state=state, metadata=np.asarray(json.dumps(metadata)))
        archive.replace(path)


def load_transport_snapshot(path: Path):
    from robosuite.utils.binding_utils import MjSim

    with np.load(path, allow_pickle=False) as snapshot:
        metadata = json.loads(snapshot["metadata"].item())
        if metadata["version"] != 1 or metadata["mujoco"] != mujoco.__version__:
            raise ValueError("carry snapshot requires the saved format and MuJoCo version")
        with TemporaryDirectory() as directory:
            binary = Path(directory) / "scene.mjb"
            binary.write_bytes(snapshot["model"].tobytes())
            sim = MjSim(mujoco.MjModel.from_binary_path(str(binary)))
        state = np.asarray(snapshot["state"], dtype=np.float64)
    if state.shape != (mujoco.mj_stateSize(sim.model._model, _STATE),) or not np.isfinite(state).all():
        raise ValueError("carry snapshot has an invalid integration state")
    mujoco.mj_setState(sim.model._model, sim.data._data, state, _STATE)
    sim.forward()
    mujoco.mj_setState(sim.model._model, sim.data._data, state, _STATE)
    return SimpleNamespace(sim=sim, close=lambda: None), metadata


def restore_transport_controller(backend, wbc, metadata) -> None:
    backend._initialize_sim(model_fingerprint=metadata["model_fingerprint"])
    controller = metadata["controller"]
    for field in _FIELDS:
        value = controller[field]
        if field in ("_target_base", "_target_ee", "_target_ee_override") and value is not None:
            value = tuple(value)
        setattr(backend, field, value)
    for field in _ARRAYS:
        value = controller[field]
        setattr(backend, field, None if value is None else np.asarray(value, dtype=np.float64))
    wbc._elapsed = float(metadata["elapsed_s"])
    wbc._observation = backend._observation()
    wbc._done = False
