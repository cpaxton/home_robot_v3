#!/usr/bin/env python3
# Copyright (c) Chris Paxton 2026
# Licensed under the Apache License, Version 2.0.

"""Train selected PandaOmron actions on actor-visited, saved-grasp carry states."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-state", type=Path, nargs="+", required=True)
    parser.add_argument("--eval-state", type=Path, nargs="+", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--channel", choices=("base", "arm"), default="base")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    paths = [path.resolve() for path in (*args.train_state, *args.eval_state)]
    if len(paths) != len(set(paths)):
        parser.error("training and evaluation snapshots must be distinct")
    if min(args.rounds, args.epochs, args.workers) < 1:
        parser.error("rounds, epochs and workers must be positive")

    args.output.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, (str(repo / "src"), os.environ.get("PYTHONPATH")))))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(name, "1")

    def replay(payload):
        snapshot, prefix, options = payload
        summary = args.output / f"{prefix}.json"
        archive = args.output / f"{prefix}.npz"
        with (args.output / f"{prefix}.log").open("w") as log:
            result = subprocess.run(
                [sys.executable, "-m", "emet.app.wbc_robocasa_pick_place",
                 "--replay-transport-state", str(snapshot), "--observe-contact",
                 "--json-out", str(summary), "--save-rollout", str(archive), *options],
                env=env, stdout=log, stderr=subprocess.STDOUT,
            )
        row = json.loads(summary.read_text()) if summary.exists() else {}
        if result.returncode not in (0, 1) or "transport_success" not in row or not archive.exists():
            raise RuntimeError(f"replay failed to produce training evidence: {prefix}.log")
        print(prefix, row["transport_success"], row.get("transport_failure"), flush=True)
        return archive

    def batch(states, prefix, options):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            return list(pool.map(replay, [(state, f"{prefix}-{i}-{state.stem}", options) for i, state in enumerate(states)]))

    data = batch(args.train_state, "teacher", ["--teacher"])
    current = args.checkpoint
    for iteration in range(1, args.rounds + 1):
        data += batch(args.train_state, f"round-{iteration}-collect", ["--replay-policy", args.channel, "--checkpoint", str(current)])
        current = args.output / f"round-{iteration}.pt"
        subprocess.run(
            [sys.executable, str(repo / "scripts/finetune_wbc_task_bc.py"), "--transport-only", f"--{args.channel}-only",
             "--data", *map(str, data), "--checkpoint", str(args.checkpoint), "--output", str(current),
             "--epochs", str(args.epochs), "--batch-size", "64", "--learning-rate", "0.003"],
            env=env, check=True,
        )
    evaluation = (*args.train_state, *args.eval_state)
    batch(evaluation, f"final-{args.channel}", ["--replay-policy", args.channel, "--checkpoint", str(current)])
    batch(evaluation, "final-both", ["--checkpoint", str(current)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
