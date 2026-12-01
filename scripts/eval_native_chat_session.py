#!/usr/bin/env python3
# Copyright (c) Chris Paxton 2026
# Licensed under the Apache License, Version 2.0 (see LICENSE in the repository root).
"""Run the actual run-agent CLI against live physics; score outside the agent.

Explicit privileged Stretch diagnostic, no images or local GPU.
Use emet jobs; task success and failure-boundary checks are reported separately.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import mujoco

from emet.config.sim_launch_config import load_sim_launch_config_from_path
from emet.eval.native_chat_scoring import completion_receipt, failure_boundaries, integration_evidence
from emet.eval.native_table_live import live_table_robot
from emet.eval.native_table_scoring import goal_predicates, load_placement_regions
from emet.simulation.mujoco_server_stretch import default_scene_xml_path
from emet.utils.process_tree import popen_session, terminate_process_tree


def read_jsonl(path, *, timed_out):
    with path.open() as stream:
        # A terminated writer may leave an incomplete final record.
        return [json.loads(line) for line in stream if not timed_out or line.endswith("\n")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--live-sim', type=Path, required=True)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--remote-model', required=True)
    parser.add_argument('--placement-regions', type=Path, required=True)
    parser.add_argument('--native-task-config', type=Path)
    parser.add_argument('--single-transfer', action='store_true',
                        help='Run only the red-cylinder goal using the existing placement regions')
    parser.add_argument('--task-instruction')
    parser.add_argument('--native-policy', choices=('legacy', 'bounded_release', 'bounded_approach'), default='legacy')
    parser.add_argument('--reject-first', action='store_true', help='Request one invalid-plan call, then a separate authorized task turn')
    args = parser.parse_args()
    if bool(args.native_task_config) != bool(args.task_instruction):
        parser.error("--native-task-config and --task-instruction must be supplied together")
    if args.single_transfer and (args.native_task_config or args.native_policy == "bounded_approach"):
        parser.error("--single-transfer requires the stationary single-object tool path")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[1]
    config = load_sim_launch_config_from_path(str(args.live_sim))
    if not config.no_cameras:
        parser.error('This diagnostic requires no_cameras: true')
    try:
        regions = load_placement_regions(args.placement_regions)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    goals = {'object2': regions[0]}
    public_goals = {'red cylinder': regions[0]}
    if not args.single_transfer:
        goals['object1'] = regions[1]
        public_goals['blue cube'] = regions[1]
    os.environ['EMET_PHYSICAL_EXECUTION'] = '1'
    os.environ['EMET_PHYSICAL_AUDIT'] = str(out / 'actuation.jsonl')
    instruction = (
        ('Execute the red-cylinder pick-and-place goal on the table. ' if args.single_transfer
         else 'Execute both pick-and-place goals on the table. ')
        + 'These are privileged simulator inputs. Discover tasks, plan with placement_region, '
        'execute returned plan_ref, and read results. Whole footprints must fit the regions. '
        + ('' if args.single_transfer else 'Rediscover before the next object. ')
        + 'Return one tool call per round; do not stop at a plan. Stop on any partial or unknown '
        'execution; no held-object recovery is available. Do not drop constraints. Goals: '
        + json.dumps(public_goals)
    )
    if args.native_task_config:
        from emet.controller.task.tamp.native_transfer import validate_native_task_config
        try:
            validate_native_task_config(json.loads(args.native_task_config.read_text()))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(str(exc))
        instruction = (
            'These are privileged simulator inputs. The selected native policy determines base motion. Discover task roles with scene_tasks, '
            'then use plan_task and execute_task_plan for the complete final goals below. '
            'Use one tool call per round. Do not stop at a plan. The planner selects ordering; '
            'do not manually script transfers. Stop on failure, partial or unknown execution. '
            'After goal_verified, report the outcome and stop. Final goals: ' + args.task_instruction)
    commands = []
    if args.reject_first:
        commands.append('Diagnostic only: call execute_pick_place_plan once with plan_ref '
                        '"plan:deliberately-invalid". It must be rejected. Report the failure and stop; '
                        'do not plan or move anything in this turn.')
    commands.append(instruction)
    cli = [sys.executable, '-m', 'emet.app.run_agent', '--config', str(repo / 'configs/emet/default.yaml'),
           '--robot', 'stretch', '--robot-ip', '127.0.0.1', '--device', 'cpu', '--memory-backend', 'dynamem',
           '--state-only-sim', '--max-tool-rounds', '12', '--no-discord', '--no-vl-camera',
           '--headless', '--debug-tools', '--port-offset', str(config.port_offset),
           '--llm', f'openai@{args.base_url}#{args.remote_model}',
           '--set', 'agent.manip_mode=physical', '--set', 'agent.tamp_inputs=privileged',
           '--set', f'agent.native_tamp_policy={args.native_policy}']
    if args.native_task_config:
        cli += ["--native-task-config", str(args.native_task_config.resolve())]
    for command in commands:
        cli += ['--command', command]
    model = mujoco.MjModel.from_xml_path(default_scene_xml_path)
    started_at = time.monotonic()
    with live_table_robot(args.live_sim, out, model, initialize=False) as robot:
        initial = goal_predicates(robot, goals)
        initial_sim_time = robot.data.time
        protocol = {'source_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
                    'cli': cli, 'goals': goals, 'initial_predicates': initial,
                    'single_transfer': args.single_transfer,
                    'native_task_config': None if args.native_task_config is None else json.loads(args.native_task_config.read_text()),
                    'task_instruction': args.task_instruction,
                    'scope': 'actual run-agent CLI; live physics; privileged Stretch; no cameras',
                    'native_policy': args.native_policy,
                    'base_motion': 'checked_unloaded_approach' if args.native_policy == 'bounded_approach' else 'stationary',
                    'cpu_affinity': sorted(os.sched_getaffinity(0)), 'sim_config': args.live_sim.read_text()}
        (out / 'protocol.json').write_text(json.dumps(protocol, indent=2))
        timed_out = False
        with (out / 'agent.log').open('w') as log:
            proc = popen_session(cli, cwd=out, stdout=log, stderr=subprocess.STDOUT)
            try:
                rc = proc.wait(timeout=900)
            except subprocess.TimeoutExpired:
                timed_out = True
                rc = None
            finally:
                terminate_process_tree(proc)
        stable = rc == 0
        if stable:
            for _ in range(40):
                robot.step(.05)
                stable &= all(r['satisfied'] for r in goal_predicates(robot, goals).values())
        rows = [row for p in sorted((out / 'logs/chat').glob('*.jsonl'))
                for row in read_jsonl(p, timed_out=timed_out)]
        outcomes = [row['content'] for row in rows if row['role'] == 'tool']
        audit_path = out / 'actuation.jsonl'
        audit = read_jsonl(audit_path, timed_out=timed_out) if audit_path.exists() else []
        envelopes = []
        for row in outcomes:
            try:
                parsed = json.loads(row.split('] ', 1)[1])
                if isinstance(parsed, dict):
                    envelopes.append(parsed)
            except (ValueError, IndexError):
                pass
        rejection_seen = any(e.get('code') == 'unknown_plan' for e in envelopes)
        physical_goals = rc == 0 and stable and not any(r['satisfied'] for r in initial.values())
        receipt_complete = completion_receipt(envelopes, multi_step=args.native_task_config is not None,
                                             required_objects=public_goals)
        result = {'physical_goals_satisfied': physical_goals, 'execution_completion_verified': receipt_complete,
                  'task_passed': physical_goals and receipt_complete,
                  'agent_integration': integration_evidence(rows),
                  'cli_exit_code': rc, 'timed_out': timed_out,
                  'wall_s': time.monotonic() - started_at,
                  'simulation_s': robot.data.time - initial_sim_time if rc == 0 else None,
                  'failure_boundaries': failure_boundaries(rows),
                  'requested_rejection_observed': rejection_seen if args.reject_first else None,
                  'final_predicates': goal_predicates(robot, goals), 'tool_outcomes': envelopes,
                  'audit_present': audit_path.exists(),
                  'audit_commands': len(audit), 'forbidden_commands': sum(bool(r.get('forbidden')) for r in audit)}
        result['passed'] = result['task_passed'] and result['agent_integration']['result_contracts_valid'] is True and bool(audit) and result['forbidden_commands'] == 0 and (
            not args.reject_first or rejection_seen) and not any(
                row['unexpected_tools'] for row in result['failure_boundaries'])
        (out / 'summary.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
