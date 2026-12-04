# Copyright (c) Chris Paxton 2026
#
# Licensed under the Apache License, Version 2.0 (see LICENSE in the repository root).

"""Canonical CHAT and EQA tool metadata, independent of handlers and live IO.

Edit names, prompt descriptions, argument JSON schemas and ``returns_info`` here.
CHAT bindings attach handlers in ``agent.tools``; EQA bindings dispatch through
``agentic.tools``. Session capability/policy gates can remove tools or specialize
schemas, so these declarations are the registry, not the advertised tool list.
Stable names remain part of recorded traces. The human inventory and evidence
contracts live in ``docs/agent_tool_contracts.md``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from emet.agent.skills.modes import AgentMode

_NO_PARAMS: dict[str, Any] = {"type": "object", "properties": {}, "required": []}
_HEAD_VIEW_PARAMS: dict[str, Any] = {
    "type": "object",
    "properties": {
        "pan_rad": {"type": "number", "description": "Absolute head pan joint angle in radians; omit to retain it."},
        "tilt_rad": {"type": "number", "description": "Absolute head tilt joint angle in radians; omit to retain it."},
    },
    "required": [],
}
_HEAD_VIEW_DESCRIPTION = (
    "Optional pan_rad/tilt_rad requests one stationary head view instead of a scan/caption; "
    "the unspecified joint retains its measured angle. Uses advertised robot head limits, "
    "never silently clips. Read returned bounds, requested/measured angles and frame reception. "
    "The head stays at the requested view. A rejected/unconfirmed request is not a successful look. "
    "No base movement, route clearance or object geometry is authorized. "
)


@dataclass(frozen=True)
class SkillSpec:
    """Declarative skill metadata used to assemble mode-specific :class:`Tool` packs."""

    name: str
    modes: frozenset[AgentMode]
    description: str
    parameters: dict[str, Any]
    returns_info: bool = False
    # EQA_EPISODE only: answer mode vs explore mode terminal tool.
    eqa_answer_only: bool = False
    eqa_explore_only: bool = False


def head_view_skill(spec: SkillSpec, capability) -> SkillSpec:
    """Bind optional gaze arguments to the actual session, keeping tool names."""
    if spec.name not in {"describe_scene", "look_around"}:
        return spec
    if capability is None:
        return replace(
            spec,
            parameters=_NO_PARAMS,
            description=spec.description.replace(_HEAD_VIEW_DESCRIPTION, "")
            + " Explicit head aiming is unavailable in this session.",
        )
    properties = {}
    for name, (lo, hi) in zip(("pan_rad", "tilt_rad"), (capability.pan, capability.tilt), strict=True):
        if hi > lo:
            properties[name] = {**_HEAD_VIEW_PARAMS["properties"][name], "minimum": lo, "maximum": hi}
    return replace(spec, parameters={"type": "object", "properties": properties, "required": []})


# Conceptual aliases (different tool *names* per mode; do not rename EQA tools — traces depend on them).
SHARED_SKILL_ALIASES: dict[str, dict[AgentMode, str]] = {
    "in_place_scan": {
        AgentMode.CHAT: "scan_environment",
        AgentMode.EQA_EPISODE: "look_around",
    },
    "explore_motion": {
        AgentMode.CHAT: "explore",
        AgentMode.EQA_EPISODE: "explore_frontier",
    },
}


EQA_SKILL_SPECS: tuple[SkillSpec, ...] = (
    SkillSpec(
        name="read_history",
        modes=frozenset({AgentMode.EQA_EPISODE}),
        description=(
            "Read exact retained text from an archived state message. Copy message_id from an archive "
            "annotation. Optional offset/max_characters paginate it. This returns historical text and "
            "image IDs; recall_image attaches the pixels. No new observation, movement or geometry permission."
        ),
        parameters={
            "type": "object",
            "properties": {
                "message_id": {"type": "string", "description": "Exact archived message_id."},
                "offset": {"type": "integer", "minimum": 0},
                "max_characters": {"type": "integer", "minimum": 1, "maximum": 8000},
            },
            "required": ["message_id"],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="recall_image",
        modes=frozenset({AgentMode.EQA_EPISODE}),
        description=(
            "Attach a retained historical image again on the next model turn. Copy the exact image_id "
            "from an image annotation, not a capture view_id or graph obs_id. This does not move the robot, capture a new "
            "image, confirm current presence, or admit object geometry."
        ),
        parameters={
            "type": "object",
            "properties": {
                "image_id": {"type": "string", "description": "Exact image_id from a pixel attachment annotation."}
            },
            "required": ["image_id"],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="inspect_graph",
        modes=frozenset({AgentMode.EQA_EPISODE}),
        description=(
            "QUERY (no motion): where do the voxel map and graph see the question objects? "
            "Returns detections (kind=proposal, source=voxel, localize_text XYZ) and views "
            "(graph observations). Voxel obs_ids are handles, not camera frames — "
            "investigate(obs_id) to go look. A view at the current camera pose is not the object."
        ),
        parameters=_NO_PARAMS,
        returns_info=True,
    ),
    SkillSpec(
        name="explore_frontier",
        modes=frozenset({AgentMode.EQA_EPISODE}),
        description=(
            "EXPLORE: navigate toward an active frontier to observe new areas and grow map coverage. "
            "Optional 'toward' is a weak semantic coverage bias, not an object position or a "
            "specific place-card destination. Movement validation and target verification are separate."
        ),
        parameters={
            "type": "object",
            "properties": {
                "toward": {
                    "type": "string",
                    "description": (
                        "Optional coverage bias phrase (question object). Does NOT navigate to a "
                        "place card — use investigate(obs_id) for that."
                    ),
                }
            },
            "required": [],
        },
    ),
    SkillSpec(
        name="investigate",
        modes=frozenset({AgentMode.EQA_EPISODE}),
        description=(
            "INVESTIGATE: closer look at a listed detection or place card. Navigates to a "
            "floor sample around that XYZ, captures a NEW camera frame, then verifies/assesses "
            "that frame (not the card id). Voxel/inspect_graph source=voxel handles are "
            "localize_text XYZ, not a stored image. A graph view at the current camera pose "
            "is not the object. Do not investigate frontiers."
        ),
        parameters={
            "type": "object",
            "properties": {
                "obs_id": {
                    "type": "integer",
                    "description": "Investigate-list observation id (not a frontier card).",
                },
                "approach_index": {
                    "type": "integer",
                    "description": (
                        "Optional orbit sample 0..3 around the place. Omit to auto-pick the next unused approach."
                    ),
                },
            },
            "required": ["obs_id"],
        },
    ),
    SkillSpec(
        name="navigate_to_obs",
        modes=frozenset({AgentMode.EQA_EPISODE}),
        description=("Alias for investigate(obs_id). Prefer calling investigate explicitly."),
        parameters={
            "type": "object",
            "properties": {
                "obs_id": {"type": "integer", "description": "Place-card observation id."},
                "approach_index": {
                    "type": "integer",
                    "description": "Optional approach sample; same as investigate.",
                },
            },
            "required": ["obs_id"],
        },
    ),
    SkillSpec(
        name="look_around",
        modes=frozenset({AgentMode.EQA_EPISODE}),
        description=(
            "Refresh camera evidence, map and graph at the current position using the configured scan policy. "
            "When sweeping is disabled this captures the current heading only; it does not turn. "
            "Use rotate_base for an explicit heading change."
            " " + _HEAD_VIEW_DESCRIPTION
        ),
        parameters=_HEAD_VIEW_PARAMS,
    ),
    SkillSpec(
        name="verify_siglip",
        modes=frozenset({AgentMode.EQA_EPISODE}),
        description=(
            "Assess 'phrase' in the current camera view or stored view obs_id. Reports retrieval "
            "proposal scores separately from explicit VLM visual presence and current-view "
            "object geometry admission when available. A missing proposal is not absence; "
            "positive visual presence alone is not admitted object geometry."
        ),
        parameters={
            "type": "object",
            "properties": {
                "phrase": {"type": "string", "description": "Object phrase to verify (e.g. 'sink')."},
                "obs_id": {
                    "type": "integer",
                    "description": (
                        "Observation id to verify. Omit or -1 = live camera now. Voxel detection handles are not views."
                    ),
                },
            },
            "required": ["phrase"],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="submit_answer",
        modes=frozenset({AgentMode.EQA_EPISODE}),
        description=(
            "Submit the final semantic answer text. For MCQ questions, use the selected "
            "option text without its letter label. In model-final mode a supplied answer is committed; "
            "omit it to request a final model read of the evidence. Completion follows the active episode policy. "
            "For localization tasks, a semantic answer cannot replace admitted object geometry."
        ),
        parameters={
            "type": "object",
            "properties": {"answer": {"type": "string", "description": "Final semantic answer text."}},
            "required": [],
        },
        eqa_answer_only=True,
    ),
    SkillSpec(
        name="finish",
        modes=frozenset({AgentMode.EQA_EPISODE}),
        description=(
            "End exploration with a short summary of what was mapped and what remains unresolved. "
            "Completion follows the active episode policy."
        ),
        parameters={
            "type": "object",
            "properties": {"summary": {"type": "string", "description": "One-sentence summary of the mapped area."}},
            "required": [],
        },
        eqa_explore_only=True,
    ),
)


# Chat skill metadata (funcs bind in emet.agent.tools.build_chat_tools).
CHAT_SKILL_SPECS: tuple[SkillSpec, ...] = (
    SkillSpec(
        name="ground_object",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "Localize one visible object from the camera view attached for this decision, without moving. "
            "Uses that snapshot's pixels/depth/calibration even if the camera changes while you decide; "
            "with no camera attachment, captures a view. Returns its decision_view_id when available. "
            "Use when you can see the target and need observed 3D geometry; no search candidate is required. "
            "Include all identifying appearance/spatial constraints in query, e.g. nearest black stool in the foreground. "
            "Returns admitted world XYZ and object/view references, or an explicit abstention with depth/support reasons. "
            "A view reference or voxel search point is not object geometry. "
            "After success, find_objects with the same query can plan an approach using this grounding. "
            "Grounding neither proves route clearance nor authorizes manipulation; those checks remain separate."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Complete object phrase, including identifying attributes or relations; not an EQA question/options.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        returns_info=True,
    ),
    SkillSpec(
        name="plan_task",
        modes=frozenset({AgentMode.CHAT}),
        description="Plan a multi-step task without executing it. Requires a qualified task provider. "
        "Preserve the user's complete final goals. Unsupported strategies fail explicitly.",
        parameters={
            "type": "object",
            "properties": {
                "instruction": {"type": "string", "description": "Complete requested final goals."},
                "strategy": {"type": "string", "enum": ["greedy", "beam", "mcts"], "default": "beam"},
            },
            "required": ["instruction"],
            "additionalProperties": False,
        },
        returns_info=True,
    ),
    SkillSpec(
        name="execute_task_plan",
        modes=frozenset({AgentMode.CHAT}),
        description="Execute a stored multi-step plan once, verifying measured effects after each skill. "
        "Stops immediately on failure or partial progress; do not retry automatically.",
        parameters={
            "type": "object",
            "properties": {"plan_ref": {"type": "string", "description": "Opaque plan handle returned by plan_task."}},
            "required": ["plan_ref"],
            "additionalProperties": False,
        },
        returns_info=True,
    ),
    SkillSpec(
        name="query_memory",
        modes=frozenset({AgentMode.CHAT}),
        description="Questions about the scene (where is X, have I seen Y). Uses graph EQA when enabled, else voxel memory. Returns a final user-facing Answer line (not image numbers). For relations use list_scene_relations; for open-ended views use describe_scene and send_image.",
        parameters={
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Natural language question about the environment or memory.",
                }
            },
            "required": ["question"],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="send_image",
        modes=frozenset({AgentMode.CHAT}),
        description="Capture the head-camera view and attach it to the reply (Discord when connected). Use with describe_scene for 'what do you see', or alone when asked for a photo.",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="explore",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "Navigate to explore and build a map (moves through the space — longer than scan_environment). "
            "Use for 'explore', 'map the room', 'go look around the house'. "
            "For a quick in-place look, prefer scan_environment. "
            "Returns map diagnostics plus last-plan summary (localize source, waypoint count, min clearance, "
            "and outcomes such as user_cancelled / aborted_waypoint_timeout / rejected_low_clearance when "
            "--confirm-nav or safety filters fire). Pair with send_map_snapshot or describe_scene if stuck."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="navigation_diagnostics",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "Text summary of the current 2D voxel map: explored vs obstacle cell counts, base pose in grid, "
            "last motion-plan summary (localize / waypoints / min clearance / confirm-nav or abort outcomes), "
            "and whether the base sits under min_clearance_m of obstacles. "
            "Use after failed explore/find or when the user asks why navigation failed."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="send_map_snapshot",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "Render a top-down RGB view of obstacles vs explored space (cropped to the explored region plus margin), "
            "optionally overlaying the last motion plan, and send to Discord if configured; also logs the same crop "
            "to Rerun at world/map_snapshot/topdown when the live Rerun visualizer is enabled."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="pick_place",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "Returns schema_version=1 JSON with status, code, data, and recovery; inspect these fields, "
            "not message text. For partial execution, inspect the scene before planning another action. "
            "Pick up an object and place it on a receptacle. In simulation, use the guarded "
            "TAMP planner when the live scene supports it; on real hardware use the configured "
            "manipulation controller."
        ),
        parameters={
            "type": "object",
            "properties": {
                "object_name": {
                    "type": "string",
                    "description": "Name of the object to pick up.",
                },
                "receptacle_name": {
                    "type": "string",
                    "description": "Name of the receptacle or surface to place it on.",
                },
            },
            "required": ["object_name", "receptacle_name"],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="plan_pick_place",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "Returns schema_version=1 JSON with status, code, data, and recovery; inspect these fields, "
            "not message text. For partial execution, inspect the scene before planning another action. "
            "Plan, but do not execute, a pick-and-place task. Prefer a task_ref returned by "
            "scene_tasks; otherwise provide object_name and receptacle_name. Returns the "
            "capability path and guarded plan handle. Optional placement_region constrains the "
            "whole object footprint in world XY; currently supported only by native privileged Stretch."
        ),
        parameters={
            "type": "object",
            "properties": {
                "placement_region": {
                    "type": "array",
                    "minItems": 2,
                    "maxItems": 2,
                    "items": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "number"}},
                    "description": "Optional world-frame XY bounds [[xmin,ymin],[xmax,ymax]] in meters. Use grounded geometry, never guessed coordinates.",
                },
                "task_ref": {
                    "type": "string",
                    "description": "Optional task handle: copy verbatim from scene_tasks. Omit when using object/receptacle names; never invent a handle.",
                },
                "object_name": {
                    "type": "string",
                    "description": "Object name when task_ref is not supplied.",
                },
                "receptacle_name": {
                    "type": "string",
                    "description": "Receptacle name when task_ref is not supplied.",
                },
            },
            "required": [],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="execute_pick_place_plan",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "Returns schema_version=1 JSON with status, code, data, and recovery; inspect these fields, "
            "not message text. For partial execution, inspect the scene before planning another action. "
            "Execute a plan_ref returned by plan_pick_place after rechecking the live scene "
            "and manipulation capability. Plans are one-shot and stale plans are refused. "
            "After each execution, read its outcome and rediscover before planning the next task. "
            "A partial or unknown outcome requires inspection, never replay of the consumed plan."
        ),
        parameters={
            "type": "object",
            "properties": {
                "plan_ref": {
                    "type": "string",
                    "description": "Opaque plan handle: copy verbatim from plan_pick_place; never invent or reuse a consumed handle.",
                }
            },
            "required": ["plan_ref"],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="find_objects",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "Find and navigate to an object or location by name. Returns last-plan summary "
            "(localize source, waypoints, min clearance) and outcomes such as user_cancelled / "
            "aborted_waypoint_timeout / rejected_low_clearance when --confirm-nav or safety filters fire. "
            "On cancel/abort/reject, do not blindly retry — use navigation_diagnostics or ask the user."
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Object or location name to find.",
                }
            },
            "required": ["text"],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="describe_scene",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "With no arguments, caption the current head camera without motion; optionally ground with known map labels. "
            + _HEAD_VIEW_DESCRIPTION
            + "The next coordinator round receives the latest camera image; inspect it before ground_object. "
            "Queues the head photo for Discord; stored crops use send_object_image. "
            'Use an empty JSON "message" on the tool-call turn and respond after [Tool results].'
        ),
        parameters=_HEAD_VIEW_PARAMS,
        returns_info=True,
    ),
    SkillSpec(
        name="say",
        modes=frozenset({AgentMode.CHAT}),
        description="Speak text to the user via TTS (text-to-speech). Use to announce what you are doing.",
        parameters={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "The message to speak aloud.",
                }
            },
            "required": ["text"],
        },
    ),
    SkillSpec(
        name="wave",
        modes=frozenset({AgentMode.CHAT}),
        description="Wave at a person (e.g. when greeting or saying goodbye).",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    SkillSpec(
        name="nod_head",
        modes=frozenset({AgentMode.CHAT}),
        description="Nod the robot's head (e.g. to indicate yes or agreement).",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    SkillSpec(
        name="shake_head",
        modes=frozenset({AgentMode.CHAT}),
        description="Shake the robot's head (e.g. to indicate no or disagreement).",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    SkillSpec(
        name="avert_gaze",
        modes=frozenset({AgentMode.CHAT}),
        description="Avert the robot's gaze (look away).",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    SkillSpec(
        name="go_home",
        modes=frozenset({AgentMode.CHAT}),
        description="Navigate the robot back to its starting position. Requires a map from prior exploration.",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    SkillSpec(
        name="observe_floor",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "For a rejected unknown footprint, set target_blocker=true to aim at its missing region "
            "with at most two bounded head captures (overrides pan/tilt). "
            "Look downward with the head without moving the base; update the map from fresh RGB-D. "
            "Use for insufficient_floor_coverage, or to check nearby floor after no_reachable_workspace. "
            "This does not guarantee clearance: replan after observing. Requires a movable head, "
            "measured pose, and fresh calibrated depth. Optional pan_rad selects an absolute head pan "
            "in [-1, 1] radians to inspect adjacent floor instead of repeating the same view; "
            "omit to retain measured pan. Optional tilt_rad defaults to -1.0 and must fit the advertised "
            "robot head range with a downward upper bound of -0.7; legacy bridges use [-1.4, -0.7]. "
            "Returned head_inspection_bounds_rad records the active bounds. Check footprint_before/after, not total map growth. "
            "If blocking cells remain, change the view within these bounds or stop. The base stays stationary. "
            "The agent-facing inspection restores the previous measured gaze and captures a fresh task view. "
            "Set recover=true to explicitly allow a bounded blind-spawn recovery using up to two stationary views "
            "and one short, independently validated base move."
        ),
        parameters={
            "type": "object",
            "properties": {
                "recover": {
                    "type": "boolean",
                    "description": "Allow the bounded recovery selector to move the base if it finds a validated sweep.",
                },
                "target_blocker": {
                    "type": "boolean",
                    "description": "Aim at a currently unknown rejected-footprint cell.",
                },
                "pan_rad": {
                    "type": "number",
                    "minimum": -1.0,
                    "maximum": 1.0,
                    "description": "Absolute head pan in radians; omit to retain measured pan.",
                },
                "tilt_rad": {
                    "type": "number",
                    "maximum": -0.7,
                    "description": "Absolute downward tilt within reported head inspection bounds; default -1.0.",
                },
            },
            "required": [],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="scan_environment",
        modes=frozenset({AgentMode.CHAT}),
        description="Rotate in place through a full ≈360° scan to update the map and save memory. Use for 'look around', 'scan the room', or a full in-place survey — not for a single turn (use rotate_base) or a short drive (use move_forward). After scanning, you may call describe_scene to report the new view.",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="rotate_base",
        modes=frozenset({AgentMode.CHAT}),
        description="Rotate the wheeled base in place by a relative yaw in degrees (positive = left/CCW, negative = right/CW). Pass an explicit angle: turn around → 180, turn right → -90, turn left → 90, slight turn → ±30–45. 'rotate back' / 'turn back' means NEGATE the previous rotate (e.g. after +45 use -45) — NOT 180 (that is 'turn around'). For 'look at / face / go toward X' when you have a named object, prefer face_toward.",
        parameters={
            "type": "object",
            "properties": {
                "degrees": {
                    "type": "number",
                    "description": "Relative yaw in degrees (e.g. 180, -90, 45, or -last for 'back').",
                    "minimum": -180,
                    "maximum": 180,
                }
            },
            "required": ["degrees"],
            "additionalProperties": False,
        },
        returns_info=True,
    ),
    SkillSpec(
        name="face_toward",
        modes=frozenset({AgentMode.CHAT}),
        description="Rotate in place to face a named object from the scene graph / map (computes yaw toward its remembered XY). Use for 'look at the aquarium', 'face the shelf', 'turn toward the TV'. Does NOT drive closer — follow with describe_scene. Prefer this over a blind rotate_base(±45) when the object is known. If the object is unknown, fall back to rotate_base or ask.",
        parameters={
            "type": "object",
            "properties": {
                "object_label": {
                    "type": "string",
                    "description": "Object name to face (e.g. aquarium, shelf, cardboard box).",
                }
            },
            "required": ["object_label"],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="move_forward",
        modes=frozenset({AgentMode.CHAT}),
        description="Request a bounded forward observation move along the current base heading. Pass explicit meters (0 to 1.5). No grounded object ID is needed. Validated physical navigation rejects unsafe or unknown swept space; a command is not proof of travel. Read measured progress and capture status before deciding the next action. If floor coverage is missing, use observe_floor when available. Use rotate_base for turning.",
        parameters={
            "type": "object",
            "properties": {
                "meters": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1.5,
                    "description": "Forward distance in meters (required). 0.1 for a small nudge / 'a bit'; 0.5 for half a meter; 1.0 for a meter.",
                }
            },
            "required": ["meters"],
            "additionalProperties": False,
        },
        returns_info=True,
    ),
    SkillSpec(
        name="take_picture",
        modes=frozenset({AgentMode.CHAT}),
        description="Run the configured local head-camera capture command and queue an available head photo for the reply. Missing camera data is an explicit failure; command completion alone does not verify local storage. Prefer send_image for photo-only requests or describe_scene for a caption.",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="take_ee_picture",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "Capture the wrist/end-effector camera AFTER a successful aim_arm_at in this session "
            "(no further arm motion). Refuses without a prior successful aim — bare wrist capture "
            "is not a closer look. Prefer face_toward + describe_scene (head camera) when aim is "
            "unavailable. On Innate Mars the wrist stream is often missing."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="aim_arm_at",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "Point the arm / wrist camera at a named object (localize + kinematic EE aim when "
            "available). On success you may call take_ee_picture once. If aim fails or is "
            "unavailable, prefer face_toward + describe_scene (head camera) instead of claiming "
            "a closer look."
        ),
        parameters={
            "type": "object",
            "properties": {
                "object_label": {
                    "type": "string",
                    "description": "Object or region to aim at (e.g. cables, red cup).",
                }
            },
            "required": ["object_label"],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="hand_over",
        modes=frozenset({AgentMode.CHAT}),
        description="Hand the held object to a person (find person, navigate, extend arm).",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    SkillSpec(
        name="query_scene_graph",
        modes=frozenset({AgentMode.CHAT}),
        description="Embodied where/what questions using GraphEQA (objects, 3D positions) when enabled. Returns Answer / Location / Confidence for the user (not internal image ids). Otherwise dumps the open-vocab spatial scene graph. Prefer for 'where is', 'what color', 'is there'.",
        parameters={
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "Natural language question about the scene graph / objects.",
                }
            },
            "required": ["question"],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="list_scene_relations",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "List objects and spatial relations (near, on, on_floor, supports). "
            "Uses the Dynagraph / GraphEQA memory plug-in when present; otherwise the "
            "open-vocab scene graph. Use for 'what objects are in the room' and "
            "structured connectivity questions."
        ),
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="send_object_image",
        modes=frozenset({AgentMode.CHAT}),
        description="Send the robot's last stored crop image for a named object from the open-vocab scene graph (not the live camera). Use after the object has been observed while mapping.",
        parameters={
            "type": "object",
            "properties": {
                "object_label": {
                    "type": "string",
                    "description": "Object name or label (e.g. red cylinder).",
                }
            },
            "required": ["object_label"],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="set_receptacle_state",
        modes=frozenset({AgentMode.CHAT}),
        description="Returns schema_version=1 JSON. Simulator-assisted receptacle open/close "
        "using a scene_tasks handle; joint teleport, no collision guarantee. "
        "Verify status and replan afterward; partial means inspect before continuing.",
        parameters={
            "type": "object",
            "properties": {
                "task_ref": {"type": "string", "description": "Current scene_tasks handle."},
                "state": {"type": "string", "enum": ["open", "closed"]},
            },
            "required": ["task_ref", "state"],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="scene_tasks",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "Returns schema_version=1 JSON with status, code, data, and recovery; inspect these fields, "
            "not message text. After partial execution stop and wait for a new user request. "
            "For task-state inspection on an authorized recovery request, call scene_tasks before a fresh plan. "
            "Choose only listed session tools. Enumerate tasks from the configured input provider. "
            "If discovery_only is true, report proposals and unavailable capabilities; do not plan or execute. "
            "Candidates are not promises of reachable grasps or feasible placement. Inspect the "
            "returned mode, inputs, and assistance before use; native contact does not imply "
            "observed perception or native articulation. Returns opaque semantic task_ref handles "
            "for plan_pick_place without exposing simulator body IDs. Use when asked 'what can you pick "
            "up and where can you put it'."
        ),
        parameters={
            "type": "object",
            "properties": {
                "object_filter": {
                    "type": "string",
                    "description": "Optional single category substring (e.g. 'bowl'). Omit for a bound multi-step task session, which requires complete role/occupancy discovery. Never concatenate names.",
                },
                "robot": {
                    "type": "string",
                    "description": "Optional robot identifier (e.g. 'stretch', 'sourccey', 'rby1'). Omit to use the connected robot; never put input or execution mode here.",
                },
            },
            "required": [],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="ask_user",
        modes=frozenset({AgentMode.CHAT}),
        description=(
            "Ask the user a clarifying, permission, or help question and wait for their answer. "
            "Use when a request is ambiguous, when a motion was refused (e.g. low clearance) and "
            "you need permission to relax/retry, or when you are uncertain. Speak the question and "
            "send it to Discord if connected, then stop — the user's next message is their answer."
        ),
        parameters={
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "The question to ask the user."},
            },
            "required": ["question"],
        },
        returns_info=True,
    ),
    SkillSpec(
        name="quit",
        modes=frozenset({AgentMode.CHAT}),
        description="End the conversation and stop the robot. Use when the user says goodbye or asks to stop.",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
)

CHAT_EXCLUSIVE_TOOL_NAMES: frozenset[str] = frozenset(s.name for s in CHAT_SKILL_SPECS)

# EQA-only skills (must not appear in the CHAT pack by default).
EQA_EXCLUSIVE_TOOL_NAMES: frozenset[str] = frozenset(spec.name for spec in EQA_SKILL_SPECS)


def eqa_specs_for_submode(submode: str) -> tuple[SkillSpec, ...]:
    """Filter EQA specs for answer vs explore terminal tool."""
    explore = str(submode).lower() == "explore"
    out: list[SkillSpec] = []
    for spec in EQA_SKILL_SPECS:
        if spec.eqa_answer_only and explore:
            continue
        if spec.eqa_explore_only and not explore:
            continue
        out.append(spec)
    return tuple(out)


def skill_names_for_mode(mode: AgentMode, *, eqa_submode: str = "answer") -> frozenset[str]:
    """Expected tool names for a mode (EQA from specs; CHAT from exclusive set)."""
    if mode is AgentMode.EQA_EPISODE:
        return frozenset(s.name for s in eqa_specs_for_submode(eqa_submode))
    if mode is AgentMode.CHAT:
        return CHAT_EXCLUSIVE_TOOL_NAMES
    raise ValueError(f"Unknown AgentMode: {mode!r}")
