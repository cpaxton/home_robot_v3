# First harness audit figure inputs

This snapshot preserves initial and recovered cross-simulator outcomes from
the frozen assessment revision. See the
[assessment report](../../../docs/experiments/harness_assessment_20261119.md)
for interpretation and remaining gates.

- [Capability matrix](capability_matrix.md) and [per-case ledger](case_outcomes.json)
  with source and raw-artifact hashes. Null time fields mark unavailable clocks.
- [Outcomes and cost](../../figures/harness_assessment_outcomes_20261119.pdf)
  groups results by evidence tier and retains pending and blocked assignments.
- [Recorded examples](../../figures/harness_assessment_recorded_20261119.pdf)
  show the lowest-ID history success and absent-target failure. The exact
  render and answer references are in [recorded_examples.json](recorded_examples.json).
- [Live Stretch trace](../../figures/harness_assessment_trace_20261119.pdf)
  shows the sampled base poses and turn-boundary RGB. See
  [active_trace_cap-dev-01.json](active_trace_cap-dev-01.json) for frame hashes.
  The displayed frames are the bridge measurements. Model attachments are
  retained separately in the raw HTTP traces.

The manifest's `base_source` identifies the source revision used to freeze the
assessment protocol and tool inventory. A ledger row's `source_sha` identifies
the runtime revision used for that case, which can differ from the baseline.

The archived [JSON ledger](case_outcomes.json) includes recovery notes and
raw-artifact retention flags. With the original run inputs,
[`summarize_harness_assessment.py`](../../../scripts/summarize_harness_assessment.py)
exports `case_outcomes.csv`, `capability_matrix.md`, and `summary.json`.
The CSV contains the per-case outcomes. The JSON ledger preserves the historical
recovery annotations.

Absolute paths record locations on the machine that ran the assessment.
`raw_artifact_retained: false` identifies inputs lost when the reboot cleared
the temporary files. Recovered inputs marked as retained were saved outside
version control, including the supervisor log and Habitat bundles under
`logs/harness-assessment-resume-20261119/recovered`. The hashes record the
original inputs for provenance. Verifying a hash or regenerating a figure
that uses those inputs requires a copy of the corresponding raw files, which
are unavailable from a repository checkout.

- [Recovered Habitat EQA maps](../../figures/harness_assessment_habitat_eqa_20261119.pdf)
  and [map hashes](recovered_eqa_maps.json).
- [Interruption and renderer preflight receipt](reboot_recovery.json).

- [Stretch floor pair](stretch_floor_pair.json) records the occupied-route refusal,
  the timed-out clear run, and the passive pose samples supporting its forward progress.
