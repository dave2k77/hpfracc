"""Finite draft-control checks only; NOT a selector/exporter implementation.

Inputs are copied declared logical controls, with stipulated history and causes.
No fitter, numerical worker, resource ledger or complete export is exercised.
"""

import itertools
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
NAMES = {
    "Q": "known_qualifying",
    "R": "known_rejected_by_bound",
    "I": "known_ineligible",
    "U": "unknown",
    "D": "known_mode_disagreement",
}


def aggregate(eager, jit):
    if "U" in (eager, jit):
        return "U"
    return eager if eager == jit else "D"


def characterize(control, mutation=None):
    """Compute only the facts in the bounded declared control domain."""
    vectors = {mode: control[mode] for mode in ("eager", "jit")}
    assert all(len(v) == 3 and set(v) <= set("QRIU") for v in vectors.values())
    assert control["working_completion_proved"] is False
    agg = [
        aggregate(e, j) for e, j in zip(vectors["eager"], vectors["jit"], strict=True)
    ]
    unknown = [
        f"{mode}:{i}"
        for mode, vector in vectors.items()
        for i, s in enumerate(vector)
        if s == "U"
    ]
    failed_modes = [
        mode
        for mode, vector in vectors.items()
        if "U" not in vector and "Q" not in vector
    ]
    if mutation == "unknown_means_noqualifier":
        failed_modes = [mode for mode, vector in vectors.items() if "Q" not in vector]
    reasons = set(control["other_established_base_gate_failures"])
    if unknown:
        reasons.add(control["unknown_base_cause"])
    if "D" in agg:
        reasons.add("mode_disagreement")
    if failed_modes:
        reasons.add("gate_contradiction")
    if control["established_working_failure"] is not None:
        reasons.add(control["established_working_failure"])
    if control["entry_history"] == "unavailable":
        reasons.add("timing_unavailable")
    if mutation == "first_outcome_reason_only":
        if unknown:
            reasons = {control["unknown_base_cause"]}
        elif "D" in agg:
            reasons = {"mode_disagreement"}
    known_prohibition = bool(
        "D" in agg or failed_modes or control["other_established_base_gate_failures"]
    )
    history = control["entry_history"]
    assert history in ("entered", "never_entered", "unavailable")
    if history == "entered":
        descendants = "retain_observed_and_mark_missing_unavailable"
    elif history == "unavailable":
        descendants = "unknown/timing_unavailable"
    elif known_prohibition:
        descendants = "not_applicable/stage_not_used"
    else:
        descendants = "not_evaluated/not_evaluated"
    if (
        mutation == "unknown_masks_prohibition"
        and unknown
        and history == "never_entered"
    ):
        descendants = "not_evaluated/not_evaluated"
    if mutation == "entered_history_erased" and known_prohibition:
        descendants = "not_applicable/stage_not_used"
    if (
        mutation == "unknown_history_means_nonentry"
        and history == "unavailable"
        and known_prohibition
    ):
        descendants = "not_applicable/stage_not_used"
    return {
        "aggregate": agg,
        "gate_contradiction_modes": failed_modes,
        "base_unknown_locations": unknown,
        "request_reason_membership": sorted(reasons),
        "derivative_pending_disposition": descendants,
        # Every declared control expressly lacks complete working evidence.
        # This is NOT an implementation of the general terminal result rules.
        "overall_status": "indeterminate",
        "overall_selected_id": None,
    }


def normalized(expected):
    result = dict(expected)
    result["request_reason_membership"] = sorted(result["request_reason_membership"])
    return result


def main():
    original = (INPUTS / "original.md.txt").read_text()
    revised = (INPUTS / "revision.md.txt").read_text()
    changes = json.loads((INPUTS / "revision-changes.json").read_text())
    reconstructed = original
    for change in changes["changes"]:
        assert reconstructed.count(change["before"]) == 1
        reconstructed = reconstructed.replace(change["before"], change["after"], 1)
    assert reconstructed == revised
    link = (
        "[initial drafting plan](../../../../developer/a2-fit-stacked-followup-plan.md)"
    )
    assert link in revised
    assert "Authorization: *** plan]" not in revised
    assert "DRAFT / NOT ADOPTED" in revised
    assert (INPUTS / "candidate-pair-table.json").read_bytes() == (
        INPUTS / "original-pair-table.json"
    ).read_bytes()
    pair_rows = json.loads((INPUTS / "candidate-pair-table.json").read_text())["rows"]
    lookup = {(r["eager"], r["jit"]): r for r in pair_rows}
    assert len(lookup) == len(pair_rows) == 16
    for e, j in itertools.product("QRIU", repeat=2):
        result = aggregate(e, j)
        row = lookup[NAMES[e], NAMES[j]]
        assert row["aggregate_status"] == NAMES[result]
        assert (
            row["aggregate_qualifies"]
            is {"Q": True, "R": False, "I": False, "D": None, "U": None}[result]
        )
    document = json.loads((INPUTS / "combined-cases.json").read_text())
    controls = document["cases"]
    assert len(controls) == len({c["id"] for c in controls})
    outputs = {}
    for control in controls:
        got = characterize(control)
        assert got == normalized(control["expected"]), control["id"]
        outputs[control["id"]] = got
    # The requested reviewer examples must actually be present, not just named.
    verdict = json.loads((INPUTS / "original-review-verdict.json").read_text())
    required = [verdict["required_clarifications"][0]["example_supplied_order_8_2_4"]]
    required += verdict["required_clarifications"][1]["examples_supplied_order_8_2_4"]
    for example in required:
        assert any(
            c["eager"] == example["eager"] and c["jit"] == example["jit"]
            for c in controls
        )
    mutations = {}
    for mutation in (
        "unknown_masks_prohibition",
        "first_outcome_reason_only",
        "unknown_means_noqualifier",
        "entered_history_erased",
        "unknown_history_means_nonentry",
    ):
        rejected = [
            c["id"]
            for c in controls
            if characterize(c, mutation) != normalized(c["expected"])
        ]
        assert rejected, mutation
        mutations[mutation] = rejected
    # Exhaustive logical guard coverage. These are not observed executions.
    counts = Counter()
    vectors = list(itertools.product("QRIU", repeat=3))
    for eager, jit in itertools.product(vectors, repeat=2):
        control = {
            "eager": eager,
            "jit": jit,
            "entry_history": "never_entered",
            "other_established_base_gate_failures": [],
            "established_working_failure": None,
            "unknown_base_cause": "incomplete_evidence",
            "working_completion_proved": False,
        }
        got = characterize(control)
        # A second formulation: mode no-qualifier failure is membership in {R,I}^3.
        independently_failed = [
            m
            for m, v in (("eager", eager), ("jit", jit))
            if all(s in {"R", "I"} for s in v)
        ]
        assert got["gate_contradiction_modes"] == independently_failed
        expected_unknown = [
            f"{m}:{i}"
            for m, v in (("eager", eager), ("jit", jit))
            for i, s in enumerate(v)
            if s == "U"
        ]
        assert got["base_unknown_locations"] == expected_unknown
        has_known_difference = any(
            e != j and e != "U" and j != "U" for e, j in zip(eager, jit, strict=True)
        )
        semantically_forbidden = has_known_difference or bool(independently_failed)
        assert (
            got["derivative_pending_disposition"] == "not_applicable/stage_not_used"
        ) == semantically_forbidden
        assert ("gate_contradiction" in got["request_reason_membership"]) == bool(
            independently_failed
        )
        assert (
            "mode_disagreement" in got["request_reason_membership"]
        ) == has_known_difference
        assert ("incomplete_evidence" in got["request_reason_membership"]) == bool(
            expected_unknown
        )
        counts["logical_vector_pairs"] += 1
        if has_known_difference and expected_unknown:
            counts[
                "D_and_U_preserve_base_unknown_and_mark_never_entered_descendants_unused"
            ] += 1
        if independently_failed and (has_known_difference or expected_unknown):
            counts["gate_contradiction_retained_under_D_or_U"] += 1
    report = {
        "scope": "AUTHOR STATIC DRAFT CHECKS; NOT ADOPTED; INDEPENDENT REVIEW PENDING",
        "candidate_pair_rows_unchanged_and_checked": len(pair_rows),
        "declared_controls_checked": len(controls),
        "control_results": outputs,
        "logical_enumeration": dict(counts),
        "deliberately_wrong_semantic_variants_rejected_by_controls": mutations,
        "negative_controls_are_historical_source_failures": False,
        "targeted_text_replacements_reproduced": len(changes["changes"]),
        "authorization_link_syntax_checked": True,
        "numerical_execution_or_resource_ledger": False,
        "schema_complete_export_or_policy_adoption": False,
    }
    output = HERE.parent / "logical-check-result.json"
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
