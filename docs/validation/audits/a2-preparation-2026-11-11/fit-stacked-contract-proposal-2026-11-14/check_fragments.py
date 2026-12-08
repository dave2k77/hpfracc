"Limited schema-fragment checks; NOT full export or semantic validation."

import copy
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"


def load(name):
    return json.loads((INPUTS / name).read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def pointer(document, path):
    value = document
    for part in path.lstrip("/").split("/") if path else []:
        key = part.replace("~1", "/").replace("~0", "~")
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def apply_patch(document, operations):
    value = copy.deepcopy(document)
    for item in operations:
        path = item["path"]
        parent_path, key = path.rsplit("/", 1)
        parent = pointer(value, parent_path)
        key = key.replace("~1", "/").replace("~0", "~")
        if isinstance(parent, list):
            key = int(key)
        if item["op"] == "test":
            assert canonical(parent[key]) == canonical(item["value"])
        elif item["op"] in ("add", "replace"):
            parent[key] = copy.deepcopy(item["value"])
        elif item["op"] == "remove":
            del parent[key]
        else:
            raise AssertionError("unsupported proposal patch operation")
    return value


def main():
    baseline = load("baseline-schema.json")
    schema = load("proposed-schema.json")
    reconstructed = apply_patch(baseline, load("schema-patch.json"))
    assert canonical(reconstructed) == canonical(schema)
    protocol = load("baseline-protocol.json")
    registry = load("proposed-protocol.json")
    assert canonical(apply_patch(protocol, load("protocol-patch.json"))) == canonical(
        registry
    )
    Draft202012Validator.check_schema(schema)
    references = []

    def walk(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if k == "$ref":
                    assert v.startswith("#/"), v
                    pointer(schema, v[1:])
                    references.append(v)
                walk(v)
        elif isinstance(value, list):
            for v in value:
                walk(v)

    walk(schema)
    assert schema["x-artifact-routing"] == baseline["x-artifact-routing"]
    for key in ("raw_array", "exact_array"):
        assert schema["$defs"][key] == baseline["$defs"][key]
    assert (
        schema["$defs"]["request"]["properties"]["caps"]
        == baseline["$defs"]["request"]["properties"]["caps"]
    )
    assert registry["caps"] == protocol["caps"]
    fixtures = load("baseline-fixtures.json")
    overlay = load("fixture-overlay.json")
    case = pointer(fixtures, overlay["baseline_case_pointer"])
    assert case["case_id"] == overlay["case_id"]
    assert (
        hashlib.sha256(canonical(case).encode()).hexdigest()
        == overlay["baseline_case_canonical_sha256"]
    )
    for name, pin in overlay["unchanged_inventories"].items():
        assert len(case[name]) == pin["count"]
        assert (
            hashlib.sha256(canonical(case[name]).encode()).hexdigest()
            == pin["canonical_sha256"]
        )
    for name in case["request"]["candidate_refs"]:
        spec = fixtures["candidates"][name]
        assert spec["rhos_ref"] is None and spec["coefficients_ref"] is None
    contract = registry["profile_contracts"][case["case_id"]]
    assert (
        hashlib.sha256((INPUTS / "predicates.md.txt").read_bytes()).hexdigest()
        == contract["predicates_sha256"]
    )
    assert (
        hashlib.sha256((INPUTS / "proposed-schema.json").read_bytes()).hexdigest()
        == contract["schema_sha256"]
    )
    tests = []

    def check(name, definition, instance, expected, boundary=None):
        validator = Draft202012Validator(
            {"$defs": schema["$defs"], "$ref": "#/$defs/" + definition}
        )
        errors = list(validator.iter_errors(instance))
        actual = not errors
        tests.append(
            {
                "name": name,
                "definition": definition,
                "instance": instance,
                "expected_schema_valid": expected,
                "actual_schema_valid": actual,
                "boundary": boundary,
                "errors": [error.message for error in errors],
            }
        )
        assert actual == expected, name

    unknown = {
        "mode": "eager",
        "status": "unknown",
        "qualifies": None,
        "reasons": ["not_evaluated"],
        "evidence_slot_ids": [],
        "evidence_input_candidate": None,
        "evidence_observation": None,
    }
    observation_ref = {"observation_id": "eager-1-base", "bytes": 1, "sha256": "0" * 64}
    # Deliberately unbound placeholders: field syntax, never actual observations.
    q = unknown | {
        "status": "known_qualifying",
        "qualifies": True,
        "reasons": ["none"],
        "evidence_observation": observation_ref,
    }
    i = unknown | {
        "status": "known_ineligible",
        "qualifies": False,
        "reasons": ["malformed_fit"],
        "evidence_observation": observation_ref,
    }
    check("initial-U", "profile_mode_assessment", unknown, True)
    check(
        "U-with-false-qualification",
        "profile_mode_assessment",
        unknown | {"qualifies": False},
        False,
    )
    check(
        "Q-field-syntax-only",
        "profile_mode_assessment",
        q,
        True,
        ("P04/P05 still require real same-mode evidence and exact mathematics"),
    )
    check(
        "Q-without-observation-reference",
        "profile_mode_assessment",
        q | {"evidence_observation": None},
        False,
    )
    check(
        "Q-with-false-qualification",
        "profile_mode_assessment",
        q | {"qualifies": False},
        False,
    )
    check(
        "I-carrier-reference-syntax",
        "profile_mode_assessment",
        i,
        True,
        ("A reference alone does not establish authenticated ineligibility"),
    )
    check(
        "I-without-evidence-basis",
        "profile_mode_assessment",
        i | {"evidence_observation": None},
        False,
    )
    check(
        "I-with-none-reason",
        "profile_mode_assessment",
        i | {"reasons": ["none"]},
        False,
    )
    check(
        "mode-pair",
        "profile_mode_assessment_pair",
        [unknown, unknown | {"mode": "jit"}],
        True,
    )
    check(
        "duplicate-eager-mode",
        "profile_mode_assessment_pair",
        [unknown, unknown],
        False,
    )
    check(
        "third-mode-entry",
        "profile_mode_assessment_pair",
        [unknown, unknown | {"mode": "jit"}, unknown],
        False,
    )
    check(
        "mode-extra-field",
        "profile_mode_assessment",
        unknown | {"guessed_fit": 0},
        False,
    )
    noqual = {
        "mode": "eager",
        "status": "no_supplied_candidate_meets_bound",
        "selected_id": None,
        "reasons": ["gate_contradiction"],
    }
    check("noqual-with-gate-reason", "profile_mode_decision", noqual, True)
    check(
        "noqual-gate-reason-omitted",
        "profile_mode_decision",
        noqual | {"reasons": ["none"]},
        False,
    )
    check(
        "unknown-decision-cannot-select",
        "profile_mode_decision",
        noqual | {"status": "indeterminate", "selected_id": "fit2-f32-GL"},
        False,
    )
    context = overlay["profile_context_fragment"]
    check("declared-profile-context", "profile_context", context, True)
    check(
        "wrong-profile-context",
        "profile_context",
        context | {"case_id": "FIT-ramp-tau1-f32-GL"},
        False,
    )
    raw_only = context | {
        "inventory_state": "raw_only",
        "raw_only_reasons": ["invalid_type"],
        "occurrences": [],
    }
    check(
        "raw-only-context",
        "profile_context",
        raw_only,
        True,
        (
            "No full input bundle is constructed; P02 raw capture/ow"
            "nership remains untested"
        ),
    )
    check(
        "raw-only-with-typed-occurrences",
        "profile_context",
        raw_only | {"occurrences": context["occurrences"]},
        False,
    )
    check(
        "raw-only-without-global-type-reason",
        "profile_context",
        raw_only | {"raw_only_reasons": ["empty_candidates"]},
        False,
    )
    data = bytes(8)
    malformed_shape = {
        "dtype": "float32",
        "shape": [2, 1],
        "byte_order": "little",
        "layout": "C",
        "nbytes": len(data),
        "raw_hex": data.hex(),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    check(
        "synthetic-wrong-shape-carrier",
        "profile_retained_fit_evidence",
        {"rhos": None, "coefficients": malformed_shape},
        True,
        (
            "Actual shape [2,1] cannot satisfy expected [2] ordinary"
            "-slot predicate; no fit observed"
        ),
    )
    check(
        "empty-retained-carrier",
        "profile_retained_fit_evidence",
        {"rhos": None, "coefficients": None},
        False,
    )
    check(
        "rank-three-outside-carrier-OC01",
        "profile_retained_fit_evidence",
        {"rhos": None, "coefficients": malformed_shape | {"shape": [1, 1, 2]}},
        False,
    )
    check(
        "wrong-length-structural-only",
        "profile_retained_fit_evidence",
        {"rhos": None, "coefficients": malformed_shape | {"nbytes": 4}},
        True,
        (
            "P06/canonical raw-size check must reject; schema syntax"
            " is not byte-relationship validation"
        ),
    )
    history = {
        "state": "unverified",
        "basis": "unavailable",
        "observer_source": None,
        "observed_monotonic_ns": None,
        "control_observed_through_confirmed_exit": None,
        "entry_permitted": None,
        "entry_observed": None,
        "working_observation": None,
        "reasons": ["not_evaluated"],
    }
    check("unverified-stage", "profile_stage_history", history, True)
    check(
        "unknown-history-fake-false-entry",
        "profile_stage_history",
        history | {"entry_observed": False},
        False,
    )
    check(
        "unknown-history-none-reason",
        "profile_stage_history",
        history | {"reasons": ["none"]},
        False,
    )
    never = history | {
        "state": "never_entered",
        "basis": "not_launched",
        "control_observed_through_confirmed_exit": False,
        "entry_permitted": False,
        "entry_observed": False,
        "reasons": ["none"],
    }
    check(
        "never-launched-stage-syntax",
        "profile_stage_history",
        never,
        True,
        (
            "Must agree with actual process/launch evidence; this is"
            " not an event observation"
        ),
    )
    check(
        "nonentry-with-unavailable-basis",
        "profile_stage_history",
        never | {"basis": "unavailable"},
        False,
    )
    check(
        "nonentry-with-entry-observed",
        "profile_stage_history",
        never | {"entry_observed": True},
        False,
    )
    summary = {
        "candidate_id": "fit2-f32-GL",
        "candidate_index": 1,
        "status": "known_mode_disagreement",
        "qualifies": None,
        "reasons": ["mode_disagreement"],
        "mode_assessments": [q, q | {"mode": "jit"}],
    }
    check(
        "D-agreeing-modes-semantic-negative",
        "profile_index_assessment",
        summary,
        True,
        (
            "P05 forbids this; schema-fragment validity deliberately"
            " does not claim aggregate semantic correctness"
        ),
    )
    check(
        "D-cannot-have-false-qualification",
        "profile_index_assessment",
        summary | {"qualifies": False},
        False,
    )
    check(
        "reason-overflow-no-cap-increase",
        "reasons",
        ["incomplete_evidence"] * 33,
        False,
        ("Not a realizability/OC02 proof; duplicate reasons are separately forbidden"),
    )
    report = {
        "scope": (
            "SYNTAX/LOCAL-REFERENCE/PATCH/FRAGMENT CHECKS ONLY; PROPOSED / NOT APPLIED"
        ),
        "python": sys.version,
        "executable": sys.executable,
        "jsonschema_version": importlib.metadata.version("jsonschema"),
        "patches_reconstruct_copies": True,
        "local_ref_occurrences_resolved": len(references),
        "fragment_cases": len(tests),
        "expected_schema_rejections": sum(
            not t["expected_schema_valid"] for t in tests
        ),
        "semantic_boundary_examples": sum(t["boundary"] is not None for t in tests),
        "routes_caps_numeric_envelopes_unchanged": True,
        "scientific_inventories_unchanged": True,
        "future_fit_arrays_still_null": True,
        "complete_export_or_semantic_validator_executed": False,
        "open_compatibility_decisions_resolved": False,
    }
    for name, value in (
        ("schema-fragments.json", tests),
        ("fragment-check-result.json", report),
    ):
        with (HERE.parent / name).open("x") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
