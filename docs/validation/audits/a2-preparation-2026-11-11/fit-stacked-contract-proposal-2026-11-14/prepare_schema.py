"""Prepare a PROFILE-ONLY schema copy and patch; never edit the frozen packet.

No selector, exporter, numerical worker or resource model is implemented here.
Generated documents remain PROPOSED / NOT APPLIED.
"""

import copy
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "record-schemas.json"
CASE = "FIT-stacked-tau1-f32-GL"
POLICY = "a2-fit-stacked-mixed-mode-v2-proposed"
SCHEMA_ID = "urn:hpfracc:a2:fit-stacked:mixed-mode:records:v2-proposed"


def ref(name):
    return {"$ref": "#/$defs/" + name}


def nullable(value):
    return {"anyOf": [value, {"type": "null"}]}


def obj(properties):
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties),
        "properties": properties,
    }


def array(items, minimum=0, maximum=2048, unique=False):
    result = {"type": "array", "items": items, "minItems": minimum, "maxItems": maximum}
    if unique:
        result["uniqueItems"] = True
    return result


def pair(definition):
    return {
        "type": "array",
        "minItems": 2,
        "maxItems": 2,
        "items": False,
        "prefixItems": [
            {"allOf": [ref(definition), {"properties": {"mode": {"const": mode}}}]}
            for mode in ("eager", "jit")
        ],
    }


def when(prop, value, then):
    return {
        "if": {"properties": {prop: {"const": value}}, "required": [prop]},
        "then": then,
    }


def properties(**values):
    return {"properties": values}


def patch_diff(before, after, pointer=""):
    "Produce deterministic RFC 6902 object edits; arrays replaced atomically."
    if before == after:
        return []
    if isinstance(before, dict) and isinstance(after, dict):
        result = []
        for key in sorted(set(before) - set(after)):
            token = key.replace("~", "~0").replace("/", "~1")
            result.append({"op": "remove", "path": pointer + "/" + token})
        for key in sorted(set(after) - set(before)):
            token = key.replace("~", "~0").replace("/", "~1")
            result.append(
                {"op": "add", "path": pointer + "/" + token, "value": after[key]}
            )
        for key in sorted(set(before) & set(after)):
            token = key.replace("~", "~0").replace("/", "~1")
            result += patch_diff(before[key], after[key], pointer + "/" + token)
        return result
    return [{"op": "replace", "path": pointer, "value": after}]


def main():
    raw = BASE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == (
        "352939c1ff381276a22173f39d8ab02b370be4456740df96fa90c467dca4c706"
    )
    baseline = json.loads(raw)
    schema = copy.deepcopy(baseline)
    schema["$id"] = SCHEMA_ID
    schema["title"] = "PROPOSED / NOT APPLIED: FIT-stacked mode-aware profile records"
    schema["$comment"] = (
        "Profile-only candidate; baseline v1 remains authoritati"
        "ve. See predicates.md and OPEN-DECISIONS.md."
    )
    schema["x-profile-scope"] = {
        "case_id": CASE,
        "policy_id": POLICY,
        "baseline_schema_sha256": hashlib.sha256(raw).hexdigest(),
        "dispatch": (
            "Trusted profile registration selects this schema; never"
            " fall back to v1 for this profile once a future amendme"
            "nt is applied. Other profiles continue to use unchanged"
            " v1."
        ),
    }
    old_reasons = baseline["$defs"]["reason"]["enum"]
    assert "mode_disagreement" not in old_reasons

    def extend_reasons(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "enum" and item == old_reasons:
                    value[key] = item + ["mode_disagreement"]
                else:
                    extend_reasons(item)
        elif isinstance(value, list):
            for item in value:
                extend_reasons(item)

    extend_reasons(schema)
    defs = schema["$defs"]
    # Scope dispatch is also enforced by identity-bearing record fields.
    for definition in defs.values():
        for field in ("case_id", "request_id"):
            if field in definition.get("properties", {}):
                if definition is defs["bounded_failure"]:
                    definition["properties"][field] = {"enum": [CASE, None]}
                else:
                    definition["properties"][field] = {"const": CASE}
        if "policy_id" in definition.get("properties", {}):
            definition["properties"]["policy_id"] = {"const": POLICY}
    reasons = ref("reasons")
    id_list = array(ref("id"), unique=True)
    occurrence_index = {"type": "integer", "minimum": 0, "maximum": 31}
    record_bytes = {"type": "integer", "minimum": 1, "maximum": 16777216}
    defs["profile_observation_ref"] = obj(
        {"observation_id": ref("id"), "bytes": record_bytes, "sha256": ref("sha")}
    )
    defs["profile_process_ref"] = obj(
        {
            "path": {"const": "records/process.json"},
            "bytes": record_bytes,
            "sha256": ref("sha"),
        }
    )
    # A slot disposition is not a legal carrier for wrong-shaped returned data.
    # This carrier is deliberately limited to the existing raw_array envelope.
    defs["profile_retained_fit_evidence"] = obj(
        {"rhos": nullable(ref("raw_array")), "coefficients": nullable(ref("raw_array"))}
    )
    defs["profile_retained_fit_evidence"]["anyOf"] = [
        properties(rhos=ref("raw_array")),
        properties(coefficients=ref("raw_array")),
    ]
    mode_statuses = [
        "known_qualifying",
        "known_rejected_by_bound",
        "known_ineligible",
        "unknown",
    ]
    mode = {"enum": ["eager", "jit"]}
    known_bad = [
        "invalid_type",
        "configuration_mismatch",
        "malformed_fit",
        "nonfinite_fit",
        "negative_coefficient",
        "invalid_rho",
    ]
    defs["profile_mode_assessment"] = obj(
        {
            "mode": mode,
            "status": {"enum": mode_statuses},
            "qualifies": {"type": ["boolean", "null"]},
            "reasons": reasons,
            "evidence_slot_ids": id_list,
            "evidence_input_candidate": nullable(occurrence_index),
            "evidence_observation": nullable(ref("profile_observation_ref")),
        }
    )
    defs["profile_mode_assessment"]["allOf"] = [
        when(
            "status",
            "known_qualifying",
            properties(
                qualifies={"const": True},
                reasons={"const": ["none"]},
                evidence_observation=ref("profile_observation_ref"),
            ),
        ),
        when(
            "status",
            "known_rejected_by_bound",
            properties(
                qualifies={"const": False},
                reasons={"const": ["none"]},
                evidence_observation=ref("profile_observation_ref"),
            ),
        ),
        when(
            "status",
            "known_ineligible",
            {
                "allOf": [
                    properties(
                        qualifies={"const": False},
                        reasons=array({"enum": known_bad}, 1, 32, True),
                    ),
                    {
                        "anyOf": [
                            properties(evidence_input_candidate=occurrence_index),
                            properties(
                                evidence_observation=ref("profile_observation_ref")
                            ),
                        ]
                    },
                ]
            },
        ),
        when(
            "status",
            "unknown",
            properties(
                qualifies={"const": None},
                reasons={"allOf": [reasons, {"not": {"contains": {"const": "none"}}}]},
            ),
        ),
    ]
    defs["profile_mode_assessment_pair"] = pair("profile_mode_assessment")
    defs["profile_mode_decision"] = obj(
        {
            "mode": mode,
            "status": {
                "enum": [
                    "selected",
                    "no_supplied_candidate_meets_bound",
                    "indeterminate",
                ]
            },
            "selected_id": nullable(ref("id")),
            "reasons": reasons,
        }
    )
    defs["profile_mode_decision"]["allOf"] = [
        when("status", "selected", properties(selected_id=ref("id"))),
        when(
            "status",
            "no_supplied_candidate_meets_bound",
            properties(
                selected_id={"const": None},
                reasons={
                    "allOf": [reasons, {"contains": {"const": "gate_contradiction"}}]
                },
            ),
        ),
        when("status", "indeterminate", properties(selected_id={"const": None})),
    ]
    defs["profile_mode_decision_pair"] = pair("profile_mode_decision")
    defs["profile_mode_inventory"] = obj(
        {
            "mode": mode,
            "base_observation_id": ref("id"),
            "base_evidence_slot_ids": id_list,
        }
    )
    defs["profile_mode_inventory_pair"] = pair("profile_mode_inventory")
    defs["profile_occurrence_inventory"] = obj(
        {
            "candidate_index": occurrence_index,
            "candidate_id": ref("id"),
            "modes": ref("profile_mode_inventory_pair"),
        }
    )
    defs["profile_context"] = obj(
        {
            "contract_id": {"const": POLICY},
            "case_id": {"const": CASE},
            "inventory_state": {"enum": ["typed_occurrences", "raw_only"]},
            "raw_only_reasons": reasons,
            "occurrences": array(ref("profile_occurrence_inventory"), 0, 32),
        }
    )
    defs["profile_context"]["allOf"] = [
        when(
            "inventory_state",
            "typed_occurrences",
            properties(raw_only_reasons={"const": ["none"]}),
        ),
        when(
            "inventory_state",
            "raw_only",
            properties(
                occurrences={"const": []},
                raw_only_reasons={
                    "allOf": [
                        reasons,
                        {"contains": {"const": "invalid_type"}},
                        {
                            "items": {
                                "enum": [
                                    "invalid_type",
                                    "invalid_tau",
                                    "duplicate_id",
                                    "duplicate_content",
                                    "empty_candidates",
                                ]
                            }
                        },
                    ]
                },
            ),
        ),
    ]
    aggregate = defs["assessment"]
    aggregate["properties"]["candidate_index"] = occurrence_index
    aggregate["properties"]["status"]["enum"].append("known_mode_disagreement")
    aggregate["properties"]["mode_assessments"] = ref("profile_mode_assessment_pair")
    aggregate["required"].append("mode_assessments")
    aggregate["allOf"] = [
        when("status", "known_qualifying", properties(qualifies={"const": True})),
        when(
            "status", "known_rejected_by_bound", properties(qualifies={"const": False})
        ),
        when("status", "known_ineligible", properties(qualifies={"const": False})),
        when("status", "unknown", properties(qualifies={"const": None})),
        when(
            "status",
            "known_mode_disagreement",
            properties(
                qualifies={"const": None},
                reasons={
                    "allOf": [reasons, {"contains": {"const": "mode_disagreement"}}]
                },
            ),
        ),
    ]
    compact = copy.deepcopy(aggregate)
    del compact["properties"]["slots"]
    compact["required"].remove("slots")
    defs["profile_index_assessment"] = compact
    # Proposed observation of stage-control state in the EXISTING process body.
    # These typed fields do not themselves prove execution/enforcement.
    tick = {"type": "integer", "minimum": 0, "maximum": 9223372036854775807}
    defs["profile_stage_history"] = obj(
        {
            "state": {"enum": ["never_entered", "entered", "unverified"]},
            "basis": {
                "enum": [
                    "not_launched",
                    "barrier_held",
                    "supervisor_observation",
                    "working_observation",
                    "unavailable",
                ]
            },
            "observer_source": nullable(ref("source")),
            "observed_monotonic_ns": nullable(tick),
            "control_observed_through_confirmed_exit": {"type": ["boolean", "null"]},
            "entry_permitted": {"type": ["boolean", "null"]},
            "entry_observed": {"type": ["boolean", "null"]},
            "working_observation": nullable(ref("profile_observation_ref")),
            "reasons": reasons,
        }
    )
    defs["profile_stage_history"]["allOf"] = [
        when(
            "state",
            "unverified",
            properties(
                basis={"const": "unavailable"},
                observer_source={"const": None},
                observed_monotonic_ns={"const": None},
                control_observed_through_confirmed_exit={"const": None},
                entry_permitted={"const": None},
                entry_observed={"const": None},
                working_observation={"const": None},
                reasons={"allOf": [reasons, {"not": {"contains": {"const": "none"}}}]},
            ),
        ),
        when(
            "state",
            "never_entered",
            properties(
                basis={
                    "enum": ["not_launched", "barrier_held", "supervisor_observation"]
                },
                entry_permitted={"const": False},
                entry_observed={"const": False},
                working_observation={"const": None},
                reasons={"const": ["none"]},
            ),
        ),
        when(
            "state",
            "entered",
            properties(
                basis={"enum": ["supervisor_observation", "working_observation"]},
                entry_observed={"const": True},
                reasons={"const": ["none"]},
            ),
        ),
        when(
            "basis",
            "not_launched",
            properties(
                state={"const": "never_entered"},
                observer_source={"const": None},
                observed_monotonic_ns={"const": None},
                control_observed_through_confirmed_exit={"const": False},
            ),
        ),
        when(
            "basis",
            "barrier_held",
            properties(
                state={"const": "never_entered"},
                observer_source={"const": None},
                observed_monotonic_ns={"const": None},
                control_observed_through_confirmed_exit={"const": True},
            ),
        ),
        when(
            "basis",
            "supervisor_observation",
            properties(
                observer_source=ref("source"),
                observed_monotonic_ns=tick,
                working_observation={"const": None},
            ),
        ),
        when(
            "basis",
            "working_observation",
            properties(
                state={"const": "entered"},
                working_observation=ref("profile_observation_ref"),
                observer_source={"const": None},
                observed_monotonic_ns={"const": None},
                control_observed_through_confirmed_exit={"const": None},
            ),
        ),
        {
            "if": {
                "properties": {
                    "state": {"const": "never_entered"},
                    "basis": {"const": "supervisor_observation"},
                },
                "required": ["state", "basis"],
            },
            "then": properties(control_observed_through_confirmed_exit={"const": True}),
        },
    ]
    defs["process"]["properties"]["selected_stage_history"] = ref(
        "profile_stage_history"
    )
    defs["process"]["required"].append("selected_stage_history")
    defs["observation"]["properties"]["retained_fit_evidence"] = nullable(
        ref("profile_retained_fit_evidence")
    )
    defs["observation"]["required"].append("retained_fit_evidence")
    for name in ("input_bundle", "failure_index", "result"):
        defs[name]["properties"]["profile_context"] = ref("profile_context")
        defs[name]["required"].append("profile_context")
    defs["input_bundle"]["properties"]["required_slots"]["minItems"] = 0
    defs["input_bundle"]["allOf"] = [
        {
            "if": {
                "properties": {
                    "profile_context": {
                        "properties": {"inventory_state": {"const": "raw_only"}}
                    }
                }
            },
            "then": properties(
                request={"const": None},
                required_slots={"const": []},
                candidate_ids={"const": []},
                candidate_occurrences={"const": []},
                required_comparisons={"const": []},
                required_binding_checks={"const": []},
                raw_request_utf8_hex={"minLength": 2},
            ),
            "else": properties(required_slots={"minItems": 1}),
        }
    ]
    for name in ("failure_index", "result"):
        defs[name]["properties"]["mode_decisions"] = nullable(
            ref("profile_mode_decision_pair")
        )
        defs[name]["required"].append("mode_decisions")
    defs["failure_index"]["properties"]["mode_assessments"] = nullable(
        array(ref("profile_index_assessment"), 0, 32)
    )
    defs["failure_index"]["required"].append("mode_assessments")
    defs["failure_index"]["allOf"] = [
        {
            "if": {
                "properties": {
                    "profile_context": {
                        "properties": {"inventory_state": {"const": "raw_only"}}
                    }
                }
            },
            "then": properties(
                mode_assessments={"const": None},
                mode_decisions={"const": None},
                candidate_ids={"const": []},
                candidate_occurrences={"const": []},
                slots={"const": []},
                comparisons={"const": []},
                binding_checks={"const": []},
                status={"const": "invalid_request"},
            ),
            "else": properties(
                mode_assessments=array(ref("profile_index_assessment"), 0, 32),
                mode_decisions=ref("profile_mode_decision_pair"),
            ),
        }
    ]
    defs["result"]["properties"]["process_ref"] = ref("profile_process_ref")
    defs["result"]["required"].append("process_ref")
    defs["result"]["allOf"] = [
        {
            "if": {
                "properties": {
                    "profile_context": {
                        "properties": {"inventory_state": {"const": "raw_only"}}
                    }
                }
            },
            "then": properties(
                mode_decisions={"const": None},
                assessments={"const": []},
                shared_slots={"const": []},
                status={"const": "invalid_request"},
                selected_id={"const": None},
            ),
            "else": properties(mode_decisions=ref("profile_mode_decision_pair")),
        }
    ]
    # Replace the ambiguous scalar-only rule IN THIS COPY, retaining it in v1.
    schema["x-canonical-parse-predicate"][8] = (
        "PROFILE V2 PROPOSED: predicates.md P01-P20 supersede th"
        "e scalar-only selection rule for this profile. Recomput"
        "e mode facts, Q/R/I/U/D aggregation, mode decisions and"
        " attributed gates. Initial/invalid/raw-only and interru"
        "pted states are not completed no-qualifier cases. Overa"
        "ll precedence never discards established reasons. All o"
        "ther baseline predicates remain unless a named profile "
        "amendment explicitly changes them."
    )
    schema["x-profile-required-predicates"] = (
        "predicates.md P01-P20; JSON Schema acceptance alone is insufficient."
    )
    schema["x-profile-open-decisions"] = [
        "OC-01 raw return outside raw_array envelope",
        ("OC-02 preservation of every established reason within unchanged list bound"),
        ("OC-03 observer authority and invalidation evidence operational proof"),
    ]
    assert schema["x-artifact-routing"] == baseline["x-artifact-routing"]
    assert (
        defs["request"]["properties"]["caps"]
        == baseline["$defs"]["request"]["properties"]["caps"]
    )
    assert defs["raw_array"] == baseline["$defs"]["raw_array"]
    assert defs["exact_array"] == baseline["$defs"]["exact_array"]
    output = HERE / "artifacts"
    output.mkdir(exist_ok=False)
    for name, value in (
        ("record-schemas.profile-proposed.json", schema),
        ("record-schemas.profile-proposed.patch.json", patch_diff(baseline, schema)),
    ):
        with (output / name).open("x") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(
        json.dumps(
            {
                "status": "PROPOSED / NOT APPLIED",
                "schema_id": SCHEMA_ID,
                "policy_id": POLICY,
                "case_id": CASE,
                "routing_unchanged": True,
                "caps_unchanged": True,
                "raw_and_exact_array_envelopes_unchanged": True,
                "complete_export_demonstrated": False,
            }
        )
    )


if __name__ == "__main__":
    main()
