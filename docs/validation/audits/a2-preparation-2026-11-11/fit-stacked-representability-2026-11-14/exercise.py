"""Preserve the bounded projection pair and explicit stop outcome."""

import copy
import json
from pathlib import Path

from builder import build_pair, canonical, descriptor, sha
from reader import check_agreeing_assessment, recover

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "outputs"


def save(name, content):
    with (OUTPUT / name).open("xb") as stream:
        stream.write(canonical(content))


def main():
    OUTPUT.mkdir(exist_ok=False)
    schema = json.loads((HERE / "inputs/record-schemas.json").read_text())
    pair = build_pair(HERE / "inputs")
    readings = []
    for witness in pair:
        for path, body in witness["artifacts"].items():
            assert sha(body) == witness["artifact_sha256"][path]
        readings.append(recover(witness["artifacts"], schema))
        save(witness["variant"] + ".json", witness)
    assert readings[0]["qualifications"] != readings[1]["qualifications"]
    assert readings[0]["winners"] == readings[1]["winners"]
    artifacts = pair[0]["artifacts"]
    request = artifacts["records/request.json"]
    assessments = []
    for i, spec in enumerate(request["candidates"]):
        qualifies = readings[0]["qualifications"]["eager"][i]
        assessment = {
            "candidate_id": spec["stable_id"],
            "candidate_index": i,
            "qualifies": qualifies,
            "status": "known_qualifying" if qualifies else "known_rejected_by_bound",
            "reasons": ["none"],
            "slots": [
                artifacts[f"arrays/{mode}-{i}-exact-B.json"]
                for mode in ("eager", "jit")
            ],
        }
        check_agreeing_assessment(assessment, readings[0])
        assessments.append(assessment)
    result_probe = {
        "record_type": "result",
        "case_id": request["case_id"],
        "request_id": request["request_id"],
        "input_bundle_sha256": sha(artifacts["input-bundle.json"]),
        "packet_manifest_sha256": request["packet_manifest_sha256"],
        "status": "indeterminate",
        "selected_id": None,
        "reasons": ["not_evaluated"],
        "assessments": assessments,
        "shared_slots": [],
        "primitive_count": 0,
        "max_normalized_bits": 0,
        "evidence_bytes": 0,
        "arithmetic_verified": False,
        "total_numerical_certified": False,
        "a2_acceptance_passed": False,
        "implementation_authorized": False,
    }
    # This is a root/schema/route probe, NOT a complete request result. Counters
    # are unmeasured structural placeholders, not observed zeros. Only unanimous
    # qualification fields are interpreted; no mixed-mode aggregation is chosen.
    probe = {
        "label": (
            "STATIC RESULT-SHAPE/AGREEING-ASSESSMENT CONTROL ONLY; "
            "NOT A COMPLETE EXPORT; COUNTERS UNMEASURED"
        ),
        "artifacts": {"result.json": result_probe},
        "artifact_sha256": {"result.json": sha(result_probe)},
    }
    save("agreeing-result-shape-probe.json", probe)
    bad = copy.deepcopy(probe)
    bad["artifacts"]["result.json"]["assessments"][2]["qualifies"] = True
    bad["artifact_sha256"]["result.json"] = sha(bad["artifacts"]["result.json"])
    save("inconsistent-result-shape-control.json", bad)
    try:
        check_agreeing_assessment(
            bad["artifacts"]["result.json"]["assessments"][2], readings[0]
        )
    except ValueError as error:
        control = {
            "rejected": True,
            "message": str(error),
            "enclosing_digest_matches": sha(bad["artifacts"]["result.json"])
            == bad["artifact_sha256"]["result.json"],
        }
    else:
        raise AssertionError("inconsistent control survived")
    assert control["message"] == "declared qualification contradicts exact evidence"
    # Independent exact-math control with all affected descriptor/binding hashes
    # and the outer inventory re-signed. Keep the final B row unchanged.
    bad_math = copy.deepcopy(pair[1])
    sid = "jit-2-exact-B"
    slot = bad_math["artifacts"][f"arrays/{sid}.json"]
    slot["exact_array"]["values"][3] = {"num": "1", "den": "1"}
    binding = bad_math["artifacts"]["records/binding-jit-2-exact.json"]
    old = slot["producer_binding_sha256"]
    for returned in binding["returned"]:
        if returned["slot_id"] == sid:
            returned["descriptor"] = descriptor(slot["exact_array"])
    for body in bad_math["artifacts"].values():
        if body.get("producer_binding_sha256") == old:
            body["producer_binding_sha256"] = sha(binding)
    bad_math["artifact_sha256"] = {
        path: sha(body) for path, body in bad_math["artifacts"].items()
    }
    save("resigned-intermediate-bound-control.json", bad_math)
    try:
        recover(bad_math["artifacts"], schema)
    except ValueError as error:
        math_control = {"rejected": True, "message": str(error)}
    else:
        raise AssertionError("false exact bound survived")
    assert math_control["message"] == "exact arithmetic mismatch: jit-2-exact-B"
    report = {
        "label": "AUTHOR STATIC SELF-CHECK; INDEPENDENT REVIEW PENDING",
        "decoded": readings,
        "inconsistent_flag_control": control,
        "resigned_intermediate_bound_control": math_control,
        "outcome": "STOP: normative occurrence-level aggregation unresolved",
        "base_projection_information_preserved": True,
        "complete_export_roundtrip_demonstrated": False,
        "schema_impossibility_proved": False,
        "aggregate_rule_adopted": False,
        "worker_fitter_jax_ad_executed": False,
        "resource_ledger_executed": False,
        "production_fit_arrays_filled": False,
        "note": (
            "No discordant result.json constructed. The agreeing result is a "
            "structural/negative-control probe only; not a complete A2 request export."
        ),
    }
    save("author-result.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
