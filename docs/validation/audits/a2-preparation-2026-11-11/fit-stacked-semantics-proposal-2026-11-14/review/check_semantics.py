"""Independent finite status-table review; no selector/exporter implementation."""

import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROPOSAL = HERE.parent
PACKET = PROPOSAL.parent
REPO = PROPOSAL.parents[4]
PIN = "b3924455b32ba7e31d9d79c3ee0ae494ee8caf2914d224a808c39f687fc754e3"
NAMES = {
    "Q": "known_qualifying",
    "R": "known_rejected_by_bound",
    "I": "known_ineligible",
    "U": "unknown",
    "D": "known_mode_disagreement",
}
VALUES = {"Q": True, "R": False, "I": False, "U": None, "D": None}
POLES = (8, 2, 4)
IDS = ("fit8-f32-GL", "fit2-f32-GL", "fit4-f32-GL")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(eager, jit):
    if "U" in (eager, jit):
        return "U"
    return eager if eager == jit else "D"


def decision(vector):
    if "U" in vector:
        return {"status": "indeterminate", "selected_id": None}
    qualified = [
        (p, name)
        for state, p, name in zip(vector, POLES, IDS, strict=True)
        if state == "Q"
    ]
    return {
        "status": "selected" if qualified else "no_supplied_candidate_meets_bound",
        "selected_id": min(qualified)[1] if qualified else None,
    }


def characterize(eager, jit):
    agg = [aggregate(e, j) for e, j in zip(eager, jit, strict=True)]
    modes = {"eager": decision(eager), "jit": decision(jit)}
    noqual = [
        mode
        for mode, dec in modes.items()
        if dec["status"] == "no_supplied_candidate_meets_bound"
    ]
    return {
        "eager": eager,
        "jit": jit,
        "aggregates": agg,
        "mode_decisions": modes,
        "known_disagreement": "D" in agg,
        "unknown_base_information": "U" in agg,
        "known_tau1_noqualifier_modes": noqual,
    }


def main():
    manifest_path = PROPOSAL / "proposal-manifest.json"
    assert digest(manifest_path) == PIN
    manifest = json.loads(manifest_path.read_text())
    for name, desc in manifest["files"].items():
        data = (PROPOSAL / name).read_bytes()
        assert len(data) == desc["bytes"]
        assert hashlib.sha256(data).hexdigest() == desc["sha256"]
    observed_paths = {
        str(p.relative_to(PROPOSAL))
        for p in PROPOSAL.rglob("*")
        if p.is_file() and not p.is_relative_to(HERE) and p != manifest_path
    }
    assert observed_paths == set(manifest["files"])
    pins = json.loads((PROPOSAL / "proposal-inputs.json").read_text())
    for name, sha in pins["source_pins"].items():
        assert digest(REPO / name) == sha, name
    author = PACKET / "fit-stacked-representability-2026-11-14"
    for name, desc in pins["author_files_protected"].items():
        data = (author / name).read_bytes()
        assert len(data) == desc["bytes"]
        assert hashlib.sha256(data).hexdigest() == desc["sha256"]

    rows = json.loads((PROPOSAL / "candidate-pair-table.json").read_text())["rows"]
    lookup = {(row["eager"], row["jit"]): row for row in rows}
    assert len(rows) == len(lookup) == 16
    for e, j in itertools.product("QRIU", repeat=2):
        actual = lookup[NAMES[e], NAMES[j]]
        expected = aggregate(e, j)
        assert actual["aggregate_status"] == NAMES[expected]
        assert actual["aggregate_qualifies"] is VALUES[expected]
        assert actual["known_pair_disagreement"] is (expected == "D")
        assert actual["has_unknown_base_mode"] is (expected == "U")
        assert expected == aggregate(j, e)

    vectors = list(itertools.product("QRIU", repeat=3))
    counts = Counter()
    for e, j in itertools.product(vectors, repeat=2):
        row = characterize(e, j)
        counts["logical_vector_pairs"] += 1
        d, u = row["known_disagreement"], row["unknown_base_information"]
        if d and u:
            counts["mixed_D_and_U"] += 1
        if row["known_tau1_noqualifier_modes"] and d:
            counts["known_tau1_gate_failure_with_D"] += 1
        if row["known_tau1_noqualifier_modes"] and u:
            counts["known_tau1_gate_failure_with_U"] += 1
        if not u:
            a, b = (row["mode_decisions"][mode] for mode in ("eager", "jit"))
            if a["selected_id"] != b["selected_id"]:
                assert d, "different known decisions without a classification change"
                counts["known_different_mode_decisions"] += 1
            if not d:
                assert a == b
                counts["fully_known_agreeing_vectors"] += 1
    assert counts["logical_vector_pairs"] == 4096
    examples = {
        "preserved_agreeing": characterize(tuple("RQR"), tuple("RQR")),
        "preserved_nonwinner_disagreement": characterize(tuple("RQR"), tuple("RQQ")),
        "mixed_disagreement_and_unknown": characterize(tuple("RQU"), tuple("QQR")),
        "one_mode_noqualifier_other_selected": characterize(tuple("RRR"), tuple("RQR")),
        "one_mode_noqualifier_other_unknown": characterize(tuple("RRR"), tuple("URR")),
        "both_modes_noqualifier": characterize(tuple("RRR"), tuple("RRR")),
        "different_ineligible_vs_rejected": characterize(tuple("RQR"), tuple("IQR")),
        "qualifier_with_higher_rank_unknown": characterize(tuple("UQR"), tuple("RQR")),
    }
    # The two bullets about never-entered stages have overlapping guards in this
    # example. This check reports the overlap; it does not choose a policy.
    mixed = examples["mixed_disagreement_and_unknown"]
    assert mixed["known_disagreement"] and mixed["unknown_base_information"]
    for name in (
        "one_mode_noqualifier_other_selected",
        "one_mode_noqualifier_other_unknown",
    ):
        assert examples[name]["known_tau1_noqualifier_modes"] == ["eager"]
    report = {
        "scope": "Logical combinations only; no fitter attainability claim",
        "proposal_manifest_sha256": PIN,
        "proposal_members_verified": len(manifest["files"]),
        "source_pins_verified": len(pins["source_pins"]),
        "author_files_verified": len(pins["author_files_protected"]),
        "pair_rows_verified": len(rows),
        "counts": dict(counts),
        "examples": examples,
        "policy_adopted": False,
        "contract_modified": False,
        "review_questions": [
            "Resolve descendant-slot dispositions when known D and separate U coexist.",
            "Accumulate per-mode tau=1 gate contradictions under D/U precedence.",
        ],
    }
    with (HERE / "logical-review-results.json").open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    for name, desc in manifest["files"].items():
        assert digest(PROPOSAL / name) == desc["sha256"]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
