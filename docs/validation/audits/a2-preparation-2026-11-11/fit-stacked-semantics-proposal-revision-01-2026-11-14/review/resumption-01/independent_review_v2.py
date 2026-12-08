"""Independent bounded draft review. No numerical execution or policy adoption.

Read only the allowlisted snapshot; write one exclusive JSON output. The oracle
uses bit masks, independent mode minima, and explicit history permissions rather
than author expected labels. Characterize is only the author's abstract helper.
"""

import argparse
import difflib
import hashlib
import importlib.util
import io
import itertools
import json
import tarfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

import markdown

BASE = "docs/validation/audits/a2-preparation-2026-11-11/"
REV = BASE + "fit-stacked-semantics-proposal-revision-01-2026-11-14/"
OLD = BASE + "fit-stacked-semantics-proposal-2026-11-14/"
REP = BASE + "fit-stacked-representability-2026-11-14/"
PIN = "3bc30f81a1d0e0c9a38c1953886f3ff464f0754af1e4ecc25ac01013b666be44"
NAMES = dict(
    zip(
        "QRIUD",
        (
            "known_qualifying",
            "known_rejected_by_bound",
            "known_ineligible",
            "unknown",
            "known_mode_disagreement",
        ),
        strict=True,
    )
)
MODES = ("eager", "jit")
RANK = ((8, "fit8-f32-GL"), (2, "fit2-f32-GL"), (4, "fit4-f32-GL"))
PAIR = {(a, b): "U" for a, b in itertools.product("QRIU", repeat=2)}
PAIR.update({(a, b): "D" for a, b in itertools.product("QRI", repeat=2)})
PAIR.update({(s, s): s for s in "QRI"})


def descriptor(body):
    return {"bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}


def require(condition, label):
    if not condition:
        raise AssertionError(label)


def unpack(body):
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as archive:
        members = archive.getmembers()
        names = [m.name for m in members if m.isfile()]
        require(len(names) == len(set(names)), "duplicate archive member")
        require(all(m.isfile() or m.isdir() for m in members), "unsafe member kind")
        require(
            all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in names),
            "unsafe member path",
        )
        return {m.name: archive.extractfile(m).read() for m in members if m.isfile()}


class Anchors(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.hrefs.append(dict(attrs).get("href"))


def decision(vector):
    masks = {
        s: sum(1 << i for i, value in enumerate(vector) if value == s) for s in "QRIU"
    }
    if masks["U"]:
        return {"status": "indeterminate", "selected_id": None, "gate": False}
    qualified_ranks = [RANK[i] for i in range(3) if masks["Q"] & (1 << i)]
    if qualified_ranks:
        return {
            "status": "selected",
            "selected_id": min(qualified_ranks)[1],
            "gate": False,
        }
    return {
        "status": "no_supplied_candidate_meets_bound",
        "selected_id": None,
        "gate": (masks["R"] | masks["I"]) == 7,
    }


def oracle(control):
    """Pure bounded logic: no author table, helper, expected labels or fixture IDs."""
    decisions = {mode: decision(control[mode]) for mode in MODES}
    agg = [PAIR[control["eager"][i], control["jit"][i]] for i in range(3)]
    unknown = [
        f"{mode}:{i}" for mode in MODES for i in range(3) if control[mode][i] == "U"
    ]
    gates = [mode for mode in MODES if decisions[mode]["gate"]]
    base_failures = set(control["other_established_base_gate_failures"])
    reasons = set(base_failures)
    for present, reason in (
        (bool(unknown), control["unknown_base_cause"]),
        ("D" in agg, "mode_disagreement"),
        (bool(gates), "gate_contradiction"),
    ):
        if present:
            reasons.add(reason)
    if control["established_working_failure"]:
        reasons.add(control["established_working_failure"])
    history = control["entry_history"]
    if history == "unavailable":
        reasons.add("timing_unavailable")
    forbidden = bool(base_failures or gates or "D" in agg)
    permission_table = {
        ("entered", False): "retain_observed_and_mark_missing_unavailable",
        ("entered", True): "retain_observed_and_mark_missing_unavailable",
        ("unavailable", False): "unknown/timing_unavailable",
        ("unavailable", True): "unknown/timing_unavailable",
        ("never_entered", False): "not_evaluated/not_evaluated",
        ("never_entered", True): "not_applicable/stage_not_used",
    }
    complete = (
        control["working_completion_proved"]
        and history == "entered"
        and not reasons
        and all(d["status"] == "selected" for d in decisions.values())
    )
    selected = decisions["eager"]["selected_id"] if complete else None
    return {
        "aggregate": agg,
        "gate_contradiction_modes": gates,
        "base_unknown_locations": unknown,
        "request_reason_membership": sorted(reasons),
        "derivative_pending_disposition": permission_table[history, forbidden],
        "overall_status": "selected" if complete else "indeterminate",
        "overall_selected_id": selected,
    }


def control(eager, jit, history="never_entered", base_failure=False):
    return {
        "eager": list(eager),
        "jit": list(jit),
        "entry_history": history,
        "other_established_base_gate_failures": ["comparison_failed"]
        if base_failure
        else [],
        "established_working_failure": None,
        "unknown_base_cause": "incomplete_evidence",
        "working_completion_proved": False,
    }


def verify_inputs(args):
    metadata = json.loads(args.input_manifest.read_text())
    body = args.archive.read_bytes()
    require(
        descriptor(body) == {k: metadata["archive"][k] for k in ("bytes", "sha256")},
        "snapshot digest",
    )
    files = unpack(body)
    require(set(files) == set(metadata["files"]), "snapshot inventory")
    for path, expected in metadata["files"].items():
        require(descriptor(files[path]) == expected, "snapshot member " + path)
        if args.live_root:
            require(
                descriptor((args.live_root / path).read_bytes()) == expected,
                "live protected input " + path,
            )
    require(
        descriptor(files[REV + "revision-manifest.json"])["sha256"] == PIN,
        "owner-pinned revision identity",
    )
    manifest_counts = {}
    for prefix, name in (
        (REV, "revision-manifest.json"),
        (OLD, "proposal-manifest.json"),
        (OLD + "review/", "review-manifest.json"),
        (REP, "author-manifest.json"),
    ):
        document = json.loads(files[prefix + name])
        for path, expected in document["files"].items():
            require(
                descriptor(files[prefix + path]) == expected, "manifest member " + path
            )
        manifest_counts[prefix + name] = len(document["files"])
    nested_index = json.loads(files[REP + "archive-manifest.json"])
    nested = unpack(files[REP + nested_index["archive"]])
    require(set(nested) == set(nested_index["members"]), "nested archive inventory")
    for path, expected in nested_index["members"].items():
        require(descriptor(nested[path]) == expected, "nested author member " + path)
    return files, {
        "snapshot_files": len(files),
        "live_files_checked": len(files) if args.live_root else 0,
        "manifest_members": manifest_counts,
        "nested_author_archive_members": len(nested),
    }


def text_and_doc_checks(files):
    old = files[OLD + "README.md"]
    new = files[REV + "README.md"]
    changes = json.loads(files[REV + "revision-changes.json"])["changes"]
    reconstructed = old.decode()
    for c in changes:
        require(reconstructed.count(c["before"]) == 1, "unique journal replacement")
        reconstructed = reconstructed.replace(c["before"], c["after"], 1)
    require(reconstructed.encode() == new, "complete intended-only text journal")
    diff = "".join(
        difflib.unified_diff(
            old.decode().splitlines(True),
            new.decode().splitlines(True),
            fromfile="original/README.md",
            tofile="revision-01/README.md",
        )
    )
    require(diff.encode() == files[REV + "revision.diff"], "raw-source diff equality")
    require(
        files[OLD + "candidate-pair-table.json"]
        == files[REV + "candidate-pair-table.json"],
        "unchanged pair table",
    )
    fragment = "[initial drafting plan](../../../../developer/"
    fragment += "a2-fit-stacked-followup-plan.md)"
    href = "../../../../developer/a2-fit-stacked-followup-plan.md"
    line = old.splitlines(keepends=True)[7]
    parsed = {}
    for label, raw in (("original", old), ("revision", new)):
        parser = Anchors()
        parser.feed(markdown.markdown(raw.decode()))
        parsed[label] = parser.hrefs.count(href) == 1
        require(parsed[label], label + " Markdown link")
    require(
        ("[follow-up plan](" + href + ")").encode() in line and b"***" not in line,
        "original line 8 raw valid Markdown, not redacted display",
    )
    require(fragment.encode() in new, "revised raw link")
    require(
        "docs/developer/a2-fit-stacked-followup-plan.md" in files,
        "link target captured",
    )
    # Verify preserved failures, not merely their existence.
    historical = {}
    for name in ("author-logic", "author-logic-02"):
        prefix = REV + "checks/" + name + "/"
        record = json.loads(files[prefix + "exit.json"])
        historical[name] = record
        start = json.loads(files[prefix + "start.json"])
        for path, pin in start["input_hashes"].items():
            require(
                descriptor(files[prefix + "before/" + path])["sha256"] == pin,
                "historical execution source pin",
            )
    return {
        "journal_replacements": len(changes),
        "journal_categories": dict(Counter(c["finding"] for c in changes)),
        "diff_matches_raw_sources": True,
        "pair_table_byte_identical": True,
        "doc01": {
            "classification": "historical reviewer false positive, not raw-file defect",
            "original_readme": descriptor(old),
            "original_line_8": descriptor(line),
            "original_line_8_contains_complete_markdown_link": True,
            "literal_redaction_asterisks_on_original_line_8": False,
            "parser": "Python-Markdown",
            "parsed_href": href,
            "parsed_anchor_present": parsed,
            "target_in_snapshot": True,
            "historical_review_left_unchanged": True,
        },
        "preserved_author_exits": historical,
    }


def logical_checks(files, author):
    declared = json.loads(files[REV + "combined-cases.json"])
    controls = declared["cases"]
    require(len(controls) == len({c["id"] for c in controls}), "unique control IDs")
    pair_rows = json.loads(files[REV + "candidate-pair-table.json"])["rows"]
    actual_pairs = {(r["eager"], r["jit"]): r for r in pair_rows}
    require(len(actual_pairs) == len(pair_rows) == len(PAIR), "pair coverage")
    for (a, b), result in PAIR.items():
        row = actual_pairs[NAMES[a], NAMES[b]]
        require(row["aggregate_status"] == NAMES[result], "pair status")
        require(
            row["aggregate_qualifies"]
            is {"Q": True, "R": False, "I": False, "U": None, "D": None}[result],
            "pair qualification type/value",
        )
    outputs = {}
    for c in controls:
        expected = dict(c["expected"])
        expected["request_reason_membership"] = sorted(
            expected["request_reason_membership"]
        )
        independent = oracle(c)
        require(independent == expected, "independent control " + c["id"])
        require(author.characterize(c) == independent, "author control " + c["id"])
        outputs[c["id"]] = {
            "bounded_result": independent,
            "mode_decisions": {m: decision(c[m]) for m in MODES},
        }
    variants = (
        "unknown_masks_prohibition",
        "first_outcome_reason_only",
        "unknown_means_noqualifier",
        "entered_history_erased",
        "unknown_history_means_nonentry",
    )
    mutants = {
        variant: [
            c["id"] for c in controls if author.characterize(c, variant) != oracle(c)
        ]
        for variant in variants
    }
    require(
        all(mutants.values()), "all five mutations rejected without expected labels"
    )
    counts = Counter()
    vectors = tuple(itertools.product("QRIU", repeat=3))
    for eager, jit in itertools.product(vectors, repeat=2):
        canonical = oracle(control(eager, jit))
        counts["logical_vector_pairs"] += 1
        if "D" in canonical["aggregate"] and canonical["base_unknown_locations"]:
            counts["D_and_U"] += 1
        if canonical["gate_contradiction_modes"] and (
            "D" in canonical["aggregate"] or canonical["base_unknown_locations"]
        ):
            counts["gate_under_D_or_U"] += 1
        for history, failure in itertools.product(
            ("never_entered", "entered", "unavailable"), (False, True)
        ):
            c = control(eager, jit, history, failure)
            independently = oracle(c)
            require(
                author.characterize(c) == independently,
                "exhaustive author/oracle disagreement",
            )
            swapped = dict(c, eager=list(jit), jit=list(eager))
            require(
                oracle(swapped)["aggregate"] == independently["aggregate"],
                "mode-swap aggregate symmetry",
            )
            require(
                oracle(swapped)["request_reason_membership"]
                == independently["request_reason_membership"],
                "mode-swap reasons",
            )
            counts["history_and_base_failure_comparisons"] += 1
        late = control(eager, jit, "entered")
        late["established_working_failure"] = "comparison_failed"
        require(author.characterize(late) == oracle(late), "late failure retention")
        counts["entered_working_failure_comparisons"] += 1
    preserved = json.loads(
        files[REV + "checks/author-logic-02/logical-check-result.json"]
    )
    require(preserved["declared_controls_checked"] == len(controls), "control count")
    require(
        preserved["logical_enumeration"]["logical_vector_pairs"]
        == counts["logical_vector_pairs"],
        "enumeration count",
    )
    require(
        sorted(preserved["logical_enumeration"].values())
        == sorted(
            [
                counts["logical_vector_pairs"],
                counts["D_and_U"],
                counts["gate_under_D_or_U"],
            ]
        ),
        "enumeration subcounts",
    )
    require(
        preserved["deliberately_wrong_semantic_variants_rejected_by_controls"]
        == mutants,
        "mutant kill lists independently reproduced",
    )
    return {
        "pair_rows": len(pair_rows),
        "declared_controls": len(controls),
        "declared_results": outputs,
        "counts": dict(counts),
        "mutants_killed": len(mutants),
        "mutant_controls": mutants,
    }


def boundary_controls(files):
    """Review logical/prose consistency, not a record or lifecycle validator."""
    results = {}
    # Different winners cannot hide behind an identical known status vector.
    for e, j in itertools.product(itertools.product("QRI", repeat=3), repeat=2):
        de, dj = decision(e), decision(j)
        if de["selected_id"] and dj["selected_id"] and de != dj:
            require("D" in oracle(control(e, j))["aggregate"], "different winners D")
    results["different_winners_entail_D"] = True
    for v in ("UQR", "QUR"):
        require(decision(v)["status"] == "indeterminate", "both rank unknown blocks")
        require(not decision(v)["gate"], "unknown is not noqualifier")
    results["unknown_above_or_below_qualifier_blocks_exhaustive_selection"] = True
    c = control("RQR", "RQQ")
    require(
        decision(c["eager"])["selected_id"] == decision(c["jit"])["selected_id"],
        "same winner witness",
    )
    require(
        oracle(c)["derivative_pending_disposition"] == "not_applicable/stage_not_used",
        "nonwinner D blocks",
    )
    results["same_winner_nonwinner_stop_is_policy_not_uncertainty"] = True
    c = control("RQR", "RQR", "entered")
    before = {m: decision(c[m]) for m in MODES}
    c["established_working_failure"] = "comparison_failed"
    require(oracle(c)["aggregate"] == list("RQR"), "late fail preserves base")
    require(before == {m: decision(c[m]) for m in MODES}, "late fail preserves minima")
    c["established_working_failure"] = "incomplete_evidence"
    require(
        oracle(c)["derivative_pending_disposition"]
        == "retain_observed_and_mark_missing_unavailable",
        "late missing preserved",
    )
    results["late_failure_and_missing_evidence_preserve_base_and_history"] = True
    c["established_working_failure"] = None
    c["working_completion_proved"] = True
    require(oracle(c)["overall_status"] == "selected", "noncircular completion")
    c["eager"][0] = "U"
    require(oracle(c)["overall_status"] == "indeterminate", "base invalidation")
    results["selection_requires_completion_and_still_valid_base"] = True
    # Normative preservation checks distinguish proposal scope from implementation.
    text = files[REV + "README.md"].decode()
    schema = json.loads(files[BASE + "record-schemas.json"])
    require(
        "known_mode_disagreement" not in json.dumps(schema), "D not silently adopted"
    )
    for start, end in (("## 2.", "## 3."), ("## 3.", "## 4."), ("## 7.", "## 8.")):
        old = files[OLD + "README.md"].decode().split(start, 1)[1].split(end, 1)[0]
        new = text.split(start, 1)[1].split(end, 1)[0]
        require(old == new, "unchanged authority/base/alternatives section")
    predicates = {
        "global_invalidity_no_fabricated_states": (
            "must not generate artificial completed Q/R/I states"
        ),
        "missing_provenance_over_incompatibility": (
            "still gives U even if locally visible fields "
            "also establish incompatibility"
        ),
        "ineligible_reasons_can_differ": (
            "I/I remains I even if its two ineligibility reasons differ"
        ),
        "entered_violation_not_erased": "preserve that lifecycle violation",
        "known_D_not_missing": (
            "Null here means **no agreed mode-independent Boolean**, "
            "not missing evidence"
        ),
        "reason_order_retained": (
            "causal unavailable reason first as required by the frozen rule"
        ),
        "new_conservative_policy_disclosed": (
            "proposed conservative workflow policy and representational change"
        ),
        "tau1_new_mapping_disclosed": "explicit proposed change/clarification",
    }
    flat = " ".join(text.split())
    for name, phrase in predicates.items():
        require(phrase in flat, "prose boundary " + name)
    results["unchanged_authority_base_and_alternatives_sections"] = True
    return {
        "independent_logical_boundary_controls": results,
        "prose_boundary_checks_not_implementation_tests": predicates,
        "frozen_schema_has_no_new_D_enum": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--author-helper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--live-root", type=Path)
    args = parser.parse_args()
    files, integrity = verify_inputs(args)
    require(
        args.author_helper.read_bytes() == files[REV + "check_revision.py"],
        "imported author helper identity",
    )
    spec = importlib.util.spec_from_file_location("frozen_author", args.author_helper)
    author = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(author)
    report = {
        "status": "PASS_SCOPED_DRAFT_LOGIC_AND_INTEGRITY_NOT_ADOPTED",
        "reviewed_revision_manifest_sha256": PIN,
        "integrity": integrity,
        "text_and_doc": text_and_doc_checks(files),
        "logic": logical_checks(files, author),
        "boundaries": boundary_controls(files),
        "limitations": [
            "Static abstract combinations, not numerical producer reachability.",
            "Reason membership/attribution only; no complete reason-order "
            "implementation.",
            "Entry history is stipulated, not observed lifecycle evidence.",
            "Global invalidity, provenance priority and existing authority "
            "checked in prose.",
            "No worker/JAX/fitter/AD, resource ledger, full export, "
            "adoption or project closure.",
        ],
    }
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "integrity": integrity,
                "counts": report["logic"]["counts"],
                "controls": report["logic"]["declared_controls"],
                "mutants_killed": report["logic"]["mutants_killed"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
