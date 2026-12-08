"Write proposed protocol/inventory/clause overlays, never frozen inputs."

import copy
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKET = HERE.parent
REPO = HERE.parents[4]
CASE = "FIT-stacked-tau1-f32-GL"
POLICY = "a2-fit-stacked-mixed-mode-v2-proposed"
REGISTRY = "a2-glrl-exact-reference-v2-profile-registry-proposed"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def save(name, value):
    with (HERE / "artifacts" / name).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def main():
    protocol = json.loads((PACKET / "protocol.json").read_text())
    fixtures = json.loads((PACKET / "fixtures.json").read_text())
    index, case = next(
        (i, c) for i, c in enumerate(fixtures["cases"]) if c["case_id"] == CASE
    )
    schema_path = HERE / "artifacts/record-schemas.profile-proposed.json"
    schema = json.loads(schema_path.read_text())
    assert len(POLICY) <= 64 and len(REGISTRY) <= 64
    registration = {
        "case_id": CASE,
        "policy_id": POLICY,
        "status": "PROPOSED / NOT APPLIED",
        "schema_id": schema["$id"],
        "schema_path": "record-schemas.profile-proposed.json",
        "schema_sha256": digest(schema_path),
        "predicates_path": "../predicates.md",
        "predicates_sha256": digest(HERE / "predicates.md"),
        "scope": (
            "Trusted target-profile dispatch only; no v1 fallback fo"
            "r this case after separately approved application"
        ),
        "required_modes": ["eager", "jit"],
        "reason_extension": "mode_disagreement",
        "mode_statuses": [
            "known_qualifying",
            "known_rejected_by_bound",
            "known_ineligible",
            "unknown",
        ],
        "aggregate_extension": "known_mode_disagreement",
        "aggregate_rule": (
            "U if either mode U; same known classification if equal;"
            " otherwise D; preserve mode facts"
        ),
        "known_mode_disagreement": {
            "overall_status": "indeterminate",
            "selected_id": None,
            "enter_selected_stage": False,
        },
        "tau1_gate": (
            "Every exhaustively known no-qualifier mode retains its "
            "decision and attributed gate_contradiction under D/U ou"
            "tcome precedence; U is not no qualifier"
        ),
        "stage_applicability": (
            "Entered/unverified history is not unused. Proven never-"
            "entered descendants plus an established semantic base p"
            "rohibition are stage_not_used even with separate base U"
            "; unfinished base stays unknown"
        ),
        "initial_state": (
            "Typed summaries U/null/not_evaluated, mode decisions in"
            "determinate; raw-only invalid-canonical summaries null,"
            " no fake empty-list no-qualifier result"
        ),
        "reason_order": (
            "Existing enum order, actually causal unavailable reason"
            "s first; mode_disagreement appended; none exclusive; no"
            " truncation"
        ),
        "application_blockers": ["OC-01", "OC-02", "OC-03"],
        "complete_export_demonstrated": False,
        "resource_sufficiency_claimed": False,
    }
    patch = [
        {"op": "test", "path": "/protocol_id", "value": protocol["protocol_id"]},
        {"op": "test", "path": "/caps", "value": protocol["caps"]},
        {"op": "replace", "path": "/protocol_id", "value": REGISTRY},
        {
            "op": "replace",
            "path": "/status",
            "value": "PROPOSED / NOT APPLIED: parallel profile registry",
        },
        {
            "op": "add",
            "path": "/baseline_protocol",
            "value": {
                "protocol_id": protocol["protocol_id"],
                "sha256": digest(PACKET / "protocol.json"),
                "packet_manifest_sha256": digest(PACKET / "packet-manifest.json"),
            },
        },
        {
            "op": "add",
            "path": "/default_profile_authority",
            "value": (
                "Unregistered cases use the immutable baseline v1 policy"
                "/schema, not the registry ID as their producer policy"
            ),
        },
        {"op": "add", "path": "/profile_contracts", "value": {CASE: registration}},
    ]
    proposed = copy.deepcopy(protocol)
    for operation in patch:
        key = operation["path"][1:]
        if operation["op"] == "test":
            assert proposed[key] == operation["value"]
        else:
            proposed[key] = copy.deepcopy(operation["value"])
    assert proposed["caps"] == protocol["caps"]
    save("protocol.registry-proposed.patch.json", patch)
    save("protocol.registry-proposed.json", proposed)
    wanted = set(
        fixtures["real_worker_inventory"]["per_base_candidate_exact_slots"]
    ) | {"input", "alpha", "dt", "rhos", "coefficients"}
    context = {
        "contract_id": POLICY,
        "case_id": CASE,
        "inventory_state": "typed_occurrences",
        "raw_only_reasons": ["none"],
        "occurrences": [],
    }
    for i, candidate_id in enumerate(case["request"]["candidate_refs"]):
        candidate = fixtures["candidates"][candidate_id]
        assert candidate["rhos_ref"] is None and candidate["coefficients_ref"] is None
        modes = []
        for mode in ("eager", "jit"):
            slots = [
                s
                for s in case["required_evidence_slots"]
                if s["candidate_index"] == i
                and s["mode"] == mode
                and s["branch"] == "base"
                and s["quantity"] in wanted
            ]
            assert {s["quantity"] for s in slots} == wanted
            assert len(slots) == len(wanted)
            modes.append(
                {
                    "mode": mode,
                    "base_observation_id": f"{mode}-{i}-base",
                    "base_evidence_slot_ids": [s["slot_id"] for s in slots],
                }
            )
        context["occurrences"].append(
            {"candidate_index": i, "candidate_id": candidate_id, "modes": modes}
        )
    save(
        "fixtures.profile-overlay.json",
        {
            "status": (
                "PROPOSED / NOT APPLIED; DECLARED INVENTORY ONLY, NOT A RUN RECORD"
            ),
            "baseline_fixtures_sha256": digest(PACKET / "fixtures.json"),
            "baseline_case_pointer": f"/cases/{index}",
            "baseline_case_canonical_sha256": hashlib.sha256(
                canonical(case)
            ).hexdigest(),
            "case_id": CASE,
            "profile_context_fragment": context,
            "unchanged_inventories": {
                name: {
                    "count": len(case[name]),
                    "canonical_sha256": hashlib.sha256(
                        canonical(case[name])
                    ).hexdigest(),
                }
                for name in (
                    "required_evidence_slots",
                    "required_working_comparisons",
                    "required_fit_identity_checks",
                    "required_full_observations",
                )
            },
            "proposed_expectation_addendum": {
                "qualifier_gate": (
                    "unchanged tau=1 positive gate independently in both mod"
                    "es; actual winner unobserved"
                ),
                "overall_noqualifier": (
                    "indeterminate/gate_contradiction with each known mathem"
                    "atical mode decision retained"
                ),
                "mixed_mode": (
                    "indeterminate/mode_disagreement; no selected-stage entr"
                    "y; retain unrelated unknowns and all established per-mo"
                    "de gate failures"
                ),
                "late_failures": (
                    "preserve established base facts and actual entered-stage evidence"
                ),
                "future_fit_arrays_populated": False,
            },
            "new_control_status": (
                "Separate schema fragments and future acceptance cases; "
                "no historical fixture rewritten or treated as a v2 comp"
                "lete export"
            ),
        },
    )
    clauses = [
        (
            "docs/developer/a2-compression-budget-protocol.md",
            "Sections 5–8 and 9",
            (
                "For the registered FIT-stacked-tau1-f32-GL profile unde"
                "r the new profile policy only, predicates P01–P20 in th"
                "e versioned amendment supplement this protocol. P02 gov"
                "erns canonical/raw-only capture ownership; P03–P07 defi"
                "ne explicit per-mode base assessments, aggregate D and "
                "per-mode decisions; P08–P12 govern reasons, request pre"
                "cedence and stage applicability; P06 adds the bounded r"
                "etained-fit carrier; P13–P16 close the new record links"
                " and unchanged routes. The exact finite mathematics, ca"
                "ndidate ranking, precision/comparison/FD criteria and a"
                "ll resource limits remain unchanged. The amendment is P"
                "ROPOSED / NOT APPLIED, has explicit compatibility holds"
                ", and does not authorize execution or a complete-export"
                " claim."
            ),
        ),
        (
            (
                "docs/validation/audits/a2-preparation-2026-11-11/schema"
                "-control-contract.md"
            ),
            ("Expansion/ownership; dispositions; bindings; phase records; routing"),
            (
                "For this registered profile only, the exact proposed sc"
                "hema definitions and predicates P01–P20 extend the inpu"
                "t bundle, assessments, observations, process, failure i"
                "ndex and result. Raw-only invalid-canonical capture mus"
                "t not manufacture valid IDs or empty-list selection. Th"
                "e retained-fit carrier is an observation subobject, nev"
                "er a payload in an inapplicable slot. Returned descript"
                "ors may bind that same-mode carrier only under P06. Sou"
                "rce-bound stage-history observations are not inferred f"
                "rom missing arrays; terminal result process linkage fol"
                "lows P11–P14. Every new nested field/copy remains charg"
                "ed under unchanged limits; routes and immutable publica"
                "tion remain unchanged. Historical v1 witnesses are not "
                "migrated by this addendum."
            ),
        ),
        (
            ("docs/validation/audits/a2-preparation-2026-11-11/packet-notes.md"),
            "Expansion, expected roles, evidence bindings and resources",
            (
                "For the new profile authority only, apply fixtures.prof"
                "ile-overlay.json as metadata over the unchanged named c"
                "ase. The supplied candidate order, inputs, actual-fit c"
                "all specs, comparison/fit-check identities and all nume"
                "ric slots remain unchanged. Required summary mode order"
                " and deterministic base-observation IDs are declared be"
                "fore work. Preserve per-mode known gate failures indepe"
                "ndently of D/U disposition precedence. Follow P12 for n"
                "ever-entered, entered and unavailable stage history. A "
                "versioned manifest must bind the baseline packet and pr"
                "ofile overlay/schema/predicates; do not rewrite old man"
                "ifests or fill future arrays. No field bound or syntax "
                "check proves complete export or resource sufficiency."
            ),
        ),
    ]
    changes = []
    for path, location, paragraph in clauses:
        file = REPO / path
        addition = (
            "\n\n## Proposed profile amendment — NOT APPLIED\n\n" + paragraph + "\n"
        )
        source = file.read_text()
        entry = {
            "repo_path": path,
            "baseline_sha256": digest(file),
            "affected_clauses": location,
            "operation": "append_to_versioned_copy_only",
            "exact_append_text": addition,
        }
        changes.append(entry)
        diff = "".join(
            difflib.unified_diff(
                source.splitlines(keepends=True),
                (source + addition).splitlines(keepends=True),
                fromfile="baseline/" + path,
                tofile="proposed-copy/" + path,
            )
        )
        with (HERE / "artifacts" / (file.name + ".proposed.patch")).open("x") as stream:
            stream.write(diff)
    save(
        "clause-changes.proposed.json",
        {
            "status": "PROPOSED / NOT APPLIED",
            "changes": changes,
            "machine_protocol": "protocol.registry-proposed.patch.json",
            "schema_and_canonical_predicates": (
                "record-schemas.profile-proposed.patch.json plus predicates.md P01-P20"
            ),
            "fixture_and_expectation_metadata": "fixtures.profile-overlay.json",
            "schema_control_fixtures": (
                "Keep original schema-control-fixtures.json immutable. A"
                "dd new fragment checks now and later separately authori"
                "zed complete-export cases; no original witness is relab"
                "eled compatible with v2."
            ),
            "manifest_migration": (
                "Create a new profile amendment manifest after review/ap"
                "plication approval, binding baseline packet SHA, schema"
                ", registry, overlay, predicates, clause copies and acce"
                "ptance records. Do not rewrite or self-hash the old man"
                "ifest."
            ),
        },
    )
    print(
        json.dumps(
            {
                "status": "PROPOSED / NOT APPLIED",
                "case_pointer": f"/cases/{index}",
                "mode_base_slot_counts": [
                    len(m["base_evidence_slot_ids"])
                    for c in context["occurrences"]
                    for m in c["modes"]
                ],
                "future_fit_arrays_still_null": True,
                "complete_export_demonstrated": False,
            }
        )
    )


if __name__ == "__main__":
    main()
