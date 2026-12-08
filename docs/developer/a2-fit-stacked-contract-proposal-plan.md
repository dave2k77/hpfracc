# FIT-stacked contract/schema proposal: approved direction

Status: **owner approved the policy direction and preparation of a bounded
contract/schema change proposal on 2026-11-14**. Applying changes, demonstrating
a complete export and starting resource accounting remain separate gates.

## Decision and immutable references

The approved direction is the reviewed semantics revision 01 for
`FIT-stacked-tau1-f32-GL`: explicit per-mode assessments/decisions, a distinct
known-disagreement aggregate, conservative stopping on known mode disagreement
including nonwinners, the profile-specific tau=1 gate-failure mapping, and the
reviewed SEM-01/SEM-02 stage/reason rules. It does not change exact qualification,
ranking, scientific tolerances or derivative obligations.

The decision is prospective. Do not edit old DRAFT / NOT ADOPTED or
owner-decision-pending fields in preserved evidence: they describe their original
checkpoints. The intended policy direction is now approved for the following
proposal, but no frozen normative packet or operational contract has been amended.

Baseline HEAD: `b87436769998a2f54fa350ac743a4b30d4b3d7f3`, branch
`fix/phase-a-gpu-hardening`. Preserve unrelated changes.

Paths in the table are relative to
`docs/validation/audits/a2-preparation-2026-11-11/`.

| Input | SHA-256 |
| --- | --- |
| `fit-stacked-semantics-proposal-revision-01-2026-11-14/revision-manifest.json` | `3bc30f81a1d0e0c9a38c1953886f3ff464f0754af1e4ecc25ac01013b666be44` |
| `fit-stacked-semantics-proposal-revision-01-2026-11-14/review/review-manifest.json` | `3d99a94f3f21622aaad39da65820c87c400ab672ff1eef4c984336f1b51ab9ab` |
| `protocol.json` | `4622bd8740f592656a0cdba9ede5d8a6d44476413ae47a4fa576ab4c62b1ac9c` |
| `record-schemas.json` | `352939c1ff381276a22173f39d8ab02b370be4456740df96fa90c467dca4c706` |
| `schema-control-contract.md` | `516d46e749ff1a8fe37fb171f50e0eebe9b14c93cbba185f879e1f5e5e5278a1` |

Read the [reviewed revision](../validation/audits/a2-preparation-2026-11-11/fit-stacked-semantics-proposal-revision-01-2026-11-14/README.md),
particularly section 6, and its
[independent review](../validation/audits/a2-preparation-2026-11-11/fit-stacked-semantics-proposal-revision-01-2026-11-14/review/RESUMPTION-REPORT.md).
Recheck these manifests and their declared inputs before drafting.

## Authorized deliverable

Prepare a separate **PROPOSED / NOT APPLIED** package at
`docs/validation/audits/a2-preparation-2026-11-11/fit-stacked-contract-proposal-2026-11-14/`.
Independent review outputs belong in its own `review/` directory.

1. Give precise proposed field definitions and versioned schema/predicate diffs,
   using copies or patch artifacts only. Map every change to the approved policy
   and affected frozen clause: assessments, per-mode decisions, reasons,
   failure-index/preinventory summaries, request precedence and stage applicability.
   Include explicit types, bounds, required/nullable conditions and identity links.
2. Specify mode order/uniqueness, occurrence identity, same-mode evidence links,
   recomputable summaries and reason ordering/attribution. Keep the single
   `result.json` and existing artifact routing; do not invent per-mode result
   files, duplicate candidates, side channels or missing producer observations.
3. Cover conditional required fields for this profile across agreeing,
   disagreement, ineligible, unknown, initial, interrupted and invalid-canonical
   states. Distinguish a real known stop from missing evidence and preserve the
   reviewed rules for entered or unverified history. Explain how unrelated
   profiles and existing evidence remain unaffected or identify a compatibility
   decision rather than silently broadening the scope.
4. Identify synchronized proposed edits to the human protocol, machine protocol,
   schemas/canonical/disposition predicates, schema-control contract, packet notes
   and profile inventory/expectation language. State the version/manifest migration
   plan while preserving all current packet bytes. No cap increases are authorized;
   bounded new field definitions are proposals, not proof of resource sufficiency.
5. Supply an independently reviewable acceptance-test plan for the later complete
   export gate, including the preserved hypothetical pair and combined-case and
   identity/reason/stage negatives. Limited syntax, reference-resolution and
   schema-fragment self-checks are within proposal preparation; label their actual
   scope. Do not claim they demonstrate complete request export, operational
   lifecycle evidence or production behavior.
6. Pin the proposal and actual self-check evidence for independent semantic and
   schema/routing review. Present findings and any remaining decisions to the owner
   before applying anything. This approval is not permission to silently adopt
   further policy choices or run an open-ended correction loop.

## Explicit non-goals

Do not modify frozen contracts/schemas/fixtures/caps, prior proposals/reviews or
numerical sources. No complete exporter/selector/worker implementation or full
export demonstration, fitter/JAX/AD work, resource ledger or cap-sizing exercise,
protocol freeze, A2/Phase A/release acceptance, staging, commit or push. Keep future
production arrays absent. The deliverable is the bounded change proposal and its
review; implementation/application and subsequent gates require separate approval.
