# Development hand-off — 2026-11-14

Resume on `docs/a2-preparation` (split from `fix/phase-a-gpu-hardening` after advancing `main` to `a3951bd`). This is a navigation and continuation
checkpoint, not a new scientific acceptance record.

## Where work stopped

The latest completed increment is the predicate-only `CAP-AUTH-TYPE-01` / VAL-017
repair and its static cap-after-qualifier trace. Read the
[repair checkpoint](../validation/audits/a2-preparation-2026-11-11/cap-after-qualifier-trace-2026-11-13/identity-repair-2026-11-13/README.md),
then its `outcome.json`, `final-manifest.json` and `completion-readback.json`.
The final manifest SHA-256 is
`d609c3a5a8797a2a13b8285d6956683e47ac375c79b160481626efd54d5267a3`.

The independent review verifies 230 scoped checks; parent readback verifies the
720-file review inventory and separately replays 69 independent controls.
All three valid canonical traces and their 38/27/28 emitted bodies are unchanged.
The corrected private helper is inside the checkpoint's
`correction-evidence.tar.gz`; its identity and member inventory are recorded by
`correction-result.json` and `correction-preservation.json`. The numerical library,
main static checker, scientific criteria and resource caps did not change.
The original rejected helper, failed verdict and counterexamples remain failures.

The local closure passed repository lint, 23 documentation tests, strict docs
and whitespace checks. Full numerical CPU/CUDA suites were not rerun for that
closure. Inherited archived checker/test lint findings remain disclosed; a green
repository lint command does not inspect every archived source.

## Approved resumption — 2026-11-14

The owner approved the bounded
[FIT-stacked representability gate](a2-fit-stacked-representability-plan.md).
This is the immediate preparation-only increment, ahead of resource accounting:
check whether the frozen export can preserve mode-specific qualification
information, including differing nonwinner verdicts with the same winner.
The approval plan remains an unchanged authorization-time snapshot. The
[author checkpoint](../validation/audits/a2-preparation-2026-11-11/fit-stacked-representability-2026-11-14/README.md)
now demonstrates information preservation for a hypothetical base-evidence
projection, not a complete request export. It stops at the unresolved mapping
from conflicting known mode verdicts to the single assessment and overall result.
The [review findings](../validation/audits/a2-preparation-2026-11-11/fit-stacked-representability-2026-11-14/review/README.md)
corroborate the scoped mathematics and stop; final reviewer closeout is incomplete
because the post-cleanup verification batch did not execute after its approval
timed out. Do not retry that batch without explicit approval.

Parent readback verified the pinned author's 29 files, 135 archive members and
seven unchanged contract inputs, the preserved executed reviewer math-source
identity, and saved replay stream/exit consistency. This was byte/receipt
verification, not fresh test execution or verification of the cleaned helpers.
The full representability gate remains **NOT PASSED**; no schema impossibility is
proved. An authoritative interpretation or separately approved clarification of
both aggregate assessment and overall-result semantics is needed. Numerical
implementation, contract/cap changes and the subsequent byte ledger remain
unapproved. Preserve author/reviewer evidence and the existing unrelated roadmap
diff; no staging or delivery is authorized by this status update.

The owner subsequently approved the
[reviewer resumption and draft-only semantics proposal](a2-fit-stacked-followup-plan.md).
That approval covers the four preserved reviewer commands after input-pin checks,
and a separately reviewed proposal without applying it to frozen contracts.
At authorization, execution/drafting results were pending. Preserve the earlier
unexecuted attempt; approval does not retroactively change it or pass
representability.

Pre-correction readback: all four preserved reviewer commands executed. Integrity,
mathematical replay and structural checks exited zero; lint exited one for E501
at `review_structure.py:51`. Its `&& git diff --check` suffix did not execute.
The [resumption result](../validation/audits/a2-preparation-2026-11-11/fit-stacked-representability-2026-11-14/review/RESUMPTION.md)
was blocked at that checkpoint, without a new approval timeout or reported
rate-limit error.
The [semantics proposal review](../validation/audits/a2-preparation-2026-11-11/fit-stacked-semantics-proposal-2026-11-14/review/README.md)
is complete with required clarifications SEM-01 (mixed known disagreement/unknown
stage applicability) and SEM-02 (per-mode reason accumulation), plus a malformed
link note DOC-01. The policy remains DRAFT / NOT ADOPTED.

Parent readback verified all 16 proposal members, 35 resumption-delivery members
and eight proposal-review members against their manifests, and rechecked the
frozen author and contract pins. This is preserved-evidence readback, not a new
mathematical replay. Reviewer formatting repair and a versioned proposal
correction required bounded authorization; full representability, contract
application and resource accounting remain on hold.

The owner has now approved [correction cycle 01](a2-fit-stacked-correction-01.md):
one formatting-only reviewer-helper repair with preserved original bytes, and a
separately versioned draft correction for SEM-01, SEM-02 and DOC-01, followed by
independent re-review. No policy adoption, contract application or automatic
second substantive correction cycle is authorized.

The [formatting repair review](../validation/audits/a2-preparation-2026-11-11/fit-stacked-representability-2026-11-14/review/formatting-repair-01/review/README.md)
now passes independent review and parent readback. The exact line wrap and AST,
preserved old/new reports, manifest/archive bodies and raw exit/stream bindings
were checked. This resolves the formatting-only blocker, not full representability.
The [semantics revision 01 checkpoint](../validation/audits/a2-preparation-2026-11-11/fit-stacked-semantics-proposal-revision-01-2026-11-14/CHECKPOINT.md)
was author-checked with its manifest verified by the parent; fresh independent
semantic review was pending at that checkpoint. It remains DRAFT / NOT ADOPTED.

DOC-01 readback correction: the original pinned source link is valid and parses
to the existing follow-up plan. The apparent malformed link was in the returned
tool view, not the raw file. Parent raw-source/parser checks corroborate the
revision's correction. Preserve the original review finding and failed change
journal as historical evidence rather than editing them retrospectively.

The independent review subsequently stopped on a reviewer-only link-label
assertion; its corrected-helper command was blocked by a withdrawn/unanswered
execution prompt. The owner explicitly
[approved reviewer execution resumption](a2-fit-stacked-review-resumption.md)
for scoped QA, the independent check and evidence finalization. Preserve the
blocked command/source record before launch; renewed execution and final review
results were pending at that authorization. This did not reopen the author
correction cycle.

The [resumed independent review](../validation/audits/a2-preparation-2026-11-11/fit-stacked-semantics-proposal-revision-01-2026-11-14/review/RESUMPTION-REPORT.md)
now passes the scoped draft-logic/integrity gate. Its
[parent readback](../validation/audits/a2-preparation-2026-11-11/fit-stacked-semantics-proposal-revision-01-2026-11-14/review/parent-readback.json)
verifies all 66 review files, 250 snapshot/live inputs and 13 raw-stream receipt
pairs, the exact reviewer correction, and the successful resumed exits. These
sets overlap and are not additional scientific cases. The earlier failures,
withdrawn attempt and incomplete report remain unchanged.

SEM-01 and SEM-02 are resolved within this bounded proposal review; DOC-01 is
confirmed as a historical reviewer false positive. No further author revision
is requested by that review. Its preserved DRAFT / NOT ADOPTED and pending-owner
fields remain historical, not editable delivery receipts.

The owner has now [approved the policy direction and bounded contract/schema
proposal](a2-fit-stacked-contract-proposal-plan.md). Prepare exact proposed
definitions, predicates, conditional field obligations and synchronized clause
changes in a new package; do not edit the frozen packet. No operational contract
has been amended. Applying changes, complete-export representability, resource
accounting and numerical work remain separate, unapproved gates.

## Next session

1. Check the live branch, working tree and remote before editing. Read the
   [Phase A programme](phase-a-completion.md),
   [issue tracker](bug-resolution-tracker.md) and
   [A2 draft protocol](a2-compression-budget-protocol.md).
2. Prepare the approved one-profile contract/schema proposal and obtain its
   independent semantic and schema/routing review. Preserve all frozen packet
   bytes. Complete-export proof and conditional resource accounting for the eight
   blocked profiles remain later work; the static traces do not establish
   whole-packet sufficiency or authorize resource-cap changes.
3. Present a bounded next-work proposal for approval before new implementation
   or cap changes. Preserve missing fitter/worker/AD observations as missing;
   do not fabricate values to complete a ledger. A2 acceptance, protocol freeze
   and broader Phase A/release gates remain open.

## Delivery and evidence precautions

The owner separately authorized committing and pushing this checkpoint and
updating this hand-off on 2026-11-14. Obtain the containing revision from Git;
this file deliberately does not embed its own commit SHA or predeclare push/CI
success. Verify the remote branch and inspect CI for that exact revision.
Older `commit/push=false` fields describe their original local checkpoints and
are preserved, not rewritten as delivery receipts.

The [privacy-remediation package](../validation/audits/a2-preparation-2026-11-11/privacy-remediation-2026-11-13/README.md)
identifies the approved sanitized derivative. Its private original and personal
delivery receipts must remain outside the repository. The derivative omits eight
receipt members and is not a complete replay closure for every historical script.
Do not run archived collection/closure scripts blindly: they can write old
locations or require the pre-commit HEAD/index. After delivery, validate preserved
artifact bytes and declared scope rather than trying to recreate historical Git
state or interpreting an expected old-HEAD mismatch as source corruption.

Scratch directories are disposable. Resume from the repository's preserved
archives and manifests, not from absolute scratch paths in historical receipts.
