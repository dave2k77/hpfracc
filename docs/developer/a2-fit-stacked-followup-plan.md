# FIT-stacked reviewer resumption and semantics proposal

Status: **owner approved 2026-11-14; execution and drafting pending**.

This is the owner's explicit approval of (1) the paused reviewer-only
replay/structure/lint batch and (2) drafting, but not applying, a proposed contract
clarification for independent review. It does not amend the earlier
[representability plan](a2-fit-stacked-representability-plan.md), adopt an
aggregation policy, or declare the representability gate passed.

## Verified starting point

Branch `fix/phase-a-gpu-hardening`, HEAD
`b87436769998a2f54fa350ac743a4b30d4b3d7f3`, matches the live remote branch.
Existing coordinating documents, the unrelated roadmap diff, and untracked
author/reviewer evidence remain in place; nothing is staged or committed.

The frozen author manifest remains
`485185d749c951c0359593086f1cef518791a56e29979b8d716668296b902152`.
All its author files and seven contract inputs were rechecked before recording
this approval. Author files, the original approval plan, frozen contracts and
prior evidence must remain unchanged.

## A. Resume the preserved reviewer batch

The authoritative literal commands, working directory, dispatch and timeouts are
in
[blocked-batch-resumption-inputs.json](../validation/audits/a2-preparation-2026-11-11/fit-stacked-representability-2026-11-14/review/blocked-batch-resumption-inputs.json),
SHA-256 `ae307f97c11f9f3518d0901372c8f051a20ed0f5c4dc7b6d8cd849c5145a6768`.
It records an earlier unexecuted attempt. Its false authorization/execution fields
remain historical and must not be rewritten; this document supplies the new
owner approval.

The three current helpers match that record:

| Helper | SHA-256 |
| --- | --- |
| `review_integrity.py` | `99279219f067d5becb5ef1af9a88861d729df6000a91629524eec18cd277dcb0` |
| `review_math.py` | `ae292cf257989ea059268d7fd49596c03ebbcd3565bcb8ec8ad2e8ed74dcd346` |
| `review_structure.py` | `3438bc6bd5e111251e684478dc9cd96e26b3b07784aeb7f35bd8f40d9267758b` |

Recheck all pins and inspect the entrypoints before execution. Execute the four
preserved commands without silently substituting sources, commands or an
interpreter. The planned receipt files were absent at approval readback; check
again and refuse to overwrite earlier evidence. Capture fresh pre-execution plans,
raw stdout/stderr, actual child exits, source/input bindings and output identities
under the existing `review/` directory and fresh private scratch where required.
Record this as an approved resumption, not retroactive execution of the blocked
attempt. Preserve the original verdict, README, source snapshots, lint failures
and timeout record. Prefer a separate `resumption-verdict.json` and supplementary
readme to replacing the earlier incomplete verdict.

Report each actual check outcome and completed-review status separately from
full representability. A green replay/structure/lint batch can verify the cleaned
reviewer tools and support closeout of the scoped review; it cannot resolve the
aggregate semantics or pass the full gate by itself. Stop and report changed pins,
missing prerequisites, new execution-approval blocks or substantive check failures.
No additional helper repair, dependency installation or broader numerical run is
implicitly authorized.

## B. Draft a proposed contract clarification

Write a separate proposal under
`docs/validation/audits/a2-preparation-2026-11-11/fit-stacked-semantics-proposal-2026-11-14/`.
Keep it explicitly **DRAFT / NOT ADOPTED**. Independent comments belong in that
proposal's own `review/` subdirectory, not the frozen author package or reviewer
execution outputs. The proposal can proceed independently of batch scheduling,
but must retain the incomplete-review caveat until actual closeout is read back.

Define the proposed meaning of both:

1. A candidate occurrence's aggregate `status` / `qualifies` when the eager and JIT
   bound verdicts are both known and differ.
2. The overall result and permission to proceed when modes disagree, including
   same-winner/nonwinner-discordance and different-winner cases.

Explain the proposed handling of agreeing cases, known ineligibility, missing or
corrupt evidence, and existing request-error/exhaustive-assessment precedence.
Keep known disagreement distinct from unknown evidence, and preserve the full
per-mode information. Cite current clauses and identify every proposed semantic,
record-field or routing change; do not describe a new policy as already implied
by a reason enum. State the consequences and alternatives, with a recommendation
for the owner's decision rather than silently choosing a rule.

Use the existing hypothetical witness pair to explain the proposed behavior;
do not invent production observations or claim complete export from the existing
base projection. Review the proposal independently for coherent assessment and
result semantics and compatibility with frozen scientific criteria. The output
is a proposal and review for owner consideration, not a revised contract or an
implementation. Any hypothetical examples remain explicitly hypothetical.

## Unchanged stop boundary

No numerical-library/fitter/JAX/AD work, frozen schema/protocol/fixture edits,
replacement caps, resource-ledger implementation, expansion to other profiles,
protocol freeze, A2/Phase A/release acceptance, staging, commit or push is
approved here. Host exact-arithmetic replay of the preserved static checks is
part of stream A, not a production numerical run. Applying a clarification or
starting downstream accounting requires a further owner decision.
