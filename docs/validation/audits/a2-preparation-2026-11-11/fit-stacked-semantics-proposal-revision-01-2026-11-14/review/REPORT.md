# Revision 01 independent review — preserved incomplete verdict

**INCOMPLETE / NO INDEPENDENT PASS / DRAFT NOT ADOPTED.** No substantive
revision defect was established. The independent logical sweep remains
unexecuted because a reviewer-harness assertion failed before reaching it, and
the corrected-helper execution was subsequently blocked by a withdrawn approval
prompt. That denial was not retried or bypassed. This is not an additional
author correction cycle and is not a policy-adoption or project-closeout record.

## Exact review target and scope

Revision manifest: `../revision-manifest.json`, SHA-256
`3bc30f81a1d0e0c9a38c1953886f3ff464f0754af1e4ecc25ac01013b666be44`.

Original proposal manifest: sibling
`fit-stacked-semantics-proposal-2026-11-14/proposal-manifest.json`, SHA-256
`b3924455b32ba7e31d9d79c3ee0ae494ee8caf2914d224a808c39f687fc754e3`.

The sole author correction authorization was read in
`docs/developer/a2-fit-stacked-correction-01.md`. No author inputs, old reviews,
numerical sources, frozen contracts, schemas, fixtures or caps were edited.
The parent's independently authorized live formatting helper was deliberately
excluded from byte-invariance checks; its historical manifest was not changed.
No numerical worker, JAX, fitter, AD, resource ledger, broad lint/build,
stage/commit/push, or other profile tree was used or changed.

## Completed evidence and findings

- The pinned revision manifest and its **55 members** matched. The original
  proposal's **16 members**, its review's **8 members**, and the representability
  author's **29 members** also matched. A declared-input closure of **250 files**
  was preserved in `inputs.tar.gz`, with paths, hashes, sizes and membership
  groups in `input-manifest.json`. Numerical source pins and packet members are
  included. This is a task-input allowlist, not a whole-repository snapshot.
- The author's corrected `checks/author-logic-02/before/` closure was copied into
  fresh permitted scratch and executed with the existing frozen environment.
  Its actual exit was **0**; the resulting JSON was byte-identical to the
  preserved author report. It reports **15 controls**, **4,096 vector pairs**,
  **2,394 D+U cases**, **952 gate-with-D/U cases**, and **5 killed semantic
  mutations**. These are author-check results, **not independent confirmation**
  and not fitter observations. The initial author journal was also replayed:
  actual exit **1**, at its preserved unique-replacement assertion. Both old
  runs and both new replay receipts remain preserved.
- Before its failure, the first independent helper checked snapshot/live input
  identity, nested author-archive integrity, the exact revision transformation
  journal, raw-source unified diff equality, and byte-identical pair table.
  Its failure occurred in DOC-01 checking, **before** logical rule enumeration.
  Do not treat its nonzero exit as a successful end-to-end independent review.
- **DOC-01 is a historical reviewer false positive.** The raw original README
  has SHA-256
  `3b70bd946ab302dd913ba34267e6b50f21286d6fb90c565a9bd675f145deb1f3`.
  Original line 8, including its line ending, is 88 bytes with SHA-256
  `6900b1ab176552e5e88076320b19ee0a9288097c26038ded0abdc2dd3103f3ea`.
  A raw-byte check found one complete Markdown link, label `follow-up plan`,
  the expected relative href, and **no literal triple asterisks**. Python-Markdown
  parsed the correct href from both original and revised documents before the
  reviewer's subsequent assertion failed. The href is
  `../../../../developer/a2-fit-stacked-followup-plan.md`.
  The original review remains historical and unchanged.
- The first reviewer helper incorrectly required the original to have the
  revised label `initial drafting plan`. This was a reviewer assertion defect,
  not invalid Markdown or an author defect. Its executed source and actual
  failure are preserved in `runs/reviewer-attempt-01/`. A new scratch version
  changes only that original-label assertion; it has **not** received final
  scoped lint/format verification or execution. No earlier pass is assigned to it.

## Semantic reading — not an executed independent logical verdict

The revised prose explicitly separates unfinished base obligations from
never-entered derivative descendants. SEM-01 requires a known applicable
prohibition plus proved non-entry for `stage_not_used`; actual entry or unknown
entry history cannot be erased. The R,Q,U / Q,Q,R example retains D,Q,U and
base unknowns. This addresses the previously ambiguous overlap in the prose.

SEM-02 explicitly accumulates and attributes a fully assessed mode's
no-qualifier tau=1 contradiction under D/U outcome precedence. Its two reviewed
examples and their mode-swapped controls retain the known mode's reason and do
not infer no-qualifier from U. The candidate-pair table remains unchanged.

D/null remains known disagreement, not missing evidence. Nonwinner stop and the
tau=1 overall indeterminate mapping remain new policy proposals. Global
invalidity, unavailable provenance over local incompatibility, exhaustive
selection, later working failures and immutable prior observations are addressed
in the reviewed prose. A complete implementation or full export was not supplied
or tested. Final independent computational confirmation is still pending.

## Commands, exits and execution boundary

Exact argv, cwd, stdout/stderr hashes and real child exits are in `runs/*.json`
and `preflight*/`. The runner was installed uv 0.11.20 with existing project
Python 3.13.13, Python-Markdown 3.10.2 and Ruff 0.16.7. Commands used
`uv run --frozen --no-sync`; no installation or synchronization was attempted.

| Check | Actual exit | Evidence |
| --- | --- | --- |
| Reviewer preparation lint attempt 1 | 1 | `preflight/lint.json`; rejected source retained |
| Reviewer preparation lint attempt 2 | 1 | `preflight-final/lint.json`; rejected source retained |
| Reviewer v1 final format check | 0 | `preflight-clean/format-check.json` |
| Reviewer v1 final scoped lint | 0 | `preflight-clean/lint.json` |
| Fresh initial author-journal replay | 1, expected historical failure | `runs/author-logic.json` |
| Fresh corrected author replay | 0 | `runs/author-logic-02.json` |
| Independent v1 current-input check | 1, reviewer label assertion | `runs/independent.json` |
| Reviewer v2 scoped QA and execution | **not run** | `blocked-execution.json` |

Reviewer v1 was lint-clean before publication and execution and was not modified
afterward. The author-replay command was
`uv run --frozen --no-sync python -B <fresh-scratch>/<attempt>/before/check_revision.py`.
The full independent v1 command is in `runs/independent-start.json`.

## Reproduction and remaining gate

`inputs.tar.gz` contains the complete declared immutable input closure, including
both author attempts. Their scripts resolve inputs beside themselves and write
`logical-check-result.json` in the copied parent with exclusive creation. Never
execute them over preserved output. Use a fresh privately owned scratch layout
and preserve raw outputs and actual exits.

`independent_review.py` is the **failed executed v1**, retained at its exact
identity, not a passing checker. `unexecuted/independent_review_v2.py.txt` is the
proposed one-assertion reviewer correction, if present in the final inventory.
Further execution requires renewed authorization after the blocked prompt;
complete scoped format/lint first, then run the independent rule checks and
verify the closed review manifest. The task is not independently passed until
that gate succeeds. The parent must not turn this incomplete record into a
policy-adoption, complete-export, resource-sufficiency or project-completion claim.
