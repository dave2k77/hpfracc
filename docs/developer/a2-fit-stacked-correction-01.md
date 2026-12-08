# FIT-stacked correction cycle 01

Status: **owner approved 2026-11-14; correction and re-review pending**.

The owner approved one bounded correction-and-recheck cycle following the
[reviewer resumption and proposal](a2-fit-stacked-followup-plan.md). This permits
only the formatting repair and draft revisions below. It does not adopt a policy
or authorize applying a contract/schema change. No automatic second substantive
correction cycle is authorized.

## Baseline identities

Starting HEAD: `b87436769998a2f54fa350ac743a4b30d4b3d7f3` on
`fix/phase-a-gpu-hardening`. Existing unrelated changes remain untouched.

Paths below are relative to
`docs/validation/audits/a2-preparation-2026-11-11/`.

| Protected baseline or pre-repair source | SHA-256 |
| --- | --- |
| `fit-stacked-representability-2026-11-14/review/review_structure.py` | `3438bc6bd5e111251e684478dc9cd96e26b3b07784aeb7f35bd8f40d9267758b` |
| `fit-stacked-representability-2026-11-14/review/resumption-delivery-manifest.json` | `9b58fd2b05d19c47674e3bcb571544ec76b61a641b63216ba33790b859c7cf02` |
| `fit-stacked-semantics-proposal-2026-11-14/proposal-manifest.json` | `b3924455b32ba7e31d9d79c3ee0ae494ee8caf2914d224a808c39f687fc754e3` |
| `fit-stacked-semantics-proposal-2026-11-14/review/review-manifest.json` | `d8c969574c4c6b736c2836cd62546ec68c893c3f95610d50dd57b37f5240f5e9` |

Recheck these pins and the original author/contract pins before work. Preserve
both previously reviewed packages, their failed or qualified verdicts and raw
results. Do not relabel an older run or modify a frozen manifest to fit new bytes.

## A. Reviewer formatting repair

Preserve the rejected helper and its declared input/evidence closure byte-for-byte
in a replayable pre-repair snapshot before changing the live helper. The sole
permitted existing executable edit is wrapping the E501 expression at
`review_structure.py:51`; no behavioral, import, path, schema or routing change.
Record before/after hashes and compare parsed Python ASTs without location
attributes. Existing manifests remain historical and unchanged; references to the
pre-repair helper must resolve to its preserved bytes, not falsely claim to
validate the corrected live source.

Keep new repair evidence under the existing representability package's
`review/formatting-repair-01/`. The helper reads the author archive one directory
above itself and creates `independent-structure-results.json` with exclusive
creation. Therefore execute the corrected copy in a fresh privately owned copied
`AUTHOR/review/` layout with the unchanged archive in the proper relative place.
Do not rerun it over the original result, delete old outputs or change the helper's
path logic. Retain the declared interpreter and inputs; no dependency installation.

Required checks: unchanged AST, successful corrected structural replay, exact
comparison with the preserved structural report, scoped and repository lint, and
a separately executed whitespace check with its own captured exit. Preserve raw
outputs, actual exits, input/source hashes and every failure. Obtain independent
review of the narrowly corrected source and its evidence. Passing formatting
checks does not pass full representability or resolve aggregate semantics.

## B. Versioned draft correction

Leave the original proposal and its review unchanged. Write the revised proposal
under `fit-stacked-semantics-proposal-revision-01-2026-11-14/`, a sibling of the
original proposal package, with its own manifest and separate `review/` outputs.
Retain **DRAFT / NOT ADOPTED** throughout.

Limit the revision to SEM-01, SEM-02 and DOC-01, and their necessary consistency
updates and checks:

- SEM-01: propose that a proven stage-entry prohibition determines
  `not_applicable/stage_not_used` for never-entered derivative descendants even
  when separate base evidence is unknown. Unfinished base evidence remains
  unknown; already entered stages and retained observations must not be relabeled
  unused. State the stage/obligation precedence explicitly with the reviewed
  mixed-disagreement/unknown example.
- SEM-02: accumulate every established per-mode gate failure independently of
  the overall outcome precedence. A fully assessed no-qualifier mode retains its
  mathematical decision and attributed tau=1 gate contradiction even if the other
  mode selects or is unknown. Unknown evidence is not evidence of no qualifier.
  Show both reviewed combined cases and preserve other established reasons.
- DOC-01: correct the malformed authorization link in the revised copy only.

Keep the original candidate-pair policy and other proposed choices unchanged
except where these clarifications require consistent prose/table updates. Test
mixed cases and regression examples against the revised declared rules; do not
count logical combinations as fitter observations. Obtain fresh independent
review of the revision and its exact manifest. The deliverable is a reviewed
proposal for the owner's adoption decision, not an implemented policy.

## Stop and ownership boundaries

Only the named live formatting edit, new versioned correction/review evidence,
and coordinating status updates are permitted. Numerical sources, frozen
contracts/schemas/fixtures/caps, author observations and unrelated roadmap changes
remain protected. No fitter/JAX/AD execution, resource accounting, complete-export
claim, protocol freeze, A2/Phase A/release acceptance, staging, commit or push.

Return any further substantive failure for an owner decision; preserve its
verdict and exact inputs instead of silently beginning another correction cycle.
A completed independent review and parent evidence readback are separate gates.
