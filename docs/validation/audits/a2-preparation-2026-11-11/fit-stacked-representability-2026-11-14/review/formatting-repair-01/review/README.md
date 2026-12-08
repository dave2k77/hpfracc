# Independent review: formatting repair 01

**PASS for the approved formatting-only repair and its evidence.** This does not
pass full representability, adopt mixed-mode semantics, or authorize resource
accounting, numerical implementation, contract changes or delivery. Parent
readback of this review remains a separate gate.

## Reviewed boundary

The authority is `docs/developer/a2-fit-stacked-correction-01.md`, section A. The
reviewed repair manifest SHA-256 is
`808dbe54b5fd104c9e50018b93aef7f11efb0414935377c11f239b6d9127ab19`.

The sole existing executable delta is the dictionary-expression line wrap in
`review_structure.py`. The old and new SHA-256 identities are respectively:

- `3438bc6bd5e111251e684478dc9cd96e26b3b07784aeb7f35bd8f40d9267758b`
- `c215d77b0ce8b9c7df5420bedac6b92337d978a3527a3e99f4953058e354b859`

The review checked exact source replacement, not AST equality alone. Parsed ASTs
without location attributes agree, and the preserved diff matches the independently
reconstructed literal diff. Imports, paths, output behavior and routing logic are
unchanged. Inspection found no security concern or logic error in this delta.

## Independently verified evidence

`integrity.json` records verification of:

- All 34 repair-manifest files.
- All 99 regular-file members of the pre-repair snapshot, with unique safe member
  names and exact size/SHA-256 checks; no archive extraction was needed.
- All 29 frozen author files and seven contract pins, against both preservation
  and current repository bytes.
- All 135 nested author-run archive members against their preserved manifest.
- All 35 historical resumption-delivery members against the pre-repair archive.
  Historical helper references therefore authenticate the old source, not the
  corrected live source.
- Original and corrected report identities, raw repair command streams/exits, and
  the standalone whitespace-check command.

The protected pre-repair file map differs only at the authorized live structural
helper. All protected bytes were unchanged by this independent review. Review
writes are confined to this new `review/` directory; the original repair manifest,
author evidence, historical failures and status records were not rewritten.

## Fresh executions

`independent_review.py` implements these checks independently of the repair capture
helper. `run-plan.json` pins its executed source. Every command has its own plan,
raw stdout/stderr, actual child exit and input-identity checks.

| Independent command | Actual exit | Interpretation |
| --- | ---: | --- |
| Preserved old helper, fresh copied layout | 0 | Matches preserved report exactly |
| Corrected helper, separate fresh copied layout | 0 | Matches preserved report exactly |
| Preserved old-helper lint | 1 | Expected control: exactly the original E501 |
| Scoped corrected-helper/capture/review-helper lint | 0 | Pass |
| Repository lint | 0 | Pass at review execution |
| Separately executed whitespace check | 0 | Pass; not an unexecuted shell suffix |

Both structural replays used the original declared auxiliary interpreter and the
unchanged author archive in fresh private `AUTHOR/review/` layouts. Neither reran
into an existing exclusive result destination. No dependency was installed.

Both reports are byte-identical to the original 898-byte report, SHA-256
`b5bf8741e09882dd3e1fef4e7ac9778cca8cb03f650476c97251966231984754`.
This is a root/route structural report covering five static containers, including
negative semantic controls that intentionally pass structure. It is not semantic
acceptance of those controls, a complete request export, or a fitter observation.

## Preserved reviewer-helper preflight

A pre-execution lint check of the newly written independent review helper found
one E501 in its explanatory scope string after formatting. The result and exact
pre-execution source are preserved as `helper-preflight.json` and
`helper-preflight-source.py.txt`. Only that new helper's string layout was wrapped;
no reviewed repair/author file changed. The subsequent executed review, including
scoped and repository lint, passed. This is reviewer-harness preflight history,
not another correction to the structural helper.

## Limits and replay

`verdict.json` is scoped to this formatting repair. Full representability remains
not passed; mixed-mode proposal adoption and scientific acceptance are outside
this review. No fitter/JAX/AD execution, numerical test suite, byte ledger, cap
change, schema edit, staging, commit or push was performed.

Do not rerun `independent_review.py` in this existing evidence directory: its
outputs use exclusive creation. For replay, copy the declared repair/author input
layout and the helper into a fresh directory, use a fresh output location and the
recorded interpreter. Historical manifests must continue resolving the old helper
through the pre-repair snapshot.
