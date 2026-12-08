# Formatting repair 01: verification passed, independent review pending

This is the single owner-approved formatting-only correction recorded in
`docs/developer/a2-fit-stacked-correction-01.md`, whose SHA-256 is
`ad54c47ffc2969ccda73dc546c8512098b4eb548fc5d02d3f8f4635c5d54949d`.
It does not adopt mixed-mode semantics or pass full representability.

## Exact change

Only the dictionary expression previously at `review_structure.py:51` was wrapped
onto multiple lines. No behavior, import, path, schema or route logic changed.

- Pre-repair SHA-256:
  `3438bc6bd5e111251e684478dc9cd96e26b3b07784aeb7f35bd8f40d9267758b`.
- Corrected SHA-256:
  `c215d77b0ce8b9c7df5420bedac6b92337d978a3527a3e99f4953058e354b859`.
- `ast-comparison.json` verifies identical parsed Python ASTs with location
  attributes excluded and checks that the source is exactly the one authorized
  replacement. `formatting-only.diff` records the literal delta.

## Preservation before editing

`pre-repair-evidence.tar.gz` and `pre-repair-snapshot.json` preserve and verify
99 regular-file members before the live edit: the original author/reviewer
package, the seven contract inputs and the correction approval. This includes
all original timeout, failed lint and incomplete verdict evidence. The rejected
helper also survives separately as `review_structure.before.py.txt`.

Historical manifests remain unchanged. Their old helper references resolve to
`pre-repair-evidence.tar.gz#AUTHOR/review/review_structure.py`, not to the corrected
live file. The snapshot records the sole allowed live source delta explicitly.
No earlier failure or qualified verdict was relabeled successful.

The new capture helper initially triggered two UP012 style findings during its
own pre-execution lint check. The failed output and exact helper source were
preserved as `capture-helper-preflight.json` and
`capture-helper-preflight-source.py.txt`; bytes literals replaced unnecessary
UTF-8 encoding calls before preservation/verification execution. The subsequent
preflight passed. This affected only the new capture helper, not the approved
structural helper repair or its behavior. The executed capture helper SHA-256 is
`9152ab50204c367f3cdac48aa107608a1bd7d0033aa1f24ef1d98ced299898d4`.

An initial manifest-finalization command failed Python parsing before execution
because a nested newline literal was quoted incorrectly. Its exact command and
nonzero result remain in `manifest-capture-failed.json`. The corrected capture
command is preserved separately; no helper or verification evidence was changed
by that failed finalization attempt.

## Actual verification

The corrected helper was copied into a fresh private scratch `AUTHOR/review/`
layout, with the unchanged `author-runs.tar.gz` immediately above it. It was run
with the original declared auxiliary interpreter, without dependency installation.
Its exclusively created result was compared byte-for-byte with the preserved
original structural report; the two reports are identical.

| Check | Actual exit |
| --- | ---: |
| Corrected copied-layout structural replay | 0 |
| Scoped corrected-helper/capture-helper Ruff check | 0 |
| Repository Ruff check | 0 |
| Separately invoked `git diff --check` | 0 |

Each check has a fresh `*-plan.json`, raw `*.stdout`/`*.stderr` and
`*-result.json`. The whitespace command really executed separately; its success
is not inferred from an unexecuted `&&` suffix. `author-verification.json` binds
the outcomes. All protected pre-repair paths remain byte-identical except the
single authorized live helper. The corrected structural report still covers the
same five static containers, including intended semantic negatives; schema/route
acceptance does not become semantic acceptance.

## Independent review and replay

Independent review belongs in this package's `review/` subdirectory. Review the
exact manifest, old/new source, AST equality, original archive/report identities,
raw process exits and protected-file delta. The original owner-designated reviewer
must determine independent approval; these are author self-checks only.

For a fresh replay, copy `review_structure.after.py.txt` to
`<fresh>/AUTHOR/review/review_structure.py` and copy the unchanged author archive
from the preserved snapshot to `<fresh>/AUTHOR/author-runs.tar.gz`. Use the
interpreter/argv recorded in `corrected-structural-replay-plan.json`, substituting
only the expressly fresh copied layout. Do not execute over an existing result,
change the helper's path logic or rerun the historical capture into existing files.

No fitter/JAX/AD work, numerical-library changes, frozen contract/schema/fixture
edits, resource ledger, cap change, staging, commit, push, A2 acceptance or policy
adoption occurred. Fresh independent review and parent readback remain separate
from these successful checks.
