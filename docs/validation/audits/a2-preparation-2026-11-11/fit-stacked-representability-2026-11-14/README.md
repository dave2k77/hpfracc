# Author checkpoint: stopped at aggregate semantics

Status: **author static checks executed; full representability gate NOT passed;
independent review pending**. No contract, schema, cap or numerical source changed.

## What the author has and has not demonstrated

The allowed slot records can preserve distinct mode-specific base evidence. The
separately implemented reader recovers both qualification vectors and both winners
from those records without fixture expectations, witness labels or a verdict
side table. This is an information-preservation result for a **base-evidence
projection**, not a complete conformant request export.

The author has not justified the single occurrence-level `assessment.status` /
`assessment.qualifies` pair for a candidate whose two known mode qualifications
differ. No discordant `result.json` is constructed. The stop is a request for
normative clarification / independent review, **not a proof of schema
impossibility**, and not an assertion that every possible interpretation has
been disproved.

The approved plan is
[`a2-fit-stacked-representability-plan.md`](../../../../developer/a2-fit-stacked-representability-plan.md).
Its seven pins are rechecked before every captured run. Copies of all seven,
`packet-notes.md`, and the approved plan are preserved beside each copied source
entrypoint. Production candidate arrays in the frozen packet and expanded request
remain null; no fitter, JAX, AD or numerical-library test was run.

## Exact hypothetical pair

Both witnesses use the frozen `(17,3)` float32 input, tau=1, candidate configuration
and supplied order `(8,2,4)`. The separate containers explicitly label their fit,
producer and launch bodies **STATIC/HYPOTHETICAL**, not execution observations.
They contain no actual working outputs/objectives/cotangents or invented `q`.

The hypothetical arrays are constructed explicitly, not fitted:

- Two-pole candidate: c=(1/4,1/4), rho=(1/2,7/8).
- Eight-pole candidate: all coefficients zero, all rhos 1/2.
- Four-pole candidate in the agreeing witness and in the discordant witness's
  eager mode: all coefficients zero, all rhos 1/2.
- Four-pole candidate in the discordant witness's JIT mode: all coefficients 1/8,
  rho=(1/2,1/2,7/8,7/8).

The exact maximum residual of the qualifying construction is
`14947566967753/140737488355328`; the zero-coefficient construction has epsilon
`1/2`. These are binary32-representable hypothetical fit inputs, not observed
production coefficients. Mathematical array eligibility is checked; realization
by the fixed production fitter/rate grid is neither asserted nor established.
Mode labels and hypothetical producer fields do not authenticate execution.

Recovered qualification vectors in supplied occurrence order:

| Witness | Eager | JIT | Both winners |
| --- | --- | --- | --- |
| agreeing | false,true,false | false,true,false | fit2-f32-GL |
| nonwinner-discordant | false,true,false | false,true,true | fit2-f32-GL |

Each projection has 970 routed record bodies: 954 quantity slots, 13 producer
bindings, input bundle, request and hypothetical launch. Of the quantity slots,
88 have explicitly hypothetical/raw or host-computed exact payloads; 866 retain
`not_evaluated` and null payloads. All intermediate B rows are retained and all
306 bound cells per witness are independently checked. The full comparison and
fit-check inventories remain in the input bundle, but completed comparison/check
records, observations, final process/index/manifest and aggregate result are
**not** claimed or supplied as a completed run. The projection's outer digest
inventory is a static container field, not the protocol's `run-manifest.json`.

Builder and reader use different arithmetic formulations: recurrence/prefix
increments versus binomial prefix weights/signed convolution. The reader also
checks the residual convolution identity, every bound/error cell, full matrices
and analytic input gradients. The latter are host exact calculations, not AD.

## Precise unresolved normative question

Relevant frozen authorities (copied into every run's `before/inputs/`):

1. `fixtures.json#/real_worker_inventory/base_candidates` requires assessment of
   all candidates separately in both modes and selected-ID/outcome agreement.
2. `record-schemas.json#/$defs/assessment` supplies one status and one nullable
   qualification value per occurrence, without a mode field. Its slots can retain
   mode-specific evidence, so information loss is not established.
3. `record-schemas.json#/x-canonical-parse-predicate/8` defines known-qualifier,
   known-rejection, unknown, ranking and overall-result conditions, but does not
   explicitly define aggregation of two different known mode qualifications.
4. A2 protocol sections 5 and 7 and `packet-notes.md` require exhaustive assessment
   and actual mode-specific evidence. `gate_contradiction` is a reason value, not
   itself an aggregation definition. Routing contains one `result.json`.

For the discordant `fit4-f32-GL` occurrence, choosing eager-only, JIT-only,
conjunction or disjunction would determine different meanings for the scalar
field. The author found no explicit authority selecting such a meaning. Known
mode disagreement is not unavailable evidence. The complete per-mode arrays could
support a future explicit interpretation, but adopting it here would go beyond
the approved no-new-rule boundary.

**Review question:** identify an existing normative interpretation and show that
it preserves these known mode outcomes while satisfying the scalar assessment
and overall-result rules; otherwise confirm the narrowly documented semantic gap
and ask the owner to authorize a contract clarification. This checkpoint does
not choose a clarification or a final disagreement disposition.

## Captured execution and controls

Each `runs/*/start.json` identifies copied pre-run inputs and command. These
`runs/` paths are **members of `author-runs.tar.gz`**, not live directories.
`archive-manifest.json` lists every member's size/hash and the archive digest;
all 135 member bodies were read back before the loose run tree was removed.
Raw streams and `exit.json` preserve the actual child exit and unchanged-input
check. Early runs are immutable; later source is not retroactively substituted
into them. A fresh isolated replay reproduced all six generated JSON outputs
byte-for-byte; its commands/exits are in `checks/portable-replay.json`.

Current-tree QA is recorded separately under `checks/qa-*`; it is not numerical
validation or independent approval. Other participants own the coordinating
progress documents; this author's writes are confined to this evidence directory.

| Run | Actual result | Meaning |
| --- | --- | --- |
| `01-collected-absence-red` | exit 1, one failure | Collected missing-module RED; semantic assertions not reached. |
| `02-base-pair-green` | exit 0, one passing test | Base-pair round trip only. |
| `03-inconsistent-control-red` | exit 1, one pass/one failure | Decision stub accepts a contradictory declared qualification. |
| `04-inconsistent-control-green` | exit 0, two passing tests | Agreeing-mode qualification guard rejects the contradiction. |
| `05-final-author-tests` | exit 0, three passing tests | Adds a posthoc re-signed intermediate-bound negative control; not an additional TDD RED. |
| `06-author-exercise` | exit 0 | Preserves the pair, controls and explicit author stop report. |
| `07-structural-schema-check` | exit 0 | Independent JSON Schema engine validates root definitions and exact routes of both projections and controls; not semantic acceptance. |

`runs/06-author-exercise/outputs/` holds the author artifacts. The agreeing
`result.json` **shape probe** has only B slots in its assessments and explicitly
unmeasured zero counter placeholders. It is not a full result or evidence-budget
measurement. Its deliberately inconsistent counterpart changes only the declared
four-pole qualification and refreshes the outer result digest; the semantic
control rejects it despite the matching digest. This tests an agreeing-mode
assessment fragment, **not** a completed whole-request result validator.

The second negative changes an intermediate B value while retaining the final
row, re-signs its payload descriptor, producer binding, dependent slot links and
outer inventory, and is rejected for exact arithmetic rather than digest failure.
Both negative controls still pass structural schema validation, as expected.

The project interpreter has no `jsonschema` installation. That discovery command
failed before capture setup and is recorded here as a tool-level environment
probe, not a preserved worker run. No package was installed. The optional
structural check uses the already installed auxiliary Python/jsonschema recorded
in run 07; it is not represented as a locked HPFRACC dependency. All host
construction/reader tests use `uv run --frozen python`. Initial direct Ruff checks
reported style/loop-capture warnings; those were corrected before final copied
runs. Their tool outputs were not captured as raw files and are not relabeled as
passing historical checks. Earlier code snapshots remain in the RED/GREEN runs.

## Replay and boundaries

From the repository root, a fresh, uniquely named copied-input run can be made:

```bash
uv run --frozen python -B docs/validation/audits/a2-preparation-2026-11-11/fit-stacked-representability-2026-11-14/capture.py NEW-NAME test_gate.py -v
```

`NEW-NAME` must be replaced by a fresh lowercase name; the capture helper refuses
an existing output directory. To replay preserved inputs without constructing a
new repository snapshot, copy `runs/06-author-exercise/before/` to a fresh private
scratch directory, invoke its `test_gate.py`, then its `exercise.py`. Both resolve
inputs beside the copied source; `exercise.py` writes a new sibling `outputs/`
and refuses an existing destination. Do not rerun it in the preserved run.

Independent review belongs in `review/` and must not rewrite these author bytes.
The subsequent resource ledger, schema/cap changes, numerical implementation,
protocol freeze, A2 acceptance, commit and push remain unapproved.
