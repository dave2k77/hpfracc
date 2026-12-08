# Independent review: verified partial result, justified semantic stop

## Verdict and boundary

The executed independent checks corroborate the author's **base-projection
information-preservation result** and the decision to stop before assigning
mixed-mode aggregate semantics. The full representability gate has **not passed**.
No schema impossibility is proved, and no new aggregation rule is adopted.

The pinned author manifest is `../author-manifest.json`, SHA-256
`485185d749c951c0359593086f1cef518791a56e29979b8d716668296b902152`.
Author bytes and the seven contract pins were verified without modification.
Review outputs are confined to this directory; copied execution used disposable
scratch. Existing coordinating changes, including a roadmap change present at
review start, were left untouched. No staging, commit, numerical worker, fitter,
JAX/AD execution, schema/cap change or resource ledger was performed.

**Closeout limitation:** after the successful substantive checks, reviewer-only
lint cleanup and fresh-output-directory support were added. The attempted final
replay/structure/lint batch was blocked by an execution-approval timeout. The tool
reported that zero calls ran and prohibited retry; no retry was made. Therefore
there is no final cleaned-helper replay, fresh structural-engine replay, final
lint pass, or completed reviewer manifest/readback claim. The initial successful
executed sources survive as `review_integrity.py.pre-format.txt` and
`review_math.py.pre-format.txt`. Their original results remain the review evidence;
the cleaned `.py` files and `review_structure.py` are not represented as verified
final executables. See `verdict.json` for the bounded machine-readable disposition.

## What actually executed

1. `integrity-run-result.json` records an actual zero exit. The independent
   integrity check verified all 29 author-manifest members, all 135 regular archive
   members and all seven protected contract pins. It checked copied-input hashes
   and raw stdout/stderr bindings for all seven historical runs. Historical exits
   remain `1,0,1,0,0,0,0`; neither RED run was relabeled passing.
2. Copied-input execution reproduced the three author tests and all six generated
   JSON outputs byte-for-byte. Raw streams and actual exits are in
   `author-tests-replay.*`, `author-exercise-replay.*` and `replay-results.json`.
   These are repeated static checks, not additional scientific cases.
3. `math-run-result.json` records an actual zero exit and the executed reviewer
   source digest `64bc59b769cf11831d9cefe0f058438b845b8805a11a531c286d5fb63fc3f0cd`.
   This source is preserved in `review_math.py.pre-format.txt`. It imports neither
   the author builder nor reader. It uses a falling-product GL formula, recursive
   SOE states and impulse-response Jacobians, independently reconstructing all
   58 populated exact slots / 3,406 rational values per witness, including all
   306 intermediate/final bound cells, residual identities and analytic gradients.
4. The independent decoder consumes routed bodies, not witness labels, fixture
   expected outcomes or the author's decoded side table. Fixture access is used
   separately to authenticate the frozen input, occurrence configurations and
   inventory. The mathematical decoder uses no expected-outcome field.
5. Both the archived and independently regenerated re-signed wrong-intermediate-
   bound controls are rejected for false mathematics; a re-signed missing-row
   control is rejected for cardinality. The archived flag-only control retains
   valid outer hashes but contradicts the independently recovered qualification.
   These controls exercise the bounded projection, not a full exporter/validator.

The exact results are in `independent-math-results.json`. In supplied order
`(8,2,4)`, they are:

| Projection | Eager | JIT | Winner in both modes |
| --- | --- | --- | --- |
| Agreeing | false,true,false | false,true,false | fit2-f32-GL |
| Nonwinner-discordant | false,true,false | false,true,true | fit2-f32-GL |

Only the JIT occurrence-2 dependency closure changes: its raw fit, derived exact
quantities and dependent bindings/wrappers. Other verdicts and both winners are
unchanged. For the qualifying construction, epsilon is exactly
`14947566967753/140737488355328` and maximum B is
`463374576000343/562949953421312`. For the zero-coefficient construction they are
`1/2` and `31/8`. These are hypothetical finite mathematics, not production-fit
observations or realizability under the fixed fitter/rate grid.

Each witness retains 970 routed bodies, including 88 populated and 866 explicitly
not-evaluated slots. This is a projection, not a complete conformant request export.
The agreeing `result.json` probe is explicitly structural/fragmentary; its
unmeasured counters and missing complete-run evidence are not accepted as an
operational result. No discordant aggregate result is present.

## Normative assessment

The relevant authorities were read directly, not inferred from schema acceptance:

- `fixtures.json#/real_worker_inventory/base_candidates`: independently assess all
  three candidates in each mode; require selected ID/outcome agreement or stop.
- `record-schemas.json#/$defs/assessment`: one status/qualification pair per
  occurrence, with mode-bearing slots but no explicit mode field on the assessment.
- `record-schemas.json#/x-canonical-parse-predicate/8`: selected/all-known/minimum,
  no-qualifier/all-known and unknown/incomplete-result rules.
- A2 protocol sections 4, 5 and 7: per-fit exact bounds, exhaustive policy,
  mode-specific actual arrays and reference identity.
- `schema-control-contract.md` typed dispositions/bindings and `packet-notes.md`
  working-stage obligations; the frozen single `result.json` route.

These prescribe the individual mode calculations and their retention. I did not
identify an explicit rule assigning the occurrence-level scalar qualification when
those known mode verdicts differ. Applying AND/OR, choosing a privileged mode or
interpreting `outcome agreement` as a new aggregate status would add a semantic
interpretation that the approved plan expressly forbids adopting silently.
The word `outcome` also does not itself supply a scalar assessment encoding for a
stop. `gate_contradiction` is an available reason, not that missing mapping.

This is a documented unresolved normative mapping, **not a proof that no valid
encoding exists**. The successful evidence projection shows that known per-mode
information can be retained. It does not supply the meaning of the aggregate
assessment or a complete result. Missing derivative/working evidence in these
projections independently prevents complete-request acceptance and must not be
confused with the fully known base qualification disagreement.

## Decision needed

Before progressing, identify an existing authoritative interpretation or separately
authorize a contract clarification answering both questions:

1. What exactly does a candidate occurrence's scalar `status`/`qualifies` mean when
   eager and JIT have different known bound verdicts?
2. How must the overall result express that disagreement, including when the
   selected winner agrees, without discarding known evidence or treating it as
   unavailable?

This review selects no answer. Resource-ledger work remains outside this approval.
Parent readback and any tracked status transition remain the coordinator's work.

## Reviewer tooling history

The first scoped reviewer lint command failed with line-length warnings and an
implicit non-strict adjacent-pair `zip`. Its output is preserved in
`reviewer-lint-initial.json`. Both executed sources were preserved before cleanup.
The first formatting pass left two line-length findings, recorded in
`reviewer-lint-cleanup.json`; a subsequent source edit addressed those strings and
added explicit fresh output subdirectories. Two optional-stream typing warnings
were also addressed by explicit assertions. No author source was changed.
The final verification attempt did not execute, as disclosed above. Do not infer
a final lint/replay pass from the fact that the preceding substantive checks passed.
