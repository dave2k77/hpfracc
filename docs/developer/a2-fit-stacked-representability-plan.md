# FIT-stacked representability gate

Status: **owner approved 2026-11-14; preparation only; execution and independent
review pending**. This records the discussion's explicit approval of the bounded
representability check, not approval of numerical implementation or a completed
result.

## Scope and baseline

Profile: `FIT-stacked-tau1-f32-GL` only. Baseline branch is
`fix/phase-a-gpu-hardening`, revision
`b87436769998a2f54fa350ac743a4b30d4b3d7f3`. Local HEAD and the live remote branch
matched before recording this approval; the working tree was clean.

The question is whether the existing frozen format can preserve both modes'
known candidate qualifications and explain the occurrence-level assessment and
result when eager/JIT qualifications differ, including an unchanged winner.
Neither representability nor unrepresentability has been established.

Read the [A2 protocol](a2-compression-budget-protocol.md) and
[schema/control contract](../validation/audits/a2-preparation-2026-11-11/schema-control-contract.md).
The seven selected baseline pins below were measured before this approval record
was written. They identify inputs; they do not constitute replay of earlier
archives or approval of the draft protocol.

Paths below are relative to the repository root, except that `packet/` abbreviates
`docs/validation/audits/a2-preparation-2026-11-11/`.

| Input | SHA-256 |
| --- | --- |
| `docs/developer/a2-compression-budget-protocol.md` | `f1a62214e8636f4e8f4862c0824f40e0fe546e5430eee9f8ce6740ae3e5cca03` |
| `packet/protocol.json` | `4622bd8740f592656a0cdba9ede5d8a6d44476413ae47a4fa576ab4c62b1ac9c` |
| `packet/fixtures.json` | `7c50cf5a7ff86a1875f3324d413cc3f11fe6c63f4e1acd7633bf89f564b951e5` |
| `packet/record-schemas.json` | `352939c1ff381276a22173f39d8ab02b370be4456740df96fa90c467dca4c706` |
| `packet/schema-control-contract.md` | `516d46e749ff1a8fe37fb171f50e0eebe9b14c93cbba185f879e1f5e5e5278a1` |
| `packet/comparison-policies.json` | `b40bf84e1d80307fed190c0beb8f4d2fce7883b8d50a7da37d6adf07010bbcbf` |
| `packet/packet-manifest.json` | `2d572491100e76897bc4c298f1a75387110e6942a027da9eeae14b06aadec481` |

## Approved procedure and acceptance

1. Recheck the pinned inputs and the live checkout. Keep frozen input,
   candidate configurations, schemas, criteria, caps, numerical sources and
   prior evidence unchanged. Preserve the profile's missing production-fit
   arrays as missing.
2. Prepare a pair of explicitly STATIC/HYPOTHETICAL semantic witnesses in which
   both modes retain the same winner, while a nonwinner's qualification in one
   mode changes between the witnesses. Keep other qualification verdicts fixed.
   Derive every affected bound and binding consistently from the hypothetical
   inputs; do not merely change an expected-status label. This is not a claim
   that the actual fitter realizes either witness. If such a witness cannot be
   constructed within scope, report that unresolved construction separately from
   a proof of schema impossibility.
3. Exercise the existing closed record definitions and artifact routing, including
   the single `result.json` route. Static witness containers are not run artifacts.
   No hypothetical process, producer or fit record may be reported as an actual
   execution observation; use the contract's explicit static-witness distinction.
4. Independently recover each mode's qualification vector and winner from the
   permitted evidence and frozen rules, without reading expected outcomes or an
   unexported side table. Recover the changed nonwinner verdict in the paired
   control. Retain the complete required intermediate bound evidence rather than
   reducing the exported record to a final threshold.
5. Explain the single occurrence-level `status`/`qualifies` pair and overall
   result using existing normative rules. Schema acceptance, a reason enum, or
   winner agreement is insufficient. Do not discard a known mode, relabel known
   disagreement as missing evidence, duplicate occurrences to invent modes, or
   silently adopt a new aggregation rule. Any additional semantic rule is a
   proposed contract change and triggers the stop boundary below.
6. Separately test an inconsistent-record negative control: alter the declared
   qualification while retaining the underlying evidence and refresh enclosing
   digests where required. Require semantic rejection, not only a digest failure.
   This negative control does not substitute for the internally consistent pair.
7. Preserve the exact author inputs, helper source, generated witness artifacts,
   commands, outputs and actual process exits. Supply a replayable, bounded
   package for independent review. A reviewer must independently recompute the
   semantic round trip rather than accept the author's expected labels. Keep
   self-checks, completed independent review and parent readback separate.

## Output ownership and stop boundary

New author artifacts belong under
`docs/validation/audits/a2-preparation-2026-11-11/fit-stacked-representability-2026-11-14/`.
Keep independent review outputs in a separate `review/` subdirectory without
rewriting author artifacts. Preserve rejected attempts and any failed verdict.
The coordinating status edits are this plan, the handoff and VAL-013's tracking
note; they are not numerical or acceptance evidence.

The deliverable is either a reviewed, scope-limited representability result or a
precise documented gap/unresolved question with the evidence and owner decision
needed. Stop on a semantic gap rather than improvise an export or new schema.
Failure to find an encoding is not automatically proof that no encoding exists.

No fitter/JAX/AD execution, numerical-library changes, schema/protocol/fixture
changes, replacement caps, byte-ledger implementation, expansion to other
profiles, protocol freeze, A2/Phase A/release acceptance, commit or push is
approved by this increment. Resource accounting remains subsequent work requiring
its own go-ahead. No execution or independent-review result is claimed here.
