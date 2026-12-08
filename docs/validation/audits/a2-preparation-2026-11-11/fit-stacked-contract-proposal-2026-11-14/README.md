# FIT-stacked contract/schema proposal

**PROPOSED / NOT APPLIED — review requested with explicit application holds.**
This is a separate versioned proposal for `FIT-stacked-tau1-f32-GL`. The policy
direction is approved for proposal preparation; no frozen normative packet has
been changed, no complete export demonstrated, and no implementation or resource
accounting begun.

Drafting scope: [approved contract-proposal plan](../../../../developer/a2-fit-stacked-contract-proposal-plan.md).
Semantic authority: [reviewed revision 01](../fit-stacked-semantics-proposal-revision-01-2026-11-14/README.md)
and its preserved independent review. Historical DRAFT / NOT ADOPTED flags in
those packages remain unchanged. `input-preflight.json` records the verified
starting identities, including the revision and review manifests and the frozen
packet inputs.

## What is supplied

- `artifacts/record-schemas.profile-proposed.json`: an exact profile-only schema
  copy with closed proposed definitions, types, bounds, nullability and structural
  conditions. Its schema ID is
  `urn:hpfracc:a2:fit-stacked:mixed-mode:records:v2-proposed`.
- `artifacts/record-schemas.profile-proposed.patch.json`: deterministic RFC 6902
  object edits against the pinned v1 schema; array changes are atomic replacements.
  This patch is an artifact for a versioned copy, not an instruction to edit v1.
- [predicates.md](predicates.md): mandatory P01–P20, including semantic conditions
  not expressible by JSON Schema alone. These are part of the proposed contract,
  not a shipped validator or a claim of execution authentication.
- `artifacts/protocol.registry-proposed.json` and its `.patch.json`: explicit
  target-profile dispatch, preserving the immutable default v1 authority for
  unrelated cases. The registry ID is not substituted into unrelated producers.
- `artifacts/fixtures.profile-overlay.json`: source-bound metadata overlay on
  `/cases/78`, retaining the original scientific case and all existing inventories.
  It declares both modes and the base observation/slot summary identities; it is
  not an input bundle or worker observation.
- `artifacts/clause-changes.proposed.json` and the three `.md.proposed.patch`
  files: exact profile addenda for the human protocol, schema-control contract
  and packet notes. The machine/schema/fixture links are explicit. Old
  schema-control witnesses are preserved; no complete v2 witness is invented.
- [ACCEPTANCE-PLAN.md](ACCEPTANCE-PLAN.md): later semantic, identity, lifecycle,
  invalid/interrupted-state and complete-export gates. These tests have not been
  executed by this proposal preparation.
- [OPEN-DECISIONS.md](OPEN-DECISIONS.md): precise unresolved compatibility and
  operational-evidence boundaries. In particular, this is not an assertion that
  the proposed formats close every admitted malformed-return/inventory state.

## Field definitions and locations

The JSON artifact is the exact structural definition. The following is a reading
map, not a substitute for its constraints or P01–P20. All new objects are closed;
canonical genuine types, duplicate-key refusal, finite JSON and existing parse
limits remain mandatory beyond schema syntax.

| Definition / location | Proposed fields and bounds | Required / conditional meaning |
| --- | --- | --- |
| `profile_context`, required in input bundle, index and result | Constant contract/case IDs; `inventory_state`; reasons <=32; occurrence array 0..32. Each occurrence has canonical ID, integer index 0..31 and exactly eager/JIT inventory entries. | Typed identities when faithfully representable. Raw-only globally invalid identity/syntax branch has no fabricated typed occurrences. Context is immutable and copied exactly. |
| `profile_mode_inventory` | `mode`; canonical `base_observation_id`; unique base evidence-slot IDs, each <=64 ASCII bytes, list <=2,048. | Exactly two ordered modes per occurrence. For the valid frozen profile, the subsequence contains 14 IDs per occurrence/mode; shared dependencies remain separate. |
| `assessment.mode_assessments` | Exactly eager/JIT entries; status Q/R/I/U; conditional Boolean/null qualification; reasons; evidence slot IDs; nullable input-candidate index and nullable observation reference. | Required for each typed aggregate assessment. Q/R require a same-mode observation reference; I requires an authenticated input/observation basis; U cannot invent one. |
| `assessment.status` | Existing four statuses plus `known_mode_disagreement`; `qualifies=null` for D and U. | P05 recomputes the pair relation. D is known disagreement, not uncertainty. Existing inline slots remain and are not removed to reduce evidence cost. |
| `profile_observation_ref` | `observation_id`, exact stored `bytes` from 1 through the existing evidence ceiling, SHA-256. | Resolves to the existing observation route and the same case/occurrence/mode/base invocation. Bounds are not transaction-feasibility guarantees. |
| `observation.retained_fit_evidence` | Required nullable object; rhos/coefficients each raw-array-or-null, at least one present if non-null. | Narrow new carrier for actually captured fit data that cannot lawfully populate an ordinary slot. Reuses rank <=2, dimensions <=1,024 and <=4,096 raw bytes per array. P06 prohibits normal-payload duplication and restricts it to base candidate observations. OC-01 remains open beyond this envelope. |
| `result.mode_decisions` / `failure_index.mode_decisions` | Exactly eager/JIT decisions with base status, selected ID/null and reasons. | Typed branch requires the pair; raw-only invalid-canonical branch requires null. No-supplied mode decisions require attributed `gate_contradiction`; U never implies no qualifier. |
| `failure_index.mode_assessments` | Nullable array 0..32 of compact aggregate assessments with the same mode entries, but without legacy inline slot payloads. | Required typed occurrence order and identity; null only in raw-only invalid-canonical branch. Original index slot/check dispositions remain. |
| `process.selected_stage_history` | Required closed state/basis, source/time proof fields, nullable permit/entry/coverage facts, nullable working-observation reference, reasons. | `never_entered`, `entered` or `unverified`; exact conditional fields in schema and P11. Unverified evidence does not become false event data. This is a proposed observation field, not an implemented supervisor. |
| `result.process_ref` | Fixed path `records/process.json`, exact bytes/hash. | Terminal result follows that immutable final process; final index embeds the same body. No per-mode result or extra index generation is introduced. |

The new reason `mode_disagreement` is appended without changing prior relative
reason order. Existing 32-entry lists, source/slot bounds, raw/exact envelopes,
input/index reservations and overall live/cumulative limits are unchanged.
Reason ownership, causality, `none` exclusivity and capacity are treated separately;
see P08 and OC-02. String/reference limits are explicit but do not establish
whole-record parse or request-resource sufficiency.

## State coverage and honest limits

| State | Proposed representation / predicate | Limit or later gate |
| --- | --- | --- |
| Valid initial profile | Immutable context; all typed mode base summaries U/null/not_evaluated, no observed-fit references; indeterminate mode decisions. | No zero-filled fit arrays or guessed winner. |
| Agreeing known modes | Q/Q, R/R and I/I aggregate without losing each mode's facts; compute independent mode minima. | Base mathematical facts are not a working-comparison or derivative pass. |
| Known D, including unchanged winner | D/null plus per-mode facts; request indeterminate and known stop. | Conservative approved policy, not a theorem that the common winner is unknowable. |
| D plus U | Both remain represented; unfinished base remains unknown. | Proved non-entry plus semantic prohibition controls unused descendants; entered/unverified history cannot be erased. |
| One mode no qualifier, other selected or unknown | Retain known no-supplied mode decision and its attributed gate contradiction under overall D/U precedence. | Unknown mode is never assigned no-supplied. |
| Known I from malformed actual per-mode fit | Retain actual permitted bytes in ordinary slots or the new bounded observation carrier, with actual provenance. | Slot IDs alone are insufficient for wrong-shaped returns. OC-01 covers remaining raw/metadata/inventory closure. |
| Missing/corrupt provenance | U, true unavailable reasons and retained known secondary causes. | A self-consistent descriptor/body does not authenticate a producer. |
| Typed identities with candidate-local invalid fields | Preserve raw capture and typed occurrence identities; apply candidate ownership/provenance rules. | No raw-only/global-invalid shortcut; conditional inventory closure outside the fixed case is expressly held under OC-01. |
| Globally unparseable/malformed identity | Full admitted raw capture, null canonical request, explicit raw-only invalid branch, null mode summaries, no numeric work. | No normalization, fabricated IDs or false empty-list selection; oversize/unadmitted data keeps the old bounded-failure path. |
| Interrupted before/after selected work | Preserve actual known facts, pending base work, retained derivative evidence and process/history state. | No live-byte/history equivalence claim; late failure does not erase earlier evidence. |

This table specifies proposed field/disposition handling, not proof that a complete
linked transaction exists for every branch. The specific closure limits are
application holds, not hidden success assumptions or runtime fallback policies.

## Evidence-carrier design finding

A returned descriptor with actual shape `[P,1]` cannot honestly occupy an expected
`[P]` complete slot, be called a proper time prefix, or carry bytes in a
payload-free inapplicable slot. The initially immutable candidate specifications
have null future arrays, and a producer-binding descriptor does not store its
payload. A bounded carrier in an existing observation therefore makes an otherwise
missing location explicit without adding a route or changing expected shapes.

This is a **proposed representation mechanism**, not an observed fitter failure.
It remains limited to the frozen raw-array envelope and is not a universal
malformed-return export design. Source/provenance checks and applicability are
mandatory; the advisory that helped identify this issue was author-side read-only
analysis, not either requested independent review.

## Migration and synchronized changes

1. Leave all current packet files, old schema IDs, manifests, fixtures, review
   verdicts and missing production arrays byte-identical.
2. After further owner approval, create a new versioned amendment package containing
   the schema, registry, fixture metadata overlay, exact clause copies and P01–P20.
   A new manifest binds that package and the immutable baseline manifest.
3. Register only the target case with the new policy/schema digest. Unregistered
   cases retain their original v1 policy, schema and scientific semantics; the
   registry's version ID is not their producer policy ID. Historical target-case
   v1 evidence stays historical, not silently converted into v2 acceptance.
4. Enforce registration from trusted admission context, not from an untrusted
   result's claimed policy. Missing v2 fields cannot trigger fallback validation.
5. Resolve the explicit holds, perform independently reviewed application/complete-
   export gates under separate authorization, then seek permission for the
   subsequent resource ledger. This package is not that authorization.

The exact proposed clause additions refer to the versioned predicates rather
than duplicating subtly different rules in each file. The baseline human and
machine decision clauses remain the default authority for unrelated cases.

Path resolution is explicit: the inherited top-level `packet_refs` in the
registry copy belong to the immutable **baseline packet directory** identified
by `baseline_protocol.packet_manifest_sha256`; they are not resolved beside the
new registry file. A profile registration's `schema_path` is relative to that
registry's `artifacts/` directory, and its `predicates_path` is relative to the
same directory. The amendment manifest binds the fixture overlay, clause patch
artifacts and other profile documents. Resolve every referenced authority by its
verified manifest/digest and declared base; do not discover an unrelated file by
basename or downgrade to whichever validator happens to be present.

## Actual preparation checks and provenance

`checks/build-01/` records generation of the schema copy/patch from copied pinned
inputs. `checks/supplements-01/` records protocol/inventory/clause generation from
a fresh copied repository layout, with a verified replay archive. No generator
writes a frozen input; output creation is exclusive.

`checks/fragments-01/` records the actual auxiliary-interpreter/schema-engine
check: patches reconstruct their proposed copies, local references resolve,
routing/caps/raw/exact envelopes and scientific inventories are unchanged, and
future fit arrays remain null. It exercises **33 schema fragments**, including
**21 expected structural rejections** and **eight explicitly documented semantic
boundary examples**. A schema-valid false byte-length relationship or a D summary
with agreeing modes is deliberately not called semantically valid. These checks
are neither a complete request export nor an implemented semantic validator.

The check uses the existing auxiliary `jsonschema` installation recorded with its
interpreter/version; no dependency was installed or added to HPFRACC. Preparation
helpers run through the frozen project runner. Source-formatting failures and
AST-preserving literal wrapping are retained separately; earlier executions are
not relabeled as executions of later formatted source. Fresh scoped/whole-tree
QA and portable readbacks are reported by their own receipts, not inferred here.

## Requested reviews

- **Semantic review:** fidelity to the approved Q/R/I/U/D policy, independent mode
  decisions, tau=1 attribution, initial/global-error precedence and SEM-01 history
  rules; no new numerical criterion or hidden stage-entry assumption.
- **Schema/routing review:** closed conditional definitions, same-mode evidence
  and invalid raw identity links, carrier/slot separation, process/result/index
  DAG, unchanged routes, and the explicit uncovered states. Assess the proposed
  raw-only and observer mechanisms as design choices, not already-applied rules.

Reviews belong in this package's own `review/` directory. Any remaining decision
must return to the owner before application; no open-ended correction loop,
complete exporter, numerical work, cap change, resource accounting, protocol
freeze, A2 acceptance, staging, commit or push is authorized.
