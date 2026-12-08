# Proposed profile predicates P01–P20

**PROPOSED / NOT APPLIED.** These predicates accompany the profile-only schema
copy, not the frozen v1 packet. They apply only to `FIT-stacked-tau1-f32-GL` after
a separately approved migration. All original finite mathematics, FD policies,
raw/exact array envelopes, caps, ownership checks and routing remain in force
unless an explicitly named profile amendment below changes a record definition.
Schema validity alone is never a predicate or execution-authentication pass.

## P01 — Version selection and no fallback

The trusted admission context selects the named case, the new profile policy
`a2-fit-stacked-mixed-mode-v2-proposed`, its schema digest and the immutable
baseline packet digest before reading a result. A record's self-declared case or
policy cannot select a weaker validator. Once a future profile amendment is
applied, a legacy-shaped target-profile record must not be retried under v1.
Unrelated profiles continue to select their unchanged v1 schema/policy. This is
parallel profile versioning, not a global reinterpretation of historical records.

All `case_id` and canonical `request_id` fields in the proposed profile schema
identify the trusted target case; producer `policy_id` fields identify the new
profile policy. A malformed source token is retained in raw capture, never
normalized into these identifiers. A bounded failure receipt can retain null
request ID under the existing unadmitted-envelope rule. Digests identify the
exact baseline, amendment and actual source bytes; no placeholder digest is
execution evidence.

## P02 — Admission context and invalid-canonical ownership

`input_bundle.profile_context` is immutable and copied exactly into result and
all index generations. Its `occurrences` array is the admitted supplied order,
with contiguous genuine integer indices and unchanged canonical IDs. Duplicate
valid IDs stay duplicate and trigger the existing global invalidity rule; mode
summaries do not create extra candidate occurrences.

Use `inventory_state=typed_occurrences` whenever occurrence identities can be
unambiguously and canonically captured, even if `request=null` because a
candidate-local field or another request field cannot be represented by the
canonical request schema. Candidate-local invalidity does not alone justify a
raw-only request or global invalidity. Preserve the complete bounded received
bytes and actual owner-specific failure reasons.

Use `raw_only` only when a demonstrated global syntax/canonical-identity failure
prevents a faithful typed occurrence inventory: for example an unparseable
request, ambiguous duplicate JSON keys, or an actual malformed candidate-ID
token. Preserve the entire admitted raw capture and its actual digest, with
`request=null`. Empty typed occurrence/slot/comparison/binding inventories in
this branch mean **unrepresentable before numerical work**, not an empty valid
candidate set or an exhaustive no-qualifier result. No numeric work is permitted.
The initial/final index and optional result are `invalid_request`; mode
summaries/decisions are null, not invented Q/R/I/U rows. A known `invalid_type`
reason and all other established global reasons are retained.

A syntactically valid empty candidate list is a separate global error. If its
identity inventory is representable, use typed empty occurrences, preserve the
shared inventory that is actually derivable, and mark mode decisions
indeterminate with `empty_candidates`. Do not infer a gate contradiction from
vacuously quantifying an invalid empty list. Global invalidity and unsupported
requests preempt base-decision computation, not evidence preservation.

The raw-only exception changes this profile's `input_bundle.required_slots`
minimum only under the explicitly guarded branch. Unadmitted/oversize captures
still use the existing bounded-failure path and its retained-prefix semantics;
there is no promise of full capture or full typed inventory beyond admission.

## P03 — Exact mode inventory and summary cardinality

For each typed occurrence, `profile_context.occurrences[i].modes` is exactly
`[eager,jit]`. Its base observation IDs are respectively `eager-{i}-base` and
`jit-{i}-base`. No duplicate, missing, extra or renamed mode is permitted.

`base_evidence_slot_ids` is exactly the original profile preinventory subsequence
for that occurrence/mode containing raw `input`, `alpha`, `dt`, `rhos`,
`coefficients`, and the nine declared `per_base_candidate_exact_slots`. Order is
preinventory order; the set must not be guessed from present files. Shared exact
w/g/v/D dependencies remain separately inventoried shared slots. All original
954 quantity, 89 comparison and 84 fit-check identities remain; this amendment
adds summary inventory, not replacement numeric evidence or deleted obligations.

Every typed index has exactly one compact aggregate summary per occurrence in
supplied order. Each result has the corresponding full assessment with its
legacy inline slots retained. Their mode entries use exactly the declared base
subsequence, including references to pending/inapplicable dispositions. A
reference need not imply an emitted payload file when the disposition is
unavailable; it must resolve unambiguously to the preinventory/index row.

## P04 — Mode facts and evidence links

Each mode entry's candidate ID/index are inherited from its aggregate assessment.
Its `evidence_input_candidate`, when non-null, equals that index and identifies
the actual supplied candidate in the immutable input bundle or its authenticated,
unambiguous raw capture. It does not name another candidate or a later replay fit.

`evidence_observation`, when non-null, resolves only to
`records/observation-{observation_id}.json`, with its exact stored byte length and
SHA-256. Case, request/input, candidate ID/index, mode, base branch, source,
configuration, run/process/launch identity and producer-binding links must agree.
The ID must be the preinventoried base observation for this occurrence/mode.
Length/hash cover the actual stored record bytes; producer-binding hashes retain
the separate frozen canonical-payload recipe.

For Q/R, the actual same-mode raw fit/input/alpha/dt must be authenticated and
eligible, all required exact mathematical base evidence including every B row
must be complete and independently recomputable, and the referenced observation
must bind that mode's actual invocation. Borrowing eager arrays for JIT, swapping
occurrences, or replacing actual fit auxiliaries by a replay fit is forbidden.
Known mathematical base facts do not certify missing forward comparisons or
selected AD/FD observations. Those remain independent request-completion gates.

For I, at least one input-candidate/observation reference must supply fully
characterized, authenticated ineligibility and required producer provenance.
Reference presence or a declared reason alone cannot establish I. For U, retain
whatever genuine evidence exists, all unavailable causes, and any independently
observed incompatibilities; no missing binding, descriptor or array is invented.

## P05 — Q/R/I/U and aggregate D

Per mode: Q means eligible and every exact B component <= tau; R means eligible,
complete mathematical assessment and at least one B component > tau; I means
fully authenticated known ineligibility; U means unavailable/incomplete required
base assessment. Q/R have true/false qualifications and `reasons=[none]`; I has
false and its actual ineligibility reasons; U has null and actual unavailable
reasons, retaining known secondary causes. This does not turn bound rejection
into a claim that actual output error exceeds tau.

Recompute the aggregate from both mode statuses using the unchanged reviewed
candidate-pair table: any U yields U/null; equal known states yield that
state/Boolean; distinct known states yield `known_mode_disagreement`/null.
D is known disagreement, not unknown evidence. R/I is D even though both
qualification flags are false. I/I may retain different mode reasons. Q/Q does
not require equal raw fits, epsilon or outputs across modes.

## P06 — Retained fit evidence: narrowly bounded new carrier

Ordinary complete/partial/inapplicable slot semantics are unchanged. In
particular, an actual `[P,1]` fit is not a successful expected `[P]` slot, and an
inapplicable slot cannot carry raw payloads. A binding descriptor is not the raw
payload it hashes.

The new nullable `observation.retained_fit_evidence` carries only actual captured
rhos/coefficients that cannot lawfully be retained in ordinary populated fit
slots, because of their wrong shape or missing/corrupt producer authentication.
Each present array must itself satisfy the unchanged raw-array transport
schema and actual byte-count/layout/hash relationships. At least one array must
be present when the object is non-null. Do not duplicate a normal populated slot
payload or fill missing data with zeros. Full-history observations and non-base
AD/FD observations must use null for this field in this bounded proposal.

For a retained array, keep the original preinventoried slot ID and expected
shape. Its ordinary slot remains inapplicable with the actual known-ineligible
reason, or unavailable with the actual missing/corrupt-evidence reason, with null
payload/binding/artifact/completed-shape as required. Its actual shape lives in
the retained raw descriptor; never change the expected shape to hide a defect.

When an authentic producer binding exists, its returned fit descriptor for that
slot ID resolves to the matching retained array in this same base observation
instead of a populated slot. The descriptor's actual shape/dtype/length/hash
must match the retained bytes, and all source/configuration/mode/occurrence
relations remain mandatory. This is the named exception to the ordinary
returned-descriptor-to-populated-slot crosslink, not to the shape rule itself.

A base observation can be a complete **eligibility capture** with known-I
reasons when all applicable capture/provenance evidence is present and the
operator/objective/derivative quantities are explicitly inapplicable due to the
bad fit. `complete` does not claim that an ineligible fit was numerically applied.
If producer authentication is missing/corrupt, observation and mode assessment
remain unknown even if retained bytes show an incompatibility; actual bytes
alone do not authenticate their producer. Keep genuine available capture context,
not a fabricated binding.

This carrier does not solve arbitrary malformed metadata, rank above the frozen
transport rank, or inconsistent claimed raw descriptors. OC-01 explicitly blocks
claiming complete known-I coverage for those states. Neither coerced repair nor
relabeling a fully known invalid fit as U solely because an exporter lacks a
carrier is authorized.

## P07 — Independent mode decisions and gates

For a supported, valid request with typed occurrences, a mode containing any U
has an indeterminate base decision and null selected ID. Otherwise select the
minimum `(pole_count, stable_id)` among that mode's Q entries; if none are Q,
retain a known no-supplied decision. Global invalidity/unsupported preemption
must be checked first; absence of typed rows is not completed assessment.

For this tau=1 profile, a mode's `gate_contradiction` is established iff its
supplied base assessments are exhaustively known and none qualifies. It is
retained in that mode's decision reasons and in request stop reasons even when
the other mode selects or is unknown. U is never evidence of no qualifier. Both
modes can carry the same code with distinct attribution; the request code is
deduplicated without losing that attribution. Mode decisions summarize base
mathematics, not permission to run derivatives or claim diagnostic acceptance.

## P08 — Reason ownership, ordering and capacity

Retain each established reason at its owner: candidate/mode assessment, per-mode
gate, comparison or request. A candidate-local I can coexist with selection of
another candidate; it is not automatically a request-level gate failure. D/U
aggregates retain their actual mode causes. Request stop reasons accumulate all
established causes relevant to that stop, including attributed gate failures,
independently of the precedence row choosing the overall status. Inapplicable
slot labels remain in their slot/check records rather than becoming invented
request failures. A successful request has no request-level failure reason;
known nonwinning I reasons remain preserved in its assessments/mode summaries.

`none` is exclusive. Lists are duplicate-free. Use the existing reason-enum
order, with the appended `mode_disagreement` last, except that actually causal
unavailable reasons precede secondary observable incompatibilities. If multiple
unavailable reasons apply, order them by their existing enum order, then order
the remaining reasons likewise. Do not infer causality from a code's presence
alone; validate it against the unavailable obligations and captured evidence.

The existing 32-entry list bound is unchanged. OC-02 requires closing the
possible applicable combinations before application; this proposal supplies no
truncation rule, arbitrary selection of reasons or cap increase.

## P09 — Request disposition and stage permission

Preserve global invalidity, unsupported-reference and exhaustive-assessment
precedence. Unknown required request/base evidence yields indeterminate. Any D
also yields indeterminate with null selected ID and prohibits the selected stage,
including a nonwinner D when winners agree. Keep both facts/reasons when D and U
coexist. Different purported winners with identical known mode vectors are a
record inconsistency, not another allowed ranking policy.

Any established per-mode no-qualifier tau=1 contradiction yields an overall
indeterminate gate stop while retaining each known mathematical mode decision.
Other required base/working comparison failures likewise stop the request with
their actual reasons. Before selected working evidence is complete there is no
terminal selected-result claim. Permit stage entry only after the agreed base
winner and every applicable base gate pass; do not depend on a terminal selected
status that itself requires the working evidence. Successful selected status
still requires all unchanged completion gates. It does not mean A2 acceptance.

## P10 — Initial and interrupted summaries

Before arithmetic, typed index summaries have exactly the preinventoried
occurrences/modes, U/null with `not_evaluated`, null observation references and
no invented input-evidence references. Their evidence-slot IDs identify the
pending dispositions, not completed files. Both mode decisions are indeterminate
with null IDs and `not_evaluated`. This includes typed empty inventories belonging
to an invalid request: global invalidity prevents a false no-supplied result.

At interruption, preserve each authenticated completed mode fact and actual
available evidence; missing required base remainders stay U with their actual
causes. A known D or per-mode gate failure survives alongside another U. Do not
collapse an early-base failure and a late derivative failure into identical
history or remove already committed observations. Compact index summaries are
recomputed, not inferred solely from the overall status.

## P11 — Stage history: an evidence proposal, not observed execution

The new `process.selected_stage_history` is a truthful observation of the joint
selected working/AD/FD stage for this request, not a claim that a schema field
controls a worker. The joint stage is entered if any of its eager/JIT invocations
has actually begun. A failed or unavailable history cannot be called non-entry.

Allowed bases for `never_entered` are:

- `not_launched`: existing process/launch state proves no worker launched;
- `barrier_held`: the launch barrier was never released through confirmed exit;
- `supervisor_observation`: the named actual supervisor/control source observed
  no permit and no entry through confirmed exit, with an actual observation time.

The source must be in the captured source/launch authority, not merely a supplied
hash. The observation time must be ordered consistently with confirmed exit and
known phase intervals. Missing source/observation coverage gives `unverified`,
not false booleans. A never-entered claim is contradicted by any authenticated
selected-stage invocation/observation. No elapsed zero or invented process data
stands in for an unavailable observation.

`entered` can be established by a genuine supervisor observation of entry or an
authenticated same-request selected-branch observation. The latter's descriptor,
mode, occurrence, branch, process and source links must verify; base observations
and another request's AD observation are insufficient. `entry_permitted=false`
with established entry is retained as a lifecycle violation, not relabeled
unused. `unverified` has null proof fields and actual unavailability reasons.

This is an explicitly proposed extension of an existing process body, not a new
artifact route, publication checkpoint or operational implementation. OC-03 keeps
actual observer authority/enforcement and negative-event proof as a later gate.

## P12 — SEM-01 obligation precedence

Always retain unfinished base obligations as unknown/not_evaluated. For selected
working descendants: preserve actual entered-stage evidence and mark required
missing remainders unavailable; preserve unverified history as unavailable. Only
proved non-entry plus an established applicable semantic base-gate prohibition
permits `not_applicable/stage_not_used`, even if another base obligation is U.
Known D, an established per-mode tau=1 contradiction or another known failing
required base gate can supply that prohibition. An indeterminate result, missing
base evidence, resource exhaustion or termination alone cannot supply it.

After valid agreed selection, genuinely nonselected branches remain
`not_applicable/unselected_candidate`. Published partial prefixes are terminal
and cannot be upgraded or overwritten. A late stop does not retroactively erase
base facts or selected-stage observations. If base authenticity is later
invalidated, retain the old bytes and explain invalidation; do not falsely keep
the current summary known.

## P13 — Snapshot and final-process linkage

Initial and interrupted indexes retain their actual process snapshot, including
unverified stage history where no observation establishes more. Do not populate
future final-process facts during preflight.

For this proposed profile, a terminal `result.json`, if emitted, follows the
immutable final process record and references its exact stored bytes through
`process_ref`. This fills an ordering detail previously unspecified for this
new profile; it adds no index generation or per-mode result route. The final
index embeds that same process body, while its mode summaries/decisions agree
with the terminal result where both are present. Earlier index generations are
historical snapshots, not required to equal later completed facts.

Producer bindings still precede dependent observation bodies and do not hash a
future final process. Process publication precedes the final index; the later
supervisor-export receipt and external manifest keep their existing acyclic
relationships. A selected result is not proof that later metadata delivery
succeeded. The full lifecycle must be tested separately before a complete-export
claim; no exception to immutable evidence or charged temporary files is granted.

## P14 — Failure-index and result equality

For typed inventories, result assessment identity/order and compact final-index
identity/order match the immutable occurrence inventory. Dropping only the
legacy inline `slots` from each result assessment yields its compact index
assessment exactly. Mode decisions are identical at that terminal snapshot.
Every referenced slot/observation/binding resolves through permitted routes and
verified byte identities; an ID-consistent string without the record is unknown,
not evidence. Raw-only results/indexes follow the explicit null/empty branch.

## P15 — Source and quantity-specific cache guards

The original producer/input/alpha/dt/configuration/raw-array authentication,
float32 working-precision assertions and exact shape checks remain mandatory.
Reference reuse is quantity-specific and requires equality of all actual
dependencies. Input perturbations keep the fit; order perturbations refit at each
order and recompute scaling. Retain actual auxiliaries for every invocation and
all declared FD steps. Neither equal configured poles, a common winner, new
summaries nor an observation digest licenses cross-mode arithmetic/evidence reuse.

## P16 — Routing and invalid tokens

The artifact routing map is byte-for-byte unchanged. New summaries/carriers are
nested data, not new standalone record types. The single result, one occurrence
route, existing observations, process, bindings, index and bounded-failure routes
remain. Enforce path-to-ID equality in addition to lexical safety, containment,
no-follow ownership checks and immutable publication. A raw invalid ID remains
raw; it is neither a filename nor a sanitized canonical candidate ID.

## P17 — Completeness and stop reasons are not numerical replacements

All existing intermediate exact rows, working comparisons, fit checks, candidate-
free full-reference records and declared selected-branch evidence remain required
when applicable. Missing observations stay missing. Schema-fragment examples do
not establish eligibility, a fit outcome, numerical reachability, stage history,
reference arithmetic or a complete run. Current production fit arrays stay null.

## P18 — Bounds and admission unchanged

Reuse the frozen ID/string/raw-array/exact-array/transport/candidate/slot bounds.
Observation/process references are bounded by the existing per-request evidence
ceiling, not promised to fit a transaction. Every added nested field/reference,
inline carrier, index copy and actual record is charged by the later complete
ledger. The fixed input/index reservations, parse bounds and live/cumulative
limits remain unchanged. No cap-sizing, byte-sufficiency or memory claim is made.
A representation that cannot preserve required evidence is not made compliant by
silently omitting it or choosing a friendlier failure label.

## P19 — Other profiles and historical evidence

Do not rewrite old protocol IDs, manifests, arrays, dispositions or review
verdicts. The future profile supplement inherits immutable baseline scientific
inputs and adds only the named policy/metadata amendments. Existing v1 fixtures
and controls continue to validate under their original authority; their bytes
are not silently migrated to this profile schema. Adoption/application needs its
own manifest, owner decision and complete acceptance gates.

## P20 — Fail-closed proposal boundary

All open decisions in OPEN-DECISIONS.md are explicit application blockers, not
runtime fallbacks or permission to broaden scope. Independent semantic and
schema/routing reviews must distinguish a coherent proposed definition from
proven complete representability. This preparation authorizes only limited
syntax/reference/fragment checks. It does not authorize applying these artifacts,
constructing a complete request export, implementing numerical workers, starting
resource accounting, changing caps, staging, committing or pushing.
