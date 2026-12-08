# Mixed-mode assessment semantics — revision 01

**DRAFT / NOT ADOPTED. No frozen contract, schema, fixture, cap or implementation
is changed by this document.** Scope: `FIT-stacked-tau1-f32-GL` only. Applying a
clarification, generalizing it to other profiles, or starting the resource ledger
requires separate approval after independent review.

Revision 01 implements only the separately approved SEM-01, SEM-02 and DOC-01
draft corrections and their necessary consistency updates. The
[correction authorization](../../../../developer/a2-fit-stacked-correction-01.md)
approves drafting/review, not adoption. The
[original proposal](../fit-stacked-semantics-proposal-2026-11-14/README.md), its
review and failed/qualified evidence remain unchanged. The candidate-pair table
is copied byte-for-byte; the other policy choices are retained. Further
substantive review failure returns to the owner; no automatic second cycle.

Drafting scope: [initial drafting plan](../../../../developer/a2-fit-stacked-followup-plan.md),
stream B. The original reviewer verdict reports substantive checks but incomplete
final closeout. This proposal does not assume or verify the separately authorized
reviewer resumption; that stream's new results must be read back independently.

## 1. Decision requested and recommendation

Recommend **explicit per-mode base facts plus a known-disagreement stop**, not a
Boolean reduction that silently means “either mode” or “both modes.”

- Preserve each mode's candidate status, qualification, reasons and evidence
  references, and each mode's independently ranked base decision.
- Add a distinct aggregate `known_mode_disagreement` with `qualifies=null`.
  Null here means **no agreed mode-independent Boolean**, not missing evidence.
- Any known candidate-status disagreement blocks entry to the selected AD/FD
  stage, including disagreement on a nonwinner when both winners agree.
- Report overall `indeterminate`, null `selected_id`, and the explicit new reason
  `mode_disagreement`; retain the known per-mode answers. Do not turn those
  answers into `unknown`.

This is a **proposed conservative workflow policy and representational change**,
not a theorem that selection is unknowable, and not an interpretation already
licensed by the current enums. It strengthens the explicit continuation gate:
matching winners alone would no longer be enough. It also covers different
eligibility/rejection classifications whose Boolean values are both false.
That stricter policy needs owner consent, not just a schema-valid encoding.

## 2. Existing authority and the precise gap

The following are unchanged inputs, not text this proposal edits:

| Authority | Existing requirement relevant here |
| --- | --- |
| [A2 protocol](../../../../developer/a2-compression-budget-protocol.md), section 4, lines 164–170 | Exact B <= tau at every time/feature defines qualification for an eligible fitted kernel; bound rejection is not an actual-error failure. |
| Same, section 5, lines 176–201 and 223–230 | Global invalidity/unsupported precedence; authenticated ineligibility differs from unavailable evidence; exhaustive assessment; configured-pole/ID ranking. |
| Same, section 6, lines 264–276 | This tau=1 profile requires a real qualifier in each mode; contradiction is preserve-and-stop; all intermediate evidence remains required. |
| Same, section 7, lines 305–342 | Per-invocation evidence and same-mode bindings; fixed-fit input derivatives, refitted order derivatives, all float32 FD steps; comparison failure stops. |
| `fixtures.json#/real_worker_inventory/base_candidates` | All supplied base candidates in both modes; selected ID/outcome agreement or stop. |
| `record-schemas.json#/$defs/assessment` and `#/$defs/result` | One occurrence-level status/qualification and one result route, but slots preserve mode-specific evidence. |
| Same, `#/x-canonical-parse-predicate/8` | Selected/no-supplied/unknown completeness and ranking conditions. |
| [Schema/control contract](../schema-control-contract.md), lines 41–74 | Missing provenance dominates local incompatibility; explicit statuses/reasons; unknown, partial and inapplicable evidence are not interchangeable. |

No cited clause explicitly chooses eager-only, JIT-only, conjunction, disjunction
or a known-disagreement aggregate. `gate_contradiction` alone does not define it.
The proposed text below is an addition/change to those rules, not a correction
of historical evidence or a claim that the existing schema is impossible.

## 3. Base facts: ownership, identity and meaning

For this profile, each supplied occurrence retains its original
`candidate_index` and stable ID. Do not duplicate an occurrence to represent a
mode or add mode to the configured-pole/ID ranking. The required modes remain
exactly eager and JIT; their raw fit/producer identities remain separate.

For each occurrence and mode, define the **base assessment** from that mode's
own authenticated configuration, raw fit, required exact reference/bound rows and
producer binding:

| Symbol | Mode status | Mode qualifies | Meaning |
| --- | --- | --- | --- |
| Q | `known_qualifying` | true | Eligible and every required exact bound component <= tau. |
| R | `known_rejected_by_bound` | false | Eligible, complete assessment, and at least one bound component > tau. |
| I | `known_ineligible` | false | Fully authenticated, fully characterized ineligibility; no fictitious bound is required. |
| U | `unknown` | null | Required base information is missing/corrupt/unsupported/incomplete, including a not-yet-performed assessment. |

`I` does not mean an eligible kernel failed its bound. Missing producer evidence
still gives U even if locally visible fields also establish incompatibility;
retain both reasons under the existing precedence. An unknown higher-ranked
candidate still blocks exhaustive selection. A global request failure preempts
candidate aggregation; it must not generate artificial completed Q/R/I states.

Later working-comparison/AD/FD failure does not retroactively erase or relabel a
completed, still-authenticated base assessment. It blocks the overall request
through its own required evidence/check disposition. Discovery that the base
bytes or provenance were corrupt is different: that base assessment becomes U
in the final summaries, while previously emitted immutable artifacts remain
preserved as invalidated evidence, not silently overwritten.

## 4. Proposed aggregate table

The following is the complete two-mode status table. Each cell is aggregate
status/qualification; underlying mode entries are always retained.

| Eager / JIT | Q | R | I | U |
| --- | --- | --- | --- | --- |
| Q | Q / true | D / null | D / null | U / null |
| R | D / null | R / false | D / null | U / null |
| I | D / null | D / null | I / false | U / null |
| U | U / null | U / null | U / null | U / null |

D is the proposed `known_mode_disagreement`; Q/R/I/U have the meanings above.
The companion `candidate-pair-table.json` is a declarative review table, **not
an implemented selector or an executed numerical case matrix**.

Important consequences:

- D is a completed **known** pair of conflicting classifications; it is not a
  qualifying or rejected aggregate and cannot participate in aggregate ranking.
- If one mode is U, use U for that occurrence without losing the other mode's
  known classification. A D on another occurrence remains D. A request can carry
  both unknown evidence and a separate known disagreement. For never-entered
  derivative descendants, an established stage-entry prohibition takes precedence
  over separate base U; this does not change the base U or the request's unknown
  reasons. The stage/obligation ordering in section 5 governs this distinction.
- I/I remains I even if its two ineligibility reasons differ. Q/Q need not have
  equal fit bytes, epsilon or B values; it means the classifications agree, not
  that the computed operators are identical. Existing working comparisons still
  apply. Cross-mode byte identity is not introduced as a requirement.
- This recommendation treats R/I as disagreement even though both mode
  qualification flags are false. Treating it as an ordinary rejected aggregate
  would erase the distinction between mathematical rejection and ineligibility.

Reasons remain ordered, duplicate-free and complete. Preserve `none` only when
it is the sole reason. For D, include the proposed `mode_disagreement` plus all
observable non-`none` mode reasons. For U, retain the causal unavailable reason
first as required by the frozen rule, then secondary reasons. In a request with
both U and D, neither reason is dropped. The new reason would be appended to the
existing reason enumeration so historical relative ordering is unchanged.

Reason accumulation is independent of which request-precedence row supplies the
overall status. Preserve every established, applicable per-mode gate failure,
including `gate_contradiction` for a fully assessed no-qualifier mode, under an
earlier D or U disposition. Attribute that failure to the same mode's
`mode_decisions` entry; deduplicate the code in request reasons without losing
its per-mode attribution. Do not attach that failure to the other mode or to an
individual candidate merely because it shares an overall request. The precise
per-mode failure predicate and combined cases follow in section 5.

## 5. Per-mode decisions, overall result and stage permission

First compute each mode's **base decision**, independently of aggregation:

- If any required occurrence in that mode is U, decision is `indeterminate` with
  null selected ID, even when a known lower-ranked qualifier exists.
- Otherwise, select that mode's minimum `(pole_count, stable_id)` among Q entries.
- If none are Q, retain `no_supplied_candidate_meets_bound`, null selected ID.
  This includes an all-ineligible list; it is not evidence that no fit can exist.

These decisions are diagnostic facts, not permission to run derivatives. The
aggregate table prevents silently replacing two mode minima by a minimum over
an intersection or union of their qualifier sets.

### Independent per-mode gate-failure accumulation (SEM-02)

For this tau=1 profile, a mode establishes its no-qualifier `gate_contradiction`
**iff all its supplied base assessments are known (Q/R/I) and none is Q**.
Equivalently, its exhaustive base decision is
`no_supplied_candidate_meets_bound`. Record that mathematical decision and
`gate_contradiction` in that mode's `mode_decisions.reasons`, and include the
same reason code in request reasons, regardless of the other mode's decision or
an earlier D/U request disposition. If both modes meet the predicate, both mode
entries retain the failure even though the request reason code occurs once.

A mode containing U does not establish a no-qualifier contradiction. Lack of a
known Q is not proof that no Q exists. A known Q alongside U can establish that
a qualifier exists, but U still blocks exhaustive selection; neither circumstance
permits a fictitious no-qualifier failure or entry past an unresolved base gate.
Keep the actual unavailable cause(s), not an invented generic no-qualifier cause.

First collect the applicable established facts/reasons; then choose the overall
status under the table below. A matching earlier row is not a reason to skip
facts established in another mode or obligation. Preserve other known comparison,
eligibility and integrity causes as well. Global request precedence and the
requirement that a fact's evidence remains valid are unchanged; this rule does
not manufacture a mode assessment for an invalid/unassessed request.

### Proposed request-level precedence

| Condition | Overall result | Entry to selected working/AD/FD stage |
| --- | --- | --- |
| Global syntax/type/tau/duplicate error | `invalid_request`, null ID; all observed reasons | Forbidden. Existing precedence unchanged. |
| Well-formed unsupported request | `indeterminate`, null ID; `unsupported_reference` | Forbidden. Existing precedence unchanged. |
| Required request/base evidence unavailable, any aggregate U, or resource/process failure | `indeterminate`, null ID; causal reasons, retaining any independent D and established per-mode gate failures | Forbidden before base completion; stop if failure occurs later. Descendant applicability follows the separate stage/obligation ordering below. |
| Any aggregate D, including same-winner/nonwinner disagreement | `indeterminate`, null ID; `mode_disagreement` and all other established causes, including attributed per-mode gate failures | Forbidden. Both mode decisions and all mode assessments remain recorded; known prohibition controls genuinely never-entered derivative descendants even with separate base U. |
| At least one fully assessed mode has no qualifier, whether the other mode selects, also has no qualifier, or is unknown | For this tau=1 profile: `indeterminate`, null ID; attributed `gate_contradiction`, accumulated also under earlier D/U rows | Forbidden. Preserve each established no-supplied mode decision; never infer one for an unknown mode. |
| Any other required base gate/comparison has a known failure | `indeterminate`, null ID; actual failure reason | Forbidden; keep known base qualification facts. |
| Agreed qualifying winner; every required base assessment and base gate passes; selected working stage not yet complete | No terminal selection claim yet: `indeterminate` if a result snapshot is required, with `not_evaluated`/actual incomplete reason | Permitted for that agreed configuration only, subject to unchanged resource/admission rules. |
| Working stage was entered and a required comparison fails or required evidence becomes unavailable | `indeterminate`, null ID; known failure and/or unavailable reasons | Stop. Retain already committed derivative evidence and base decisions. |
| Required base and selected working evidence/comparisons all satisfy the existing completion conditions | `selected`, agreed ID, no failure reason | Successful completion of this diagnostic case only; not broader A2 acceptance. |

The no-qualifier tau=1 row is an **explicit proposed change/clarification** to
request-level disposition: mathematical no-supplied decisions remain per-mode,
while the required positive fixture gate fails overall. It does not alter the
mathematical bound or authorize a new interpretation for tau=0 or other profiles.
A standalone no-supplied status remains meaningful in the unchanged wider
contract; this proposal does not revise those cases.

A differing pair of known winners necessarily entails differing candidate
qualification/classification somewhere when supplied identities and ranking are
unchanged. It therefore hits D. If purported winners differ while every mode
assessment agrees, that is an internally inconsistent record, not another
legitimate branch or a reason to invent tie-breaking.

**Avoid a circular gate:** permission to enter the working stage depends on the
completed base facts/checks, not on an overall `selected` result that itself
requires the selected working evidence. The overall field describes the result
at its existing serialization boundary, not successful future index/receipt
writes. This proposal adds no publication checkpoint, mutable-result rule,
execution receipt, counter observation or artifact-delivery guarantee.

### Conditional evidence after a stop

Retain every supplied occurrence, base assessment and base comparison required
by exhaustive evaluation. Discovering D does not permit first-success or
first-disagreement truncation of the remaining base inventory. Subject to the
unchanged caps/watchdog, finish remaining required base assessments; a subsequent
resource failure adds unknowns and its reasons rather than erasing D.

Apply the following **stage/obligation precedence**, not the overall request
status alone (SEM-01):

1. **Base obligations stay base obligations.** Every unfinished required base
   assessment/slot/check remains unknown/not_evaluated with its actual cause,
   even when D or a known per-mode gate failure independently prohibits the
   derivative stage. Do not excuse base evidence as `stage_not_used`.
2. **Actual history cannot be erased.** If the derivative stage was entered,
   retain its completed/partial observations and failed checks; mark missing
   required remainders unavailable. Do not relabel that stage or its required
   unfinished work unused. If entry occurred despite a prohibition, preserve
   that lifecycle violation rather than disguising it as non-entry. An unknown
   entry history likewise cannot be treated as proved non-entry merely because
   no payload was found.
3. **Proved non-entry plus an established applicable base-gate prohibition:**
   genuinely never-entered derivative descendants are
   `not_applicable/stage_not_used`, even if a different base obligation is U.
   A known D, a known per-mode tau=1 gate contradiction, or another established
   failing required base gate is sufficient. Unfinished base evidence and all
   its reasons stay unknown. These are two different sets of obligations, not
   competing descriptions of the same slot.
4. **No such proved prohibition:** unresolved selection/eligibility caused only
   by unavailable base evidence leaves pending derivative obligations
   unknown/not_evaluated; absence of authorization so far is not proof that the
   stage is semantically inapplicable. Do not infer step 3 merely from
   `indeterminate`, an unavailable observation, resource exhaustion or process
   termination. Those retain the existing incomplete-evidence/failure rules.
   After a valid agreed selection, genuinely nonselected branches still use
   `not_applicable/unselected_candidate` as before.

Thus a proved semantic prohibition determines applicability of a genuinely
never-entered derivative stage before separate base U is considered for those
*descendants*. It never determines completeness of the base evidence itself.
For eager R,Q,U versus JIT Q,Q,R, aggregates remain D,Q,U: derivative entry is
prohibited and proved-never-entered derivative descendants are
`not_applicable/stage_not_used`; eager's third base assessment and its missing
base obligations remain U/unavailable. Request reasons retain both the actual
unavailable cause and `mode_disagreement`. Neither mode establishes a no-qualifier
contradiction in this example.

Published partial prefixes remain terminal; no replacement or upgrade is
introduced. No new observation, lifecycle receipt, checkpoint or resource-limit
claim is supplied by these proposed applicability rules.

## 6. Proposed representation changes — none applied

The recommendation requires a new versioned contract/packet if later approved.
It is not compatible merely by writing a new reason into the frozen schema.
The prospective changes are:

1. **Assessment definition:** add aggregate enum `known_mode_disagreement`; add
   a required `mode_assessments` array for this profile with exactly one eager and
   one JIT entry in that order. Each entry has `mode`, `status`, `qualifies`,
   `reasons` and `evidence_slot_ids`. Its occurrence ID/index are inherited from
   the containing assessment; entries do not create new candidates.
2. **Mode evidence linkage:** `evidence_slot_ids` must resolve, without changing
   ID/shape/mode, to the retained same-mode raw fit/scalars/input, complete exact
   rows or known-ineligibility evidence and their existing producer bindings.
   References are not substitutes for required payloads or intermediate rows.
   Unknown and ineligible entries retain observed evidence, with absent payloads
   represented by the existing typed dispositions. Inline legacy `slots` remain;
   this proposal does not remove their copy obligations to save bytes.
3. **Result definition:** add `mode_decisions`, exactly eager and JIT entries,
   each containing `mode`, base-decision `status`, `selected_id`, and `reasons`.
   These are recomputable summaries, not an unexported authority or new ranking.
   A fully assessed no-qualifier mode keeps `gate_contradiction` in its own
   `reasons`; the request accumulates the code without losing mode attribution,
   including under D/U precedence. Unknown modes get their actual unavailable
   reasons, not an inferred no-qualifier failure. No new overall-result status
   is proposed: D uses `indeterminate` plus the new explicit reason and known
   aggregate status.
4. **Failure-index/preinventory coverage:** preserve the same typed mode
   assessment/decision summaries in the index, including unknown initial and
   interrupted states. Preserve SEM-01's separation of unfinished base evidence
   from genuinely never-entered, prohibited derivative descendants, and SEM-02's
   independently accumulated, mode-attributed gate failures. Declare required
   modes/summary identities before work in the profile's inventory contract;
   no late uncharged metadata is assumed.
   An invalid canonical request continues to use its existing bounded raw-capture
   path rather than fabricated valid mode assessments.
5. **Reason definitions and semantic predicates:** add `mode_disagreement` to
   the affected closed reason definitions; enforce the aggregate table, mode
   uniqueness, eligibility/qualification distinction, per-mode ranking, request
   precedence and stop/continuation rules, including stage/obligation precedence
   and independent per-mode failure accumulation. A known failed comparison and
   unknown comparison must remain distinguishable even when both stop the request.
6. **Routing:** retain the existing single `result.json`, index and slot/binding
   routes. No per-mode result files, side channels, duplicate candidate routes or
   new producer attribution are proposed.
7. **Normative synchronization and tests:** revise A2 protocol sections 5–8,
   `protocol.json` decision/completeness rules, schema canonical/disposition
   predicates, `packet-notes.md`, schema/control contract and this profile's
   relevant fixture expectation/inventory language together. Add reviewed static
   controls and update a new packet manifest/version; preserve all old bytes.
   A later schema design must spell out the conditional required fields for this
   profile without silently changing unrelated profiles.

Exact JSON Schema patches, array/string limits for these new summaries, exporter
code, admission templates and resulting byte/node costs are **not supplied or
approved here**. Their complete closure is a separate gate before implementation
or freeze. More explicit metadata may worsen the existing resource obstruction;
no claim of fitting present caps or justification for raising them follows.

## 7. Alternatives and consequences

| Option | Assessment meaning and continuation | Cost / reason not recommended |
| --- | --- | --- |
| **Recommended: known-disagreement stop** | Explicit per-mode facts; D/null for distinct known classifications; stop on any D. | Adds typed metadata and a new aggregate/reason; may stop even when winners agree. Most direct separation of known disagreement from uncertainty. |
| Conjunction / “qualifies in both” | Aggregate Boolean is both-mode qualification; disagreement can be preserved separately. | R/I needs its own eligibility semantics; intersection ranking can differ from each mode's winner. Continuing after nonwinner disagreement is a separately chosen, weaker agreement policy. Stopping on disagreement would still need an explicit gate. |
| Disjunction / “qualifies in at least one” | Aggregate Boolean is either-mode qualification. | Can label a candidate qualifying when a required mode rejects it. Does not justify the required per-mode gate; union ranking can silently change selection. |
| Designated reference mode | Aggregate follows eager (or JIT); other mode remains a comparison. | Changes the two-mode diagnostic into an asymmetric policy and requires choosing authority absent from the current contract. |
| Slot-only encoding with D | Use the recommended D policy but recover mode facts solely from existing slots rather than new explicit summary fields. | Potentially less duplicated metadata, but ineligibility, unavailable-provenance reasons and initial/post-kill states need a complete deterministic decoding contract. Not yet demonstrated as a complete export; no byte savings claimed. |

A mode-indexed result redesign is another possible future contract, but it would
change the single-result representation more broadly. No such redesign is
proposed in this bounded increment. Keeping current bytes and leaving the gate
blocked is preferable to silently choosing any alternative.

## 8. Apply the recommendation to the preserved pair, conditionally

These are the existing **STATIC/HYPOTHETICAL base projections**, not production
observations or complete exports. Supplied occurrence order is (8,2,4).

| Projection | Eager statuses | JIT statuses | Proposed aggregate statuses | Consequence |
| --- | --- | --- | --- | --- |
| Agreeing | R,Q,R | R,Q,R | R,Q,R | No disagreement. Both base winners are fit2; this alone does not pass the missing base/working gates or permit a completed export. |
| Nonwinner-discordant | R,Q,R | R,Q,Q | R,Q,D | Preserve both fit2 winners and both fit4 verdicts; known `mode_disagreement` blocks selected working-stage entry. |

The real preparation still has missing production fits and working observations;
this table does not promote hypothetical Q/R facts into observed candidate
assessments. Under a fully populated hypothetical extension of the agreeing case,
continuation would require every other existing base gate to pass. The current
projection does not establish that condition. The earlier inconsistent-flag and
re-signed-bound controls remain failures, not examples repaired by this proposal.

### Reviewed combined cases clarified in revision 01

All vectors below are logical controls in supplied order (8,2,4), not observed
fits. The derivative stage is **proved never entered** for these examples.
Where a U is present, `incomplete_evidence` is an explicitly stipulated example
cause; it does not identify a measured production failure. Replace it with the
actual established cause in a future observation, without dropping other causes.

| Finding | Eager / JIT | Aggregate | Mode decisions / gate-failure attribution | Overall reasons and derivative descendants |
| --- | --- | --- | --- | --- |
| SEM-01 | R,Q,U / Q,Q,R | D,Q,U | Eager indeterminate; JIT selects fit2. No mode establishes no qualifier. | `incomplete_evidence` and `mode_disagreement`; never-entered derivative descendants `not_applicable/stage_not_used`. Eager's third base obligation remains unknown. |
| SEM-02a | R,R,R / R,Q,R | R,D,R | Eager known no-supplied with eager `gate_contradiction`; JIT selects fit2. | Both `gate_contradiction` and `mode_disagreement`; never-entered derivative descendants `not_applicable/stage_not_used`. |
| SEM-02b | R,R,R / U,R,R | U,R,R | Eager known no-supplied with eager `gate_contradiction`; JIT indeterminate, no inferred JIT contradiction. | Both actual `incomplete_evidence` and eager-attributed `gate_contradiction`; never-entered derivative descendants `not_applicable/stage_not_used`, while JIT's first base obligation remains unknown. |

Each overall result remains `indeterminate` with null selected ID. The listed
reason sets illustrate membership, not a replacement ordering rule: use the
unchanged ordering/causal-priority convention already specified in section 4.
The declarations and regression cases in `combined-cases.json` make stage history,
unknown locations and failure attribution explicit. They are static policy
controls, not executable production records or a complete-export demonstration.

## 9. Requested independent review and owner boundary

Review in this proposal's own `review/` directory, without rewriting its frozen
author inputs. Check at least:

- The unchanged full candidate-pair table; I/I with differing reasons; R/I; U
  paired with each known state; SEM-01's D+U obligation precedence, including
  proved non-entry, actual entry and unavailable entry history.
- SEM-02's attributed gate failures for no-qualifier/selected and
  no-qualifier/unknown mode pairs, their mode-swapped counterparts, and retention
  of unrelated established reasons. An unknown mode must not become no-supplied.
- Both preserved projections, different-winner logical cases, all-known
  no-qualifier tau=1, and disagreement in a nonwinner with identical winners.
- Lower-ranked qualifier plus higher-ranked U; missing provenance combined with
  known incompatibility; global invalidity overriding both unknown and D.
- Base agreement followed by a known working-comparison failure versus missing
  derivative evidence; correct retained histories and branch dispositions.
- Exact qualifications, minimum-rank identity, all intermediate rows, unchanged
  tolerances/FD steps and same-mode dependency guards remain intact.
- No arbitrary aggregation, unsupported source-reachability claim, retroactive
  alteration of evidence, or implicit authorization to change packet/schema/caps.

The owner decision would adopt or reject a **policy direction** after review.
A positive decision is not a schema implementation approval, protocol freeze,
resource-sufficiency result or A2 acceptance. Applying and testing a complete
contract revision would need an explicitly bounded subsequent authorization.
