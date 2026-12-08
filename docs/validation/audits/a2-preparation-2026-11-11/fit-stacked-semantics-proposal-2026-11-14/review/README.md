# Independent review of the mixed-mode policy proposal

## Disposition

**The central policy direction is coherent, but the draft needs two combined-case
clarifications before adoption.** No policy is adopted by this review. No frozen
proposal, contract, schema, fixture, cap or numerical source was edited.

Reviewed proposal manifest:
`b3924455b32ba7e31d9d79c3ee0ae494ee8caf2914d224a808c39f687fc754e3`.
The independent check verified all 16 proposal members, 12 source pins and 29
protected author files. It reproduced the declarative table from an independently
written rule and enumerated 4,096 logical three-candidate/two-mode status-vector
pairs. These are abstract status combinations, not observed or proved-attainable
fitter outcomes. `logical-review-results.json`, `review-run-plan.json` and
`review-run-result.json` preserve the actual zero-exit execution. The checker's
executed SHA-256 is
`5e419852444abb507d6acd048349f90bb293d6551eef2782bd76cdef8adb5874`.
Its scoped Ruff check passed before the logical review ran. The initial helper
preflight lint failure is preserved separately; no executed helper was later edited.

## Verified strengths and answers to the requested policy questions

1. All 16 Q/R/I/U pair rows agree with the proposed rules, including U precedence,
   R/I disagreement, nullable D distinct from U, and symmetry under mode exchange.
   Status distinctions are preserved rather than collapsed to qualification bits.
2. The unchanged rank ordering and per-mode selection yield the same two preserved
   witness mappings: R,Q,R in both modes stays R,Q,R; R,Q,R versus R,Q,Q becomes
   R,Q,D. Both mode winners remain fit2 in the latter. Different fully known mode
   decisions always entail a differing candidate classification in the checked
   logical domain; no intersection/union ranking is substituted.
3. **Nonwinner-disagreement stop:** coherent as an explicitly conservative workflow
   policy. It is not necessary to know the common winning ID, nor a mathematical
   consequence of the compression inequality. The draft correctly identifies that
   stronger policy as new and owner-controlled. R/I stops are an additional
   intentional classification-consistency requirement, not a failed bound in both
   modes. Q/Q need not have equal raw fits or equal error values.
4. **Tau=1 outcome mapping:** retaining mathematical no-supplied decisions per mode
   while representing failed diagnostic acceptance as overall
   `indeterminate/gate_contradiction` is coherent if explicitly adopted. Here
   `indeterminate` is a terminal workflow/selection disposition, not a claim that
   the fully known no-qualifier mathematics is uncertain. The draft states that
   this is a proposed profile-specific change and does not revise tau=0 cases.
5. Base and working-stage facts are separated, which avoids a circular stage-entry
   gate. Late AD/FD failures preserve authenticated base facts and emitted evidence.
   Eligibility, all intermediate bounds, exact thresholds, empirical tolerances,
   fixed-fit input derivatives and refitted-order derivatives are not relaxed.
6. Metadata and conditional schema limits are expressly deferred. This is a policy
   proposal, not a complete schema patch, representability proof, runtime test,
   resource-sufficiency argument or authorization to change caps.

## Required clarification SEM-01: D plus U and unused descendants

**Location:** proposal README lines 172–188, together with the request table at
lines 144–149 and the mixed-U/D rule at lines 106–108.

The draft simultaneously says:

- a known base stop that prevents stage authorization gives genuinely unused
  selected-stage descendants `not_applicable/stage_not_used`;
- unresolved selection/eligibility due to unavailable base information keeps
  unfinished obligations unknown/not_evaluated.

Both conditions occur in this abstract example, in supplied order (8,2,4):

| | 8 poles | 2 poles | 4 poles |
| --- | --- | --- | --- |
| Eager | R | Q | U |
| JIT | Q | Q | R |
| Aggregate | D | Q | U |

The known D independently forbids derivative entry; the separate U prevents
exhaustive base selection. The text does not explicitly choose the disposition of
**never-entered derivative descendants** when these two rules overlap. The fact
that the overall result is indeterminate does not settle slot/check applicability.
Unfinished base evidence must remain U in either interpretation.

Required resolution: specify precedence at the stage/obligation level, with a
mixed-D/U example. A possible policy direction is to distinguish a proven
stage-entry prohibition from unavailable base work, but this review does not adopt
that rule or infer it from the current text. Specify any deliberate conservative
unknown treatment instead if that is the intended choice. Then retain the same
rule in the planned failure-index summaries and descendant-slot predicates.

The independent enumeration exposes 2,394 abstract pairs with both D and U. This
is a logical coverage count, not physical reachability or a byte-ledger estimate.

## Required clarification SEM-02: per-mode gate-failure accumulation

**Location:** proposal README lines 138–155, especially the row explicitly limited
to *known agreeing* no-qualifier decisions; reason-preservation text at 117–122.

The positive tau=1 gate applies to **each** required mode. A completely assessed
mode with no qualifier establishes that mode's gate contradiction even when the
other mode selects a candidate or remains unknown:

| Eager | JIT | Additional known fact |
| --- | --- | --- |
| R,R,R | R,Q,R | Eager has no qualifier; D also exists. |
| R,R,R | U,R,R | Eager has no qualifier; JIT is unknown. |

Request precedence can still select the D/U overall disposition. It must not
suppress the independently established eager `gate_contradiction`. The generic
instruction to retain observable reasons is consistent with this, but the explicit
request table gives that reason only for agreeing no-qualifier decisions and does
not show its accumulation under the earlier D/U rows.

Required resolution: separate outcome precedence from reason accumulation and
state the per-mode gate predicate explicitly, including these two examples. Only
an exhaustively known no-qualifier mode establishes this contradiction; a mode
containing U is not evidence of no qualifier. Preserve the known no-supplied
mode decision, its gate-failure attribution and all independent unavailable or
mode-disagreement causes. This does not require changing the exact numerical
qualification criterion.

This is a request for explicit semantic closure, not an assertion that the draft
already commands reason loss. No counterexample to a deployed implementation is
claimed: no such implementation is proposed or run here.

## Minor documentation note DOC-01

The authorization line at README line 8 is malformed Markdown (`Authorization:
*** plan](...)`). The intended follow-up-plan link is not a normal Markdown link.
This is nonblocking for the policy logic but should be corrected in a new,
explicitly revised draft, not silently edited under the pinned manifest.

## Review limits and next decision

The independent enumeration checks the candidate table and stated ranking
implications. It does not implement a request exporter, decide the unresolved
combined-case applicability rules, test all reason combinations or establish
complete schema/record limits. Initial/corrupt/global-invalid capture and
invalidation links still need explicit schema closure in any later implementation
proposal; the current draft appropriately does not claim that work complete.

Recommend retaining the central direction as an owner option while requesting a
bounded draft clarification of SEM-01 and SEM-02. A revised proposal needs its own
manifest and review; nothing in this verdict authorizes rewriting the frozen
proposal or applying its changes. The separate reviewer resumption currently has
three successful execution commands and a reviewer-owned E501 failure; that lint
failure neither invalidates this policy analysis nor turns it into an adopted
contract. Resource accounting, numerical implementation and delivery stay on hold.
