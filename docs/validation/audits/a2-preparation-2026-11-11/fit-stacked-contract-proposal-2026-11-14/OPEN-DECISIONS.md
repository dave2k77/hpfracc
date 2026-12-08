# Explicit compatibility and application holds

**PROPOSED / NOT APPLIED.** The approved semantic direction is unchanged. This
package makes record designs explicit, but does not silently resolve the
following boundaries by weakening evidence or enlarging caps. These issues must
be resolved in review and a separately authorized application package.

## OC-01 — Raw returned evidence outside the typed carrier

The frozen slot rules cannot retain an actual wrong-shaped fit as a successful
expected `[P]` slot. The proposed nullable carrier in the existing base
observation solves a bounded subset: actual rhos/coefficients whose raw
representation satisfies the existing rank-at-most-two, dimension and byte
limits, including a wrong actual shape `[P,1]` relative to expected `[P]`.

It does not cover a later returned rank-three array, malformed descriptor field
types, internally inconsistent claimed byte lengths/hashes, or an unencodable
producer/configuration object. Supplied malformed input already preserved in a
bounded input capture is different from a later worker return; an immutable
initial input bundle cannot be retroactively filled with the latter.

Decision required: design a bounded raw-return capture branch inside an existing
allowed record, including original claims versus actual received bytes and
producer provenance, or establish that the remaining states are genuinely
outside the admitted transport domain under the unchanged requirements. Do not
merely call a known malformed fit unknown because a chosen exporter cannot store
it. No broader raw-return format or scope narrowing is adopted here. This is a
specific incomplete closure, not proof that the original or proposed schema is
universally incapable of representing the states.

The same hold includes typed identities with altered/malformed metadata from
which the required slot inventory cannot be faithfully derived. P03 closes the
exact frozen three-occurrence profile inventory; the inherited 32-occurrence
transport maximum is not a proof that every altered-count/configuration case has
such an inventory. Before application, specify and test those conditional
inventories or bring the compatibility decision back explicitly. Do not use the
raw-only/global-invalid branch to evade a candidate-local error with canonical
identities, invent an expected shape, or treat an empty reference list as complete
unsupported-case evidence.

## OC-02 — Complete reasons within the unchanged bound

Reason lists remain capped at 32 entries. The frozen enum has more possible
codes than a single list can hold, and the profile adds `mode_disagreement`.
This alone is not proof of a reachable overflow: ownership, mutually exclusive
states and applicability constrain simultaneous causes.

Before application, independently demonstrate that every required realizable
reason combination fits the retained bound, or bring a concrete incompatibility
and explicit owner decision. Preserve candidate-local, per-mode and request-level
attribution; do not solve the problem by dropping established causes, hiding
reasons in untyped metadata, treating unrelated routes as simultaneous evidence,
or changing any cap. This proposal neither asserts sufficiency nor proposes a
larger list limit.

## OC-03 — Observation authority for negative stage history

The proposed process field precisely records claimed entry history and its
basis. An authenticated branch observation can establish entry; absence of one
cannot establish non-entry. A final source-bound supervisor observation can
report a never-issued stage permit and no entry through confirmed exit only if
that control source actually observed/enforced the relevant boundary.

The field design is a proposal for truthful evidence in an existing process
record, not an implemented control or proof of enforcement. Before any operational
or complete-export claim, freeze the observer/source authority and verify it
against actual control behavior, including kill, truncated/missing evidence,
contradictory branch observations and unauthorized entry. When that proof is
unavailable, use unverified history; do not manufacture a negative event receipt.
No numerical execution or such operational test is authorized by this package.

## Representation choices explicitly submitted for review

These are proposed mechanisms for the already-approved policy, not additional
adopted policies:

- A parallel profile schema/policy, selected by trusted admission context, avoids
  changing unrelated v1 profiles. Historical target-profile records remain v1
  historical evidence, not silently valid new-version outputs.
- A raw-only invalid-canonical capture branch preserves malformed IDs/tokens
  without inventing typed candidate identities. It is forbidden as a shortcut
  for supported candidate-local errors with representable identities.
- Input/observation references preserve mode evidence; the new retained-fit
  carrier adds no file route and no payload to an inapplicable ordinary slot.
- The terminal profile result references a previously published immutable final
  process record; initial/interrupted indexes keep their actual snapshots. This
  clarifies profile ordering without adding an index generation or per-mode file.

Independent review may reject or narrow these mechanisms. No schema patch may
be applied, no complete-export demonstration started and no downstream resource
accounting begun on the strength of syntax/fragment checks alone.
