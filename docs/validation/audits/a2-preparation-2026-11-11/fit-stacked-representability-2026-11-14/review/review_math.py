"""Independent finite-projection review, with no author builder/reader imports.

Decode only routed record bodies to recover verdicts. Reconstruct signed GL
weights by a falling-product binomial formula; apply the hypothetical SOE using
recursive states; construct its Jacobian by independent impulse responses.
No fitter/AD, resource accounting, aggregate rule, or complete export is supplied.
"""

import copy
import hashlib
import json
import math
import struct
import sys
import tarfile
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE
AUTHOR = HERE.parent
ARCHIVE_SHA = "d7e818c8ec4ff212e6125c8c779f1192a0add59608f0ee5e29f19d5a2e96efd1"
PREFIX = "runs/06-author-exercise/"


def canonical(x):
    return json.dumps(
        x, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("ascii")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rational(item):
    require(set(item) == {"num", "den"}, "rational fields")
    n, d = int(item["num"], 16), int(item["den"], 16)
    require(d > 0 and math.gcd(n, d) == 1, "rational normalization")
    require(item == {"num": format(n, "x"), "den": format(d, "x")}, "rational encoding")
    return Q(n, d)


def raw(payload, shape):
    require(canonical(payload["shape"]) == canonical(shape), "raw shape")
    require(
        payload["dtype"] == "float32"
        and payload["byte_order"] == "little"
        and payload["layout"] == "C",
        "raw dtype/layout",
    )
    body = bytes.fromhex(payload["raw_hex"])
    require(
        type(payload["nbytes"]) is int
        and len(body) == payload["nbytes"] == 4 * math.prod(shape),
        "raw bytes",
    )
    require(sha(body) == payload["sha256"], "raw digest")
    values = struct.unpack("<" + "f" * math.prod(shape), body)
    require(all(math.isfinite(x) for x in values), "raw finite")
    return [Q(x) for x in values]


def exact(payload, shape):
    require(canonical(payload["shape"]) == canonical(shape), "exact shape")
    require(len(payload["values"]) == math.prod(shape), "exact length")
    return [rational(x) for x in payload["values"]]


def descriptor(payload):
    if "raw_hex" in payload:
        return {k: v for k, v in payload.items() if k != "raw_hex"}
    return {
        "shape": payload["shape"],
        "values_count": len(payload["values"]),
        "payload_sha256": sha(canonical(payload)),
    }


def verify_links(records):
    req = records["records/request.json"]
    bundle = records["input-bundle.json"]
    launch = records["records/launch.json"]
    require(canonical(bundle["request"]) == canonical(req), "request copies")
    require(bundle["raw_request_sha256"] == sha(canonical(req)), "raw request binding")
    require(launch["input_bundle_sha256"] == sha(canonical(bundle)), "launch binding")
    inventory = {x["slot_id"]: x for x in bundle["required_slots"]}
    require(len(inventory) == len(bundle["required_slots"]), "unique inventory")
    bindings = {}
    slots = {}
    for path, record in records.items():
        if record["record_type"] == "producer_binding":
            require(
                path == f"records/binding-{record['binding_id']}.json", "binding route"
            )
            bindings[sha(canonical(record))] = record
        elif record["record_type"] == "slot":
            sid = record["slot_id"]
            require(path == f"arrays/{sid}.json", "slot route")
            slots[sid] = record
        else:
            require(
                path
                in {"records/request.json", "input-bundle.json", "records/launch.json"},
                "unexpected record",
            )
    require(set(slots) == set(inventory), "inventory equality")
    for sid, slot in slots.items():
        require(slot["case_id"] == req["case_id"], "slot case")
        require(
            all(canonical(slot[k]) == canonical(v) for k, v in inventory[sid].items()),
            "slot inventory identity",
        )
        if slot["status"] == "not_evaluated":
            require(
                all(
                    slot[k] is None
                    for k in ("raw_array", "exact_array", "producer_binding_sha256")
                ),
                "unavailable payload",
            )
            require(
                slot["reasons"] == ["not_evaluated"]
                and slot["reason"] == "not_evaluated",
                "unavailable reason",
            )
            continue
        require(
            slot["status"] == "complete"
            and slot["reason"] == "none"
            and slot["reasons"] == ["none"],
            "complete disposition",
        )
        require(
            (slot["raw_array"] is None) != (slot["exact_array"] is None), "one payload"
        )
        binding = bindings[slot["producer_binding_sha256"]]
        for k in ("case_id", "candidate_id", "candidate_index", "mode", "branch"):
            require(
                canonical(binding[k]) == canonical(slot[k]), "binding identity: " + k
            )
        require(
            binding["input_bundle_sha256"] == sha(canonical(bundle))
            and binding["launch_receipt_sha256"] == sha(canonical(launch)),
            "binding parents",
        )
        for k in ("run_id", "process_id", "case_id", "request_id"):
            require(binding[k] == launch[k], "binding launch identity")
        require(
            binding["packet_manifest_sha256"] == req["packet_manifest_sha256"]
            and binding["policy_id"] == req["policy_id"],
            "binding authority",
        )
        require(binding["input"] == descriptor(req["input"]), "binding input")
        i = slot["candidate_index"]
        if i is not None:
            require(
                canonical(binding["configuration"])
                == canonical(req["candidates"][i]["configuration"]),
                "binding configuration",
            )
            for field in ("alpha", "dt"):
                require(
                    binding[field]
                    == descriptor(
                        records[f"arrays/{slot['mode']}-{i}-base-{field}.json"][
                            "raw_array"
                        ]
                    ),
                    "binding scalar",
                )
        returned = [r for r in binding["returned"] if r["slot_id"] == sid]
        require(
            len(returned) == 1 and returned[0]["quantity"] == slot["quantity"],
            "returned slot",
        )
        require(
            canonical(returned[0]["descriptor"])
            == canonical(descriptor(slot["raw_array"] or slot["exact_array"])),
            "returned payload descriptor",
        )
    return req, slots


def recursive_apply(samples, coefficients, rhos):
    """Independent state recurrence, no prefix-kernel convolution here."""
    states = [Q(0)] * len(rhos)
    increments = [samples[0]] + [
        b - a for a, b in zip(samples, samples[1:], strict=False)
    ]
    output = []
    for i, value in enumerate(increments):
        if i:
            states = [
                r * state + increments[i - 1]
                for r, state in zip(rhos, states, strict=True)
            ]
        output.append(
            2
            * (
                value
                + sum(c * state for c, state in zip(coefficients, states, strict=True))
            )
        )
    return output


def recover(records):
    req, slots = verify_links(records)
    require(req["case_id"] == "FIT-stacked-tau1-f32-GL", "profile")
    require(
        rational(req["alpha"]) == Q(1, 2)
        and rational(req["dt"]) == Q(1, 4)
        and rational(req["tau"]) == 1,
        "frozen scalar domain",
    )
    flat = raw(req["input"], [17, 3])
    n, m = 17, 3
    x = [flat[k * m : (k + 1) * m] for k in range(n)]
    v = [[x[k][j] - (x[k - 1][j] if k else 0) for j in range(m)] for k in range(n)]
    w = [
        (-1) ** k * math.prod(Q(1, 2) - j for j in range(k)) / math.factorial(k)
        if k
        else Q(1)
        for k in range(n)
    ]
    g = [sum(w[: k + 1]) for k in range(n)]
    d = [
        [2 * sum(w[k - j] * x[j][f] for j in range(k + 1)) for f in range(m)]
        for k in range(n)
    ]
    checked = {}

    def same(sid, values, shape):
        slot = slots[sid]
        require(slot["status"] == "complete", "missing exact evidence: " + sid)
        require(
            exact(slot["exact_array"], shape) == values, "false mathematics: " + sid
        )
        checked[sid] = len(values)

    for name, values, shape in [
        ("w", w, [n]),
        ("g", g, [n]),
        ("v", sum(v, []), [n, m]),
        ("D", sum(d, []), [n, m]),
    ]:
        same("S-X-" + name, values, shape)
    verdicts, winners, residuals, peaks = {}, {}, {}, {}
    for mode in ("eager", "jit"):
        verdicts[mode], residuals[mode], peaks[mode] = [], [], []
        for index, candidate in enumerate(req["candidates"]):
            cfg = candidate["configuration"]
            p = cfg["pole_count"]
            require(
                candidate["rhos"] is None and candidate["coefficients"] is None,
                "unobserved production specs",
            )
            require(
                type(p) is int
                and 1 <= p <= 8
                and cfg["n"] == n
                and cfg["method"] == "scaled_tail"
                and cfg["kernel"] == "gl_prefix"
                and cfg["exact_head"] is True,
                "mathematical configuration eligibility",
            )
            key = f"{mode}-{index}"
            c = raw(slots[key + "-base-coefficients"]["raw_array"], [p])
            rho = raw(slots[key + "-base-rhos"]["raw_array"], [p])
            require(
                all(z >= 0 for z in c) and all(0 < r <= 1 for r in rho),
                "fit eligibility",
            )
            for q, shape, values in [
                ("input", [n, m], flat),
                ("alpha", [], [Q(1, 2)]),
                ("dt", [], [Q(1, 4)]),
            ]:
                require(
                    raw(slots[key + "-base-" + q]["raw_array"], shape) == values,
                    "mode input/scalar identity",
                )
            # A step input has only its initial increment nonzero, so its response
            # gives twice the fitted prefix kernel, including the exact head.
            gh = [z / 2 for z in recursive_apply([Q(1)] * n, c, rho)]
            res = [a - b for a, b in zip(gh, g, strict=True)]
            epsilon = max(abs(z) for z in res)
            dh_columns = [
                recursive_apply([row[f] for row in x], c, rho) for f in range(m)
            ]
            dh = [[dh_columns[f][i] for f in range(m)] for i in range(n)]
            columns = []
            for j in range(n):
                impulse = [Q(int(i == j)) for i in range(n)]
                columns.append(recursive_apply(impulse, c, rho))
            matrix = [[columns[j][i] for j in range(n)] for i in range(n)]
            wh = [matrix[i][0] / 2 for i in range(n)]
            error = [[abs(dh[i][f] - d[i][f]) for f in range(m)] for i in range(n)]
            bounds = [
                [2 * epsilon * sum(abs(v[j][f]) for j in range(i)) for f in range(m)]
                for i in range(n)
            ]
            grad = [
                [
                    Q(2, n * m) * sum(columns[j][i] * dh[i][f] for i in range(n))
                    for f in range(m)
                ]
                for j in range(n)
            ]
            for i in range(n):
                for f in range(m):
                    require(error[i][f] <= bounds[i][f], "compression inequality")
                    require(
                        dh[i][f] - d[i][f]
                        == 2 * sum(res[i - j] * v[j][f] for j in range(i + 1)),
                        "signed/residual identity",
                    )
            expected = {
                "g_hat": (gh, [n]),
                "residual": (res, [n]),
                "signed_fitted_weights": (wh, [n]),
                "L_hat": (sum(matrix, []), [n, n]),
                "D_hat": (sum(dh, []), [n, m]),
                "error": (sum(error, []), [n, m]),
                "B": (sum(bounds, []), [n, m]),
                "epsilon": ([epsilon], []),
                "analytic_input_gradient": (sum(grad, []), [n, m]),
            }
            for q, (values, shape) in expected.items():
                same(key + "-exact-" + q, values, shape)
            verdicts[mode].append(all(z <= 1 for z in sum(bounds, [])))
            residuals[mode].append(str(epsilon))
            peaks[mode].append(str(max(sum(bounds, []))))
            require(
                verdicts[mode][-1] == (epsilon <= Q(4, 31)), "threshold cross-check"
            )
        candidates = [
            (c["configuration"]["pole_count"], c["stable_id"])
            for c, q in zip(req["candidates"], verdicts[mode], strict=True)
            if q
        ]
        winners[mode] = min(candidates)[1] if candidates else None
    return {
        "qualifications": verdicts,
        "winners": winners,
        "epsilons": residuals,
        "max_B": peaks,
        "exact_slots_checked": len(checked),
        "exact_values_checked": sum(checked.values()),
        "bound_values_checked": sum(
            count for sid, count in checked.items() if sid.endswith("-B")
        ),
        "slot_status_counts": dict(Counter(s["status"] for s in slots.values())),
        "routed_records": len(records),
    }


def outer_auth(witness):
    require(
        set(witness["artifacts"]) == set(witness["artifact_sha256"]), "outer inventory"
    )
    for name, body in witness["artifacts"].items():
        require(
            sha(canonical(body)) == witness["artifact_sha256"][name], "outer digest"
        )


def signed_bound_mutant(witness, remove_row=False):
    mutant = copy.deepcopy(witness)
    records = mutant["artifacts"]
    slot = records["arrays/jit-2-exact-B.json"]
    if remove_row:
        slot["exact_array"]["values"] = slot["exact_array"]["values"][:-3]
    else:
        slot["exact_array"]["values"][3] = {"num": "1", "den": "1"}
    binding = records["records/binding-jit-2-exact.json"]
    old_sha = slot["producer_binding_sha256"]
    for item in binding["returned"]:
        if item["slot_id"] == slot["slot_id"]:
            item["descriptor"] = descriptor(slot["exact_array"])
    for record in records.values():
        if record.get("producer_binding_sha256") == old_sha:
            record["producer_binding_sha256"] = sha(canonical(binding))
    mutant["artifact_sha256"] = {k: sha(canonical(v)) for k, v in records.items()}
    return mutant


def main():
    archive_bytes = (AUTHOR / "author-runs.tar.gz").read_bytes()
    require(sha(archive_bytes) == ARCHIVE_SHA, "pinned archive")
    with tarfile.open(AUTHOR / "author-runs.tar.gz") as tf:

        def read(name):
            stream = tf.extractfile(name)
            assert stream is not None, "missing archive member"
            return json.loads(stream.read())

        pair = [
            read(PREFIX + "outputs/" + name)
            for name in ("agreeing.json", "nonwinner-discordant.json")
        ]
        recorded_bad_math = read(
            PREFIX + "outputs/resigned-intermediate-bound-control.json"
        )
        result_probe = read(PREFIX + "outputs/agreeing-result-shape-probe.json")
        bad_result = read(PREFIX + "outputs/inconsistent-result-shape-control.json")
        fixtures = read(PREFIX + "before/inputs/fixtures.json")
        case = next(
            c for c in fixtures["cases"] if c["case_id"] == "FIT-stacked-tau1-f32-GL"
        )
        schema = read(PREFIX + "before/inputs/record-schemas.json")
        schema_report = read("runs/07-structural-schema-check/schema-result.json")
    decodings = []
    for witness in pair:
        outer_auth(witness)
        records = witness["artifacts"]
        require("result.json" not in records, "no invented aggregate result")
        require(
            records["records/request.json"]["input"]
            == fixtures["arrays"][case["request"]["input_ref"]],
            "frozen input",
        )
        inventory = records["input-bundle.json"]["required_slots"]
        require(
            len(inventory) == len(case["required_evidence_slots"]),
            "frozen inventory cardinality",
        )
        for stored, frozen in zip(
            inventory, case["required_evidence_slots"], strict=True
        ):
            for k, v in frozen.items():
                if k != "initial_status":
                    require(
                        canonical(stored[k]) == canonical(v),
                        "frozen inventory identity",
                    )
        for exported, ref in zip(
            records["records/request.json"]["candidates"],
            case["request"]["candidate_refs"],
            strict=True,
        ):
            require(exported["stable_id"] == ref, "frozen candidate occurrence")
            require(
                canonical(exported["configuration"])
                == canonical(fixtures["candidates"][ref]["configuration"]),
                "frozen configuration",
            )
        # Decode neither the witness label nor the fixture expected-outcome field.
        decodings.append(recover(records))
    require(decodings[0]["winners"] == decodings[1]["winners"], "unchanged winners")
    flips = [
        (mode, i)
        for mode in ("eager", "jit")
        for i in range(3)
        if decodings[0]["qualifications"][mode][i]
        != decodings[1]["qualifications"][mode][i]
    ]
    require(flips == [("jit", 2)], "exactly one nonwinner verdict changes")
    changed_paths = [
        name
        for name, body in pair[0]["artifacts"].items()
        if canonical(body) != canonical(pair[1]["artifacts"][name])
    ]
    require(
        all(
            name.startswith("arrays/jit-2-")
            or name.startswith("records/binding-jit-2-")
            for name in changed_paths
        ),
        "only changed nonwinner dependency closure",
    )
    control_results = []
    mutants = [
        ("archived_resigned_intermediate_bound", recorded_bad_math),
        ("reviewer_resigned_intermediate_bound", signed_bound_mutant(pair[1])),
        ("reviewer_missing_bound_row", signed_bound_mutant(pair[1], remove_row=True)),
    ]
    for name, witness in mutants:
        outer_auth(witness)
        try:
            recover(witness["artifacts"])
        except ValueError as exc:
            message = str(exc)
        else:
            raise AssertionError("mutant survived: " + name)
        require(
            message
            == (
                "exact length"
                if name.endswith("row")
                else "false mathematics: jit-2-exact-B"
            ),
            "intended rejection",
        )
        control_results.append(
            {"name": name, "outer_digests_valid": True, "rejection": message}
        )
    for witness in (result_probe, bad_result):
        outer_auth(witness)
    a = result_probe["artifacts"]["result.json"]["assessments"][2]
    b = bad_result["artifacts"]["result.json"]["assessments"][2]
    require(
        {k for k in a if canonical(a[k]) != canonical(b[k])} == {"qualifies"},
        "flag-only negative",
    )
    require(
        a["qualifies"] is decodings[0]["qualifications"]["jit"][2],
        "positive qualification",
    )
    require(
        b["qualifies"] is not decodings[0]["qualifications"]["jit"][2],
        "negative qualification",
    )
    control_results.append(
        {
            "name": "archived_flag_only_control",
            "outer_digests_valid": True,
            "rejection": (
                "declared qualification contradicts independently recomputed bound"
            ),
        }
    )
    report = {
        "scope": (
            "independent exact base-projection review, "
            "NOT complete export or fitter execution"
        ),
        "decodings": decodings,
        "changed_mode_occurrence": flips,
        "changed_record_paths": changed_paths,
        "controls": control_results,
        "reader_uses_author_code": False,
        "decoder_reads_expected_outcomes": False,
        "normative_pointers": {
            "fixture_base_candidates": fixtures["real_worker_inventory"][
                "base_candidates"
            ],
            "assessment_fields": list(schema["$defs"]["assessment"]["properties"]),
            "selection_predicate": schema["x-canonical-parse-predicate"][8],
            "result_route": schema["x-artifact-routing"]["result.json"],
        },
        "recorded_auxiliary_schema_interpreter": schema_report["interpreter"],
        "aggregate_semantics_resolved": False,
        "full_gate_passed": False,
    }
    with (OUTPUT / "independent-math-results.json").open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        name = sys.argv[1]
        assert name and all(c in "abcdefghijklmnopqrstuvwxyz0123456789-" for c in name)
        OUTPUT = HERE / name
        OUTPUT.mkdir(exist_ok=False)
    main()
