"""Independent base-evidence reader; no builder/fixture-expected imports.

Reads allowed record bodies only. Uses binomial prefix weights and signed
convolution (builder uses recurrence and prefix increments). It is a bounded
projection checker, NOT a full A2 exporter, validator or resource ledger.
"""

import hashlib
import json
import math
import struct
from fractions import Fraction


def encoding(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode("utf-8")


def fingerprint(value):
    return hashlib.sha256(encoding(value)).hexdigest()


def need(condition, message):
    if not condition:
        raise ValueError(message)


def rational(record):
    need(set(record) == {"num", "den"}, "rational fields")
    need(all(type(v) is str for v in record.values()), "rational types")
    n, d = int(record["num"], 16), int(record["den"], 16)
    need(d > 0 and math.gcd(n, d) == 1, "rational normalization")
    need(
        record == {"num": format(n, "x"), "den": format(d, "x")},
        "rational canonical encoding",
    )
    return Fraction(n, d)


def exact_values(payload, shape):
    need(encoding(payload["shape"]) == encoding(shape), "exact shape")
    need(len(payload["values"]) == math.prod(shape), "exact cardinality")
    return [rational(v) for v in payload["values"]]


def raw_values(payload):
    need(
        payload["dtype"] == "float32"
        and payload["byte_order"] == "little"
        and payload["layout"] == "C",
        "raw dtype/layout",
    )
    need(all(type(d) is int and d >= 0 for d in payload["shape"]), "raw shape types")
    data = bytes.fromhex(payload["raw_hex"])
    need(
        len(data) == payload["nbytes"] == 4 * math.prod(payload["shape"]),
        "raw byte length",
    )
    need(hashlib.sha256(data).hexdigest() == payload["sha256"], "raw digest")
    values = struct.unpack("<" + "f" * math.prod(payload["shape"]), data)
    need(all(math.isfinite(v) for v in values), "raw finite")
    return [Fraction(v) for v in values]


def check_agreeing_assessment(assessment, decoded):
    """Check an agreeing-mode control only; do not define mixed-mode semantics."""
    i = assessment["candidate_index"]
    need(type(i) is int and 0 <= i < 3, "candidate occurrence")
    eager, jit = (decoded["qualifications"][mode][i] for mode in ("eager", "jit"))
    if eager != jit:
        raise ValueError("unresolved aggregate semantics: known per-mode disagreement")
    need(
        type(assessment["qualifies"]) is bool and assessment["qualifies"] == eager,
        "declared qualification contradicts exact evidence",
    )
    status = "known_qualifying" if eager else "known_rejected_by_bound"
    need(assessment["status"] == status, "declared status contradicts exact evidence")


def recover(artifacts, schema):
    request = artifacts["records/request.json"]
    need(request["case_id"] == "FIT-stacked-tau1-f32-GL", "fixed profile")
    bundle = artifacts["input-bundle.json"]
    need(encoding(bundle["request"]) == encoding(request), "input request equality")
    need(bundle["raw_request_sha256"] == fingerprint(request), "request digest")
    launch = artifacts["records/launch.json"]
    need(launch["input_bundle_sha256"] == fingerprint(bundle), "launch input binding")
    need(
        launch["case_id"] == request["case_id"]
        and launch["request_id"] == request["request_id"],
        "launch identity",
    )
    need(launch["status"] == "launched", "hypothetical launched state")
    inventory = {row["slot_id"]: row for row in bundle["required_slots"]}
    need(len(inventory) == len(bundle["required_slots"]), "unique slot inventory")
    slots = {}
    bindings = {}
    for path, body in artifacts.items():
        kind = body["record_type"]
        if kind == "slot":
            need(path == f"arrays/{body['slot_id']}.json", "slot route identity")
            slots[body["slot_id"]] = body
        elif kind == "producer_binding":
            need(
                path == f"records/binding-{body['binding_id']}.json",
                "binding route identity",
            )
            bindings[fingerprint(body)] = body
        else:
            need(
                path
                in ("input-bundle.json", "records/request.json", "records/launch.json"),
                "unexpected projection route",
            )
    need(set(slots) == set(inventory), "complete projection inventory")
    for sid, slot in slots.items():
        need(
            slot["record_type"] == "slot" and slot["case_id"] == request["case_id"],
            "slot case",
        )
        for key, value in inventory[sid].items():
            need(
                encoding(slot[key]) == encoding(value),
                "slot/inventory identity: " + key,
            )
        if slot["status"] == "not_evaluated":
            need(
                slot["reason"] == "not_evaluated"
                and slot["reasons"] == ["not_evaluated"],
                "unavailable disposition",
            )
            need(
                all(
                    slot[k] is None
                    for k in ("raw_array", "exact_array", "producer_binding_sha256")
                ),
                "unavailable payload",
            )
            continue
        need(
            slot["status"] == "complete"
            and slot["reason"] == "none"
            and slot["reasons"] == ["none"],
            "complete disposition",
        )
        need(
            (slot["raw_array"] is None) != (slot["exact_array"] is None),
            "exclusive payload",
        )
        binding = bindings.get(slot["producer_binding_sha256"])
        need(binding is not None, "missing binding")
        for key in ("case_id", "candidate_id", "candidate_index", "mode", "branch"):
            need(
                encoding(binding[key]) == encoding(slot[key]),
                "binding slot identity: " + key,
            )
        need(binding["request_id"] == request["request_id"], "binding request")
        need(
            binding["input_bundle_sha256"] == fingerprint(bundle)
            and binding["launch_receipt_sha256"] == fingerprint(launch),
            "binding parent digests",
        )
        need(
            binding["packet_manifest_sha256"] == request["packet_manifest_sha256"]
            and binding["policy_id"] == request["policy_id"],
            "binding authority",
        )
        need(
            binding["run_id"] == launch["run_id"]
            and binding["process_id"] == launch["process_id"],
            "binding launch identity",
        )
        named = [r for r in binding["returned"] if r["slot_id"] == sid]
        need(
            len(named) == 1 and named[0]["quantity"] == slot["quantity"],
            "named returned slot",
        )
        if slot["raw_array"] is not None:
            raw_values(slot["raw_array"])
            descriptor = {k: v for k, v in slot["raw_array"].items() if k != "raw_hex"}
        else:
            payload = slot["exact_array"]
            exact_values(payload, payload["shape"])
            descriptor = {
                "shape": payload["shape"],
                "values_count": len(payload["values"]),
                "payload_sha256": fingerprint(payload),
            }
        need(
            encoding(named[0]["descriptor"]) == encoding(descriptor),
            "returned descriptor",
        )
        i = slot["candidate_index"]
        if i is not None:
            need(
                encoding(binding["configuration"])
                == encoding(request["candidates"][i]["configuration"]),
                "candidate configuration",
            )
        for q in ("input", "alpha", "dt"):
            target = (
                request["input"]
                if q == "input"
                else slots[f"{slot['mode']}-{i}-base-{q}"]["raw_array"]
                if i is not None
                else None
            )
            if target is not None:
                need(
                    encoding(binding[q])
                    == encoding({k: v for k, v in target.items() if k != "raw_hex"}),
                    "invocation descriptor " + q,
                )
    need("result.json" in schema["x-artifact-routing"], "frozen single result route")
    flat = raw_values(request["input"])
    n, m = request["input"]["shape"]
    need((n, m) == (17, 3), "profile shape")
    samples = [flat[m * i : m * (i + 1)] for i in range(n)]
    prefix = [Fraction(math.comb(2 * k, k), 4**k) for k in range(n)]
    signed = [prefix[0]] + [prefix[k] - prefix[k - 1] for k in range(1, n)]
    increments = [
        [samples[i][j] - (samples[i - 1][j] if i else 0) for j in range(m)]
        for i in range(n)
    ]
    full = [
        [
            sum(2 * signed[i - j] * samples[j][feature] for j in range(i + 1))
            for feature in range(m)
        ]
        for i in range(n)
    ]

    def check_exact(sid, expected, shape):
        slot = slots[sid]
        need(slot["status"] == "complete", "required exact slot unavailable")
        actual = exact_values(slot["exact_array"], shape)
        need(actual == expected, "exact arithmetic mismatch: " + sid)
        return actual

    for q, values, shape in (
        ("w", signed, [n]),
        ("g", prefix, [n]),
        ("v", sum(increments, []), [n, m]),
        ("D", sum(full, []), [n, m]),
    ):
        check_exact("S-X-" + q, values, shape)
    tau = rational(request["tau"])
    need(
        rational(request["alpha"]) == Fraction(1, 2)
        and rational(request["dt"]) == Fraction(1, 4),
        "reference domain",
    )
    qualifications, winners, epsilons = {}, {}, {}
    cells = 0
    for mode in ("eager", "jit"):
        qualifications[mode], epsilons[mode] = [], []
        for i, candidate in enumerate(request["candidates"]):
            need(
                candidate["rhos"] is None and candidate["coefficients"] is None,
                "production arrays must stay absent",
            )
            p = candidate["configuration"]["pole_count"]
            root = f"{mode}-{i}"
            fit = {}
            for q in ("rhos", "coefficients"):
                payload = slots[root + "-base-" + q]["raw_array"]
                need(payload["shape"] == [p], "fit shape")
                fit[q] = raw_values(payload)
            need(
                all(c >= 0 for c in fit["coefficients"])
                and all(0 < rho <= 1 for rho in fit["rhos"]),
                "fit mathematical eligibility",
            )
            for q, reference in (
                ("input", flat),
                ("alpha", [Fraction(1, 2)]),
                ("dt", [Fraction(1, 4)]),
            ):
                need(
                    raw_values(slots[root + "-base-" + q]["raw_array"]) == reference,
                    "base operand identity",
                )
            gh = [Fraction(1)] + [
                sum(
                    c * rho ** (k - 1)
                    for c, rho in zip(fit["coefficients"], fit["rhos"], strict=True)
                )
                for k in range(1, n)
            ]
            residual = [gh[k] - prefix[k] for k in range(n)]
            epsilon = max(abs(v) for v in residual)
            weight = [gh[0]] + [gh[k] - gh[k - 1] for k in range(1, n)]
            matrix = [
                [
                    2 * weight[row - col] if col <= row else Fraction(0)
                    for col in range(n)
                ]
                for row in range(n)
            ]
            approx = [
                [
                    sum(matrix[row][col] * samples[col][feature] for col in range(n))
                    for feature in range(m)
                ]
                for row in range(n)
            ]
            error = [
                [abs(approx[row][feature] - full[row][feature]) for feature in range(m)]
                for row in range(n)
            ]
            bounds = [
                [
                    epsilon * sum(2 * abs(increments[j][feature]) for j in range(row))
                    for feature in range(m)
                ]
                for row in range(n)
            ]
            for row in range(n):
                for feature in range(m):
                    delta = 2 * sum(
                        residual[row - j] * increments[j][feature]
                        for j in range(row + 1)
                    )
                    need(
                        delta == approx[row][feature] - full[row][feature],
                        "residual cross-check",
                    )
                    need(
                        error[row][feature] <= bounds[row][feature],
                        "compression inequality",
                    )
            grad = [
                [
                    sum(
                        Fraction(2, n * m) * matrix[row][col] * approx[row][feature]
                        for row in range(n)
                    )
                    for feature in range(m)
                ]
                for col in range(n)
            ]
            expected = {
                "g_hat": (gh, [n]),
                "residual": (residual, [n]),
                "signed_fitted_weights": (weight, [n]),
                "L_hat": (sum(matrix, []), [n, n]),
                "D_hat": (sum(approx, []), [n, m]),
                "error": (sum(error, []), [n, m]),
                "B": (sum(bounds, []), [n, m]),
                "epsilon": ([epsilon], []),
                "analytic_input_gradient": (sum(grad, []), [n, m]),
            }
            for q, (values, shape) in expected.items():
                check_exact(root + "-exact-" + q, values, shape)
            verdict = all(value <= tau for row in bounds for value in row)
            qualifications[mode].append(verdict)
            epsilons[mode].append(str(epsilon))
            cells += n * m
        ranks = [
            (c["configuration"]["pole_count"], c["stable_id"])
            for c, good in zip(request["candidates"], qualifications[mode], strict=True)
            if good
        ]
        winners[mode] = min(ranks)[1] if ranks else None
    return {
        "qualifications": qualifications,
        "winners": winners,
        "epsilons": epsilons,
        "bound_cells_checked": cells,
        "complete_slots": sum(s["status"] == "complete" for s in slots.values()),
        "unobserved_slots": sum(s["status"] == "not_evaluated" for s in slots.values()),
        "artifact_records": len(artifacts),
        "scope": "base-evidence projection only; aggregate result not resolved",
    }
