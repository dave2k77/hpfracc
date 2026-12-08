"""Construct STATIC/HYPOTHETICAL base-evidence projections, NOT worker runs.

No aggregate result is invented for mode-discordant qualifications. The packet's
production candidate specs retain null arrays. Hypothetical fit arrays appear
only inside explicitly labelled witness containers. Missing working/AD evidence
remains not_evaluated. This is not a complete conformant request export.
"""

import copy
import hashlib
import json
import struct
from fractions import Fraction as F
from pathlib import Path

CASE = "FIT-stacked-tau1-f32-GL"
LABEL = (
    "STATIC/HYPOTHETICAL BASE-EVIDENCE PROJECTION; "
    "NOT ACTUAL WORKER/PROCESS/FITTER OUTPUT"
)
SOURCE_PATH = (
    "docs/validation/audits/a2-preparation-2026-11-11/"
    "fit-stacked-representability-2026-11-14/builder.py"
)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    ).encode()


def sha(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def rat(value):
    value = F(value)
    return {"num": format(value.numerator, "x"), "den": format(value.denominator, "x")}


def exact(values, shape):
    return {"shape": shape, "values": [rat(x) for x in values]}


def raw(values, shape):
    data = struct.pack("<" + "f" * len(values), *values)
    return {
        "dtype": "float32",
        "shape": shape,
        "byte_order": "little",
        "layout": "C",
        "nbytes": len(data),
        "raw_hex": data.hex(),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def descriptor(payload):
    if "raw_hex" in payload:
        return {k: v for k, v in payload.items() if k != "raw_hex"}
    return {
        "shape": payload["shape"],
        "values_count": len(payload["values"]),
        "payload_sha256": sha(payload),
    }


def shared_math(input_array):
    data = bytes.fromhex(input_array["raw_hex"])
    assert hashlib.sha256(data).hexdigest() == input_array["sha256"]
    flat = [F(x) for x in struct.unpack("<" + "f" * (len(data) // 4), data)]
    x = [flat[i : i + 3] for i in range(0, len(flat), 3)]
    n = len(x)
    w, g = [F(1)], [F(1)]
    for k in range(1, n):
        w.append(w[-1] * (F(k - 1) - F(1, 2)) / k)
        g.append(g[-1] * (F(k) - F(1, 2)) / k)
    v = [[x[i][j] - (x[i - 1][j] if i else 0) for j in range(3)] for i in range(n)]
    d = [
        [2 * sum(w[k] * x[i - k][j] for k in range(i + 1)) for j in range(3)]
        for i in range(n)
    ]
    shared = {
        "w": exact(w, [n]),
        "g": exact(g, [n]),
        "v": exact(sum(v, []), [n, 3]),
        "D": exact(sum(d, []), [n, 3]),
    }
    return x, v, g, d, shared


def fitted_math(x, v, g, d, coefficients, rhos):
    n = len(x)
    powers = [F(1)] * len(rhos)
    gh = [F(1)]
    for _ in range(1, n):
        gh.append(sum(c * power for c, power in zip(coefficients, powers, strict=True)))
        powers = [power * rho for power, rho in zip(powers, rhos, strict=True)]
    residual = [a - b for a, b in zip(gh, g, strict=True)]
    epsilon = max(map(abs, residual))
    wh = [gh[0]] + [gh[k] - gh[k - 1] for k in range(1, n)]
    matrix = [[2 * wh[i - j] if j <= i else F(0) for j in range(n)] for i in range(n)]
    dh = [
        [2 * sum(gh[k] * v[i - k][j] for k in range(i + 1)) for j in range(3)]
        for i in range(n)
    ]
    error = [[abs(dh[i][j] - d[i][j]) for j in range(3)] for i in range(n)]
    bounds = [
        [2 * epsilon * sum(abs(v[k][j]) for k in range(i)) for j in range(3)]
        for i in range(n)
    ]
    gradient = [
        [F(2, n * 3) * sum(matrix[i][k] * dh[i][j] for i in range(n)) for j in range(3)]
        for k in range(n)
    ]
    return {
        "g_hat": exact(gh, [n]),
        "residual": exact(residual, [n]),
        "signed_fitted_weights": exact(wh, [n]),
        "L_hat": exact(sum(matrix, []), [n, n]),
        "D_hat": exact(sum(dh, []), [n, 3]),
        "error": exact(sum(error, []), [n, 3]),
        "B": exact(sum(bounds, []), [n, 3]),
        "epsilon": exact([epsilon], []),
        "analytic_input_gradient": exact(sum(gradient, []), [n, 3]),
    }


def build_pair(inputs):
    inputs = Path(inputs)
    fixtures = json.loads((inputs / "fixtures.json").read_text())
    protocol = json.loads((inputs / "protocol.json").read_text())
    case = next(c for c in fixtures["cases"] if c["case_id"] == CASE)
    refs = case["request"]["candidate_refs"]
    request = {
        k: copy.deepcopy(v)
        for k, v in case["request"].items()
        if not k.endswith("_ref") and k != "candidate_refs"
    }
    request.update(
        record_type="request",
        request_id=CASE,
        case_id=CASE,
        policy_id=protocol["protocol_id"],
        packet_manifest_sha256=hashlib.sha256(
            (inputs / "packet-manifest.json").read_bytes()
        ).hexdigest(),
        input=copy.deepcopy(fixtures["arrays"][case["request"]["input_ref"]]),
        caps=copy.deepcopy(protocol["caps"]),
        candidates=[],
    )
    for ref in refs:
        spec = {
            k: copy.deepcopy(v)
            for k, v in fixtures["candidates"][ref].items()
            if not k.endswith("_ref")
        }
        spec.update(record_type="candidate_spec", rhos=None, coefficients=None)
        request["candidates"].append(spec)
    host_source = {
        "repo_path": SOURCE_PATH,
        "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    fit_source = protocol["future_real_fitter"]["source"]
    sources = [fit_source, host_source]
    inventory = []
    for entry in case["required_evidence_slots"]:
        row = {k: v for k, v in entry.items() if k != "initial_status"}
        row["candidate_id"] = (
            refs[row["candidate_index"]] if row["candidate_index"] is not None else None
        )
        inventory.append(row)
    comparisons = []
    for row in case["required_working_comparisons"]:
        i = row["candidate_index"]
        comparisons.append(
            {
                k: row[k]
                for k in (
                    "comparison_id",
                    "candidate_index",
                    "policy_id",
                    "a_slot_id",
                    "reference_slot_id",
                )
            }
            | {"candidate_id": refs[i] if i is not None else None}
        )
    checks = []
    for row in case["required_fit_identity_checks"]:
        checks.append(
            {
                k: row[k]
                for k in (
                    "check_id",
                    "candidate_index",
                    "mode",
                    "branch",
                    "reference_branch",
                    "comparison",
                )
            }
            | {"candidate_id": refs[row["candidate_index"]]}
        )
    bundle = {
        "record_type": "input_bundle",
        "request": request,
        "sources": sources,
        "required_slots": inventory,
        "raw_request_utf8_hex": "",
        "raw_request_sha256": sha(request),
        "candidate_ids": refs,
        "candidate_occurrences": [
            {"candidate_index": i, "candidate_id": r} for i, r in enumerate(refs)
        ],
        "required_comparisons": comparisons,
        "required_binding_checks": checks,
    }
    launch = {
        "record_type": "launch_receipt",
        "run_id": "HYPOTHETICAL",
        "process_id": "HYPOTHETICAL",
        "case_id": CASE,
        "request_id": CASE,
        "input_bundle_sha256": sha(bundle),
        "command": ["STATIC-HYPOTHETICAL-NOT-EXECUTED"],
        "pid": 1,
        "launch_monotonic_ns": 1,
        "status": "launched",
        "barrier": "not_used",
        "sources": sources,
    }
    x, v, g, d, shared = shared_math(request["input"])
    scalars = fixtures["working_scalars"]["float32"]
    result = []
    for variant in ("agreeing", "nonwinner-discordant"):
        artifacts = {
            "input-bundle.json": copy.deepcopy(bundle),
            "records/request.json": copy.deepcopy(request),
            "records/launch.json": copy.deepcopy(launch),
        }
        for row in inventory:
            slot = copy.deepcopy(row) | {
                "record_type": "slot",
                "case_id": CASE,
                "status": "not_evaluated",
                "reason": "not_evaluated",
                "reasons": ["not_evaluated"],
                "raw_array": None,
                "exact_array": None,
                "producer_binding_sha256": None,
            }
            artifacts[f"arrays/{row['slot_id']}.json"] = slot

        def publish(
            binding_id,
            mode,
            index,
            payloads,
            producer,
            configuration,
            artifacts=artifacts,
        ):
            binding = {
                "record_type": "producer_binding",
                "binding_id": binding_id,
                "run_id": "HYPOTHETICAL",
                "process_id": "HYPOTHETICAL",
                "invocation_id": binding_id,
                "observation_id": binding_id,
                "case_id": CASE,
                "request_id": CASE,
                "candidate_id": refs[index] if index is not None else None,
                "candidate_index": index,
                "input_bundle_sha256": sha(bundle),
                "packet_manifest_sha256": request["packet_manifest_sha256"],
                "launch_receipt_sha256": sha(launch),
                "policy_id": protocol["protocol_id"],
                "mode": mode,
                "branch": "base",
                "configuration": configuration,
                "producer": producer,
                "sources": sources,
                "input": descriptor(request["input"]),
                "alpha": descriptor(scalars["alpha"]),
                "dt": descriptor(scalars["dt"]),
                "h": None,
                "direction": None,
                "returned": [
                    {
                        "slot_id": sid,
                        "quantity": artifacts[f"arrays/{sid}.json"]["quantity"],
                        "descriptor": descriptor(p),
                    }
                    for sid, p in payloads.items()
                ],
            }
            artifacts[f"records/binding-{binding_id}.json"] = binding
            for sid, payload in payloads.items():
                slot = artifacts[f"arrays/{sid}.json"]
                slot.update(
                    status="complete",
                    reason="none",
                    reasons=["none"],
                    producer_binding_sha256=sha(binding),
                )
                slot["raw_array" if "raw_hex" in payload else "exact_array"] = payload

        host_configuration = {
            k: request[k]
            for k in ("operator", "alpha", "dt", "grid", "lower_terminal", "prehistory")
        } | {"n": 17, "history": "host_exact"}
        host = {
            "kind": "host_exact",
            "entrypoint": "STATIC-HYPOTHETICAL-exact-construction",
            "source": host_source,
            "policy_id": protocol["protocol_id"],
            "backend": "host",
            "mode": "shared",
        }
        publish(
            "shared-exact",
            "shared",
            None,
            {f"S-X-{q}": a for q, a in shared.items()},
            host,
            host_configuration,
        )
        for mode in ("eager", "jit"):
            for index, spec in enumerate(request["candidates"]):
                poles = spec["configuration"]["pole_count"]
                if poles == 2:
                    coefficients, rhos = [F(1, 4)] * 2, [F(1, 2), F(7, 8)]
                elif poles == 4 and mode == "jit" and variant == "nonwinner-discordant":
                    coefficients, rhos = [F(1, 8)] * 4, [F(1, 2)] * 2 + [F(7, 8)] * 2
                else:
                    coefficients, rhos = [F(0)] * poles, [F(1, 2)] * poles
                raw_payloads = {
                    "input": request["input"],
                    "alpha": scalars["alpha"],
                    "dt": scalars["dt"],
                    "rhos": raw(rhos, [poles]),
                    "coefficients": raw(coefficients, [poles]),
                }
                call = spec["producer_call"]
                producer = {
                    k: call[k] for k in ("entrypoint", "source", "lock_sha256", "x64")
                }
                producer.update(
                    kind="actual_fitter",
                    policy_id=protocol["protocol_id"],
                    iterations=400,
                    rate_grid=protocol["future_real_fitter"]["rate_grid"],
                    backend="cpu",
                    working_dtype="float32",
                    jax_version="HYPOTHETICAL-NOT-OBSERVED",
                    device_class="HYPOTHETICAL-NOT-OBSERVED",
                    mode=mode,
                )
                publish(
                    f"{mode}-{index}-base",
                    mode,
                    index,
                    {f"{mode}-{index}-base-{q}": a for q, a in raw_payloads.items()},
                    producer,
                    spec["configuration"],
                )
                exact_payloads = fitted_math(x, v, g, d, coefficients, rhos)
                publish(
                    f"{mode}-{index}-exact",
                    mode,
                    index,
                    {f"{mode}-{index}-exact-{q}": a for q, a in exact_payloads.items()},
                    host | {"mode": mode},
                    spec["configuration"],
                )
        result.append(
            {
                "label": LABEL,
                "variant": variant,
                "scope": (
                    "BASE EVIDENCE ONLY; no aggregate result, observation-completion, "
                    "process-finalization or resource-admission claim"
                ),
                "artifacts": artifacts,
                "artifact_sha256": {
                    path: sha(body) for path, body in artifacts.items()
                },
            }
        )
    return result
