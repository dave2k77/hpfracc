"""Project 03 Reference Solution: Graded Meshes, Stiff Solvers & History Cost.

Pure HPFRACC + JAX reference implementation demonstrating:
  [Part 1] Weakly singular solution y(t) = 1 + t^alpha: uniform vs. Stynes
           graded mesh error and empirical convergence order 2 - alpha.
  [Part 2] Stiff fractional relaxation comparing explicit vs. implicit PECE
           with weight_evaluation direct/stable and AD vs. FD sensitivities.
  [Part 3] Long-horizon Caputo operator audit across full, fft, short_memory,
           legacy SOE, and scaled_tail SOE with pole selection.
  [Part 4] AdaptivePredictorCorrector zero-padding safety via valid_mask and
           deterministic benchmark SVG artifact export.

Research software only under HPFRACC Domain Model Guardrails.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

import hpfracc as hp  # noqa: E402


def central_fd(fn, x: float, eps: float = 1e-5) -> float:
    """Evaluate central finite difference (fn(x + eps) - fn(x - eps)) / 2eps."""
    return float((fn(x + eps) - fn(x - eps)) / (2.0 * eps))


def run_project(output_dir: Path) -> dict[str, Any]:
    """Execute all four parts of Project 03 and return quantitative summary."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # [Part 1] Weakly singular E_alpha(-lam t^alpha) vs. Stynes graded mesh
    alpha_sing = 0.45
    lam_sing = 1.5
    t_end = 1.0
    r_opt = (2.0 - alpha_sing) / alpha_sing

    def singular_rhs(t, y, params, *, rng_key=None, inputs=None):
        del t, params, rng_key, inputs
        return -lam_sing * y

    def exact_ml(ts_vals):
        ks = jnp.arange(90, dtype=jnp.float64)
        gam = jnp.exp(jax.lax.lgamma(alpha_sing * ks + 1.0))
        z = (-lam_sing * (ts_vals ** alpha_sing))[:, None]
        return jnp.sum((z ** ks) / gam, axis=-1)[:, None]

    y0_sing = jnp.asarray([1.0], dtype=jnp.float64)
    solver_nu = hp.solvers.NonUniformPredictorCorrector(
        order=jnp.asarray(alpha_sing, dtype=jnp.float64)
    )

    mesh_results: dict[str, list[dict[str, Any]]] = {
        "uniform": [],
        "graded": [],
    }
    print("[Part 1] Mittag-Leffler Decay E_0.45(-1.5 t^0.45) Convergence:")
    for label, r_exp in (("uniform", 1.0), ("graded", r_opt)):
        prev_err = None
        for n_steps in (32, 64, 128, 256):
            ts_m = t_end * (
                jnp.linspace(0.0, 1.0, n_steps + 1, dtype=jnp.float64) ** r_exp
            )
            res = hp.solvers.simulate(
                model=singular_rhs,
                ts=ts_m,
                solver=solver_nu,
                initial_state=y0_sing,
                params={},
            )
            exact = exact_ml(ts_m)
            max_err = float(jnp.max(jnp.abs(res.latent_state - exact)))
            eoc = (
                math.log2(prev_err / max_err)
                if prev_err is not None and max_err > 0.0
                else None
            )
            prev_err = max_err
            mesh_results[label].append(
                {"n": n_steps, "max_err": max_err, "eoc": eoc}
            )
            eoc_str = f"{eoc:.3f}" if eoc is not None else "  --- "
            print(
                f"  {label:<7} N={n_steps:>3d} | r={r_exp:.3f} | "
                f"max_err={max_err:.4e} | eoc={eoc_str}"
            )

    # [Part 2] Stiff decay: explicit vs. implicit PECE and AD vs. FD checks
    alpha_stiff = 0.70
    dt_stiff = 0.08
    ts_stiff = jnp.linspace(0.0, 1.6, 21, dtype=jnp.float64)

    def stiff_rhs(t, y, params, *, rng_key=None, inputs=None):
        del t, rng_key, inputs
        return -params["lam"] * y

    stiff_params = {"lam": jnp.asarray(15.0, dtype=jnp.float64)}
    exp_res = hp.solvers.simulate(
        model=stiff_rhs,
        ts=ts_stiff,
        solver=hp.solvers.PredictorCorrector(
            dt=dt_stiff, order=jnp.asarray(alpha_stiff, dtype=jnp.float64)
        ),
        initial_state=y0_sing,
        params=stiff_params,
    )
    imp_res = hp.solvers.simulate(
        model=stiff_rhs,
        ts=ts_stiff,
        solver=hp.solvers.ImplicitPredictorCorrector(
            dt=dt_stiff,
            order=jnp.asarray(alpha_stiff, dtype=jnp.float64),
            newton_iterations=4,
            weight_evaluation="stable",
        ),
        initial_state=y0_sing,
        params=stiff_params,
    )
    exp_y = exp_res.latent_state[:, 0]
    imp_y = imp_res.latent_state[:, 0]
    exp_min, exp_max, exp_end = (
        float(jnp.min(exp_y)),
        float(jnp.max(exp_y)),
        float(exp_y[-1]),
    )
    imp_min, imp_max, imp_end = (
        float(jnp.min(imp_y)),
        float(jnp.max(imp_y)),
        float(imp_y[-1]),
    )
    imp_diag = imp_res.solver_info.diagnostics
    imp_conv = bool(imp_diag["newton_converged"])
    imp_max_res = float(imp_diag["newton_max_scaled_residual"])

    def loss_lam(lam_val):
        slv = hp.solvers.ImplicitPredictorCorrector(
            dt=dt_stiff,
            order=jnp.asarray(alpha_stiff, dtype=jnp.float64),
            newton_iterations=4,
            weight_evaluation="stable",
        )
        tr = hp.solvers.simulate(
            model=stiff_rhs,
            ts=ts_stiff,
            solver=slv,
            initial_state=y0_sing,
            params={"lam": lam_val},
        ).latent_state
        return jnp.sum(tr ** 2)

    def loss_alpha(a_val):
        slv = hp.solvers.ImplicitPredictorCorrector(
            dt=dt_stiff,
            order=a_val,
            newton_iterations=4,
            weight_evaluation="stable",
        )
        tr = hp.solvers.simulate(
            model=stiff_rhs,
            ts=ts_stiff,
            solver=slv,
            initial_state=y0_sing,
            params=stiff_params,
        ).latent_state
        return jnp.sum(tr ** 2)

    ad_dlam = float(jax.grad(loss_lam)(jnp.asarray(15.0, dtype=jnp.float64)))
    fd_dlam = central_fd(lambda x: float(loss_lam(jnp.asarray(x))), 15.0)
    ad_da = float(jax.grad(loss_alpha)(jnp.asarray(0.70, dtype=jnp.float64)))
    fd_da = central_fd(lambda x: float(loss_alpha(jnp.asarray(x))), 0.70)

    print("\n[Part 2] Stiff Decay (lam=15, dt=0.08) Explicit vs. Implicit:")
    print(
        f"  Explicit: min={exp_min:+.4e}, max={exp_max:+.4e}, "
        f"y(T)={exp_end:+.4e}"
    )
    print(
        f"  Implicit: min={imp_min:+.4f}, max={imp_max:+.4f}, "
        f"y(T)={imp_end:+.4f} | newton_conv={imp_conv} | "
        f"max_res={imp_max_res:.2e}"
    )
    print(
        f"  Grad dL/dlam: AD={ad_dlam:.6f} vs FD={fd_dlam:.6f} "
        f"(rel={abs(ad_dlam - fd_dlam) / max(abs(fd_dlam), 1e-12):.2e})"
    )
    print(
        f"  Grad dL/da  : AD={ad_da:.6f} vs FD={fd_da:.6f} "
        f"(rel={abs(ad_da - fd_da) / max(abs(fd_da), 1e-12):.2e})"
    )

    # [Part 3] Long-horizon operator benchmark: full vs. fft vs. window vs. SOE
    alpha_op = 0.65
    sel = hp.ops.select_soe_poles(
        order=alpha_op, n_samples=1024, kernel="l1", tol=5e-3
    )
    print(
        f"\n[Part 3] Pole selection (n=1024, tol=5e-3): "
        f"selected_poles={sel.selected_poles}, "
        f"max_kernel_err={sel.selected_max_abs_error:.3e}"
    )

    configs = (
        ("full", {"history": "full"}),
        ("fft", {"history": "fft"}),
        ("short_mem_64", {"history": "short_memory", "window_steps": 64}),
        (
            "soe_legacy",
            {"history": "soe", "soe_fit": "legacy", "soe_poles": 12},
        ),
        (
            "soe_scaled",
            {
                "history": "soe",
                "soe_fit": "scaled_tail",
                "soe_poles": sel.selected_poles,
            },
        ),
    )

    op_bench: list[dict[str, Any]] = []
    for n_pts in (256, 512, 1024):
        ts_op = jnp.linspace(0.0, 2.0, n_pts, dtype=jnp.float64)
        dt_op = float(ts_op[1] - ts_op[0])
        sig = jnp.sin(1.7 * ts_op)[:, None]

        def make_eval(kw_dict, dt_step=dt_op):
            @jax.jit
            def _eval(x, a):
                return hp.ops.caputo(x, dt=dt_step, order=a, **kw_dict)

            @jax.jit
            def _grad_a(x, a):
                return jax.grad(
                    lambda aa: jnp.sum(_eval(x, aa) ** 2)
                )(a)

            return _eval, _grad_a

        a_jnp = jnp.asarray(alpha_op, dtype=jnp.float64)
        ref_fn, ref_g_fn = make_eval({"history": "full"})
        ref_val = ref_fn(sig, a_jnp).block_until_ready()
        ref_ga = float(ref_g_fn(sig, a_jnp).block_until_ready())

        for cfg_name, cfg_kw in configs:
            fn, g_fn = make_eval(cfg_kw)
            val = fn(sig, a_jnp).block_until_ready()
            ga = float(g_fn(sig, a_jnp).block_until_ready())
            t0 = time.perf_counter()
            for _ in range(5):
                fn(sig, a_jnp).block_until_ready()
            dt_ms = 1000.0 * (time.perf_counter() - t0) / 5.0
            fwd_err = float(jnp.max(jnp.abs(val - ref_val)))
            grad_err = abs(ga - ref_ga) / max(abs(ref_ga), 1e-12)
            row = {
                "n": n_pts,
                "method": cfg_name,
                "fwd_max_err": fwd_err,
                "grad_rel_err": grad_err,
                "jit_ms": dt_ms,
            }
            op_bench.append(row)
            if n_pts == 1024:
                print(
                    f"  n={n_pts} {cfg_name:<12} | fwd_err={fwd_err:.2e} | "
                    f"grad_rel={grad_err:.2e} | time={dt_ms:.3f} ms"
                )

    # [Part 4] AdaptivePredictorCorrector valid_mask handling & SVG benchmark
    adap_solver = hp.solvers.AdaptivePredictorCorrector(
        order=jnp.asarray(0.75, dtype=jnp.float64), rtol=1e-4, atol=1e-6
    )

    def soft_decay(t, y, params, *, rng_key=None, inputs=None):
        del t, params, rng_key, inputs
        return -1.2 * y

    adap_res = hp.solvers.simulate(
        model=soft_decay,
        ts=jnp.asarray([0.0, 2.0], dtype=jnp.float64),
        solver=adap_solver,
        initial_state=y0_sing,
        params={},
    )
    mask = adap_res.solver_info.diagnostics["valid_mask"]
    n_valid = int(sum(bool(v) for v in mask))
    t_last = float(adap_res.ts[n_valid - 1])
    y_last = float(adap_res.latent_state[n_valid - 1, 0])
    print(
        f"\n[Part 4] Adaptive PECE buffer={adap_res.latent_state.shape[0]} | "
        f"valid={n_valid} | final (t={t_last:.3f}, y={y_last:.4f})"
    )

    rows_1024 = [r for r in op_bench if r["n"] == 1024]
    prov = hp.config.current_provenance(
        config={"project": "project_03_graded_mesh_history_compression"}
    )
    hp.viz.plot_benchmark(
        labels=[r["method"] for r in rows_1024],
        values=[r["jit_ms"] for r in rows_1024],
        title="Caputo Operator JIT Runtime Comparison (n=1024, alpha=0.65)",
        ylabel="Time (ms)",
        provenance=prov,
    ).save(output_dir / "p03_operator_runtime.svg")

    summary = {
        "mesh_convergence": mesh_results,
        "stiff": {
            "explicit_min": exp_min,
            "explicit_max": exp_max,
            "explicit_final": exp_end,
            "implicit_min": imp_min,
            "implicit_final": imp_end,
            "newton_converged": imp_conv,
            "ad_dlam": ad_dlam,
            "fd_dlam": fd_dlam,
            "ad_dalpha": ad_da,
            "fd_dalpha": fd_da,
        },
        "soe_selection_1024": {
            "selected_poles": sel.selected_poles,
            "max_kernel_err": sel.selected_max_abs_error,
        },
        "operator_benchmark": op_bench,
        "adaptive": {
            "buffer_len": int(adap_res.latent_state.shape[0]),
            "valid": n_valid,
        },
    }
    (output_dir / "p03_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run HPFRACC Project 03 reference solution."
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.output_dir is None:
        with tempfile.TemporaryDirectory(prefix="hpfracc_p03_") as tmp:
            run_project(Path(tmp))
    else:
        run_project(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
