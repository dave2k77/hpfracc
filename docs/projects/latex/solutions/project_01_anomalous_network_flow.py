"""Project 01 Reference Solution: Anomalous Flow in Modular Brain Networks.

Pure HPFRACC + JAX reference implementation demonstrating:
  [Part 1] Spectral-radius normalized 4-module synthetic connectome.
  [Part 2] Linear normalized-Laplacian fractional graph diffusion on a graded
           mesh, verified against exact eigenmode Mittag-Leffler decay.
  [Part 3] Nonlinear Wilson-Cowan pulse propagation across (alpha, g) via vmap
           and diffusive vs. normalized-Laplacian graph coupling comparison.
  [Part 4] Deterministic SVG export and runtime provenance capture.

Research software only; strictly model- and measurement-relative under
HPFRACC Domain Model Guardrails (no biological or clinical claims).
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

import hpfracc as hp  # noqa: E402


def mittag_leffler(z: Any, alpha: float, n_terms: int = 80) -> Any:
    """Evaluate E_alpha(z) via an 80-term float64 power series."""
    ks = jnp.arange(n_terms, dtype=jnp.float64)
    gammas = jnp.exp(jax.lax.lgamma(alpha * ks + 1.0))
    powers = z[..., None] ** ks
    return jnp.sum(powers / gammas, axis=-1)


def exact_linear_graph_flow(
    adj: Any,
    x0: Any,
    ts: Any,
    *,
    alpha: float,
    gamma: float,
    coupling: float,
) -> Any:
    """Analytical spectral eigenmode Mittag-Leffler solution on L_norm."""
    deg = jnp.sum(adj, axis=1)
    safe_deg = jnp.maximum(deg, 1e-12)
    inv_sqrt = jnp.where(deg > 0.0, 1.0 / jnp.sqrt(safe_deg), 0.0)
    ind = jnp.where(deg > 0.0, 1.0, 0.0)
    l_norm = (inv_sqrt[:, None] * adj * inv_sqrt[None, :]) - jnp.diag(ind)

    eigvals, eigvecs = jnp.linalg.eigh(l_norm)
    rates = -gamma + coupling * eigvals
    coeffs = eigvecs.T @ x0[:, 0]
    t_pow = ts[:, None] ** alpha
    modal = coeffs[None, :] * mittag_leffler(t_pow * rates[None, :], alpha)
    return (modal @ eigvecs.T)[..., None]


def run_project(output_dir: Path) -> dict[str, Any]:
    """Execute all four parts of Project 01 and return summary metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    k_conn, k_sim = jax.random.split(jax.random.PRNGKey(101), 2)

    # [Part 1] Build a 16-node, 4-module symmetric connectome (float64)
    conn = hp.brain.random_modular(
        n_nodes=16,
        n_modules=4,
        p_intra=0.70,
        p_inter=0.06,
        weight_intra=1.0,
        weight_inter=0.15,
        rng_key=k_conn,
        symmetric=True,
        normalize="spectral_radius",
        target_spectral_radius=1.0,
        dtype=jnp.float64,
    )
    print(
        f"[Part 1] Connectome: nodes={conn.n_nodes}, modules={conn.n_modules},"
        f" rho(W)={conn.spectral_radius:.4f}"
    )

    # [Part 2] Linear fractional graph diffusion vs. Mittag-Leffler modes
    def local_decay(t, state, params, *, rng_key=None, inputs=None):
        del t, rng_key, inputs
        return -params["gamma"] * state

    graph_dyn = hp.nn.GraphCoupledDynamics(
        local_dynamics=local_decay,
        connectivity=conn.adjacency,
        coupling_param="g",
        mode="normalized_laplacian",
        node_axis=0,
    )
    x0_lin = jnp.where(conn.module_ids == 0, 1.0, 0.0).astype(jnp.float64)[
        :, None
    ]
    t_end, n_steps = 2.0, 64
    gamma_val, g_val = 0.6, 0.5
    lin_params = {
        "gamma": jnp.asarray(gamma_val, dtype=jnp.float64),
        "g": jnp.asarray(g_val, dtype=jnp.float64),
    }

    linear_errors: dict[str, float] = {}
    print("\n[Part 2] Graded-Mesh Linear Graph Diffusion Verification:")
    for alpha_val in (0.55, 0.75, 0.95):
        r_grade = (2.0 - alpha_val) / alpha_val
        ts_graded = t_end * (
            jnp.linspace(0.0, 1.0, n_steps + 1, dtype=jnp.float64) ** r_grade
        )
        solver = hp.solvers.NonUniformPredictorCorrector(
            order=jnp.asarray(alpha_val, dtype=jnp.float64)
        )
        sim = hp.solvers.simulate(
            model=graph_dyn,
            ts=ts_graded,
            solver=solver,
            initial_state=x0_lin,
            params=lin_params,
        )
        exact = exact_linear_graph_flow(
            conn.adjacency,
            x0_lin,
            ts_graded,
            alpha=alpha_val,
            gamma=gamma_val,
            coupling=g_val,
        )
        max_err = float(jnp.max(jnp.abs(sim.latent_state - exact)))
        linear_errors[f"{alpha_val:.2f}"] = max_err
        print(
            f"  alpha={alpha_val:.2f} | grade r={r_grade:.3f} | "
            f"max_err={max_err:.3e}"
        )

    # [Part 3] Nonlinear Wilson-Cowan pulse propagation via jax.vmap over g
    node_model = hp.brain.FractionalWilsonCowan(connectivity=conn.adjacency)
    ts_wc = jnp.linspace(0.0, 6.0, 121, dtype=jnp.float64)
    dt_wc = float(ts_wc[1] - ts_wc[0])
    m0_mask = (conn.module_ids == 0).astype(jnp.float64)
    m3_mask = (conn.module_ids == 3).astype(jnp.float64)
    x0_wc = jnp.full((16, 2), 0.05, dtype=jnp.float64)
    stim_in = jnp.stack([0.95 * m0_mask, jnp.zeros_like(m0_mask)], axis=-1)

    wc_base = node_model.default_params(dtype=jnp.float64)
    wc_base["p_ext"] = jnp.asarray(0.45, dtype=jnp.float64)
    wc_base["c_ei"] = jnp.asarray(12.0, dtype=jnp.float64)
    g_grid = jnp.asarray([0.25, 0.75], dtype=jnp.float64)

    def run_wc_for_g(solver_obj, g_item):
        p = {**wc_base, "g": g_item}
        res = hp.solvers.simulate(
            model=node_model,
            ts=ts_wc,
            solver=solver_obj,
            initial_state=x0_wc,
            params=p,
            inputs=stim_in,
        )
        return res.latent_state[..., 0]

    sweep_metrics: list[dict[str, float]] = []
    traj_samples: dict[str, Any] = {}
    print("\n[Part 3] Nonlinear Wilson-Cowan Inter-Module Pulse Sweep:")
    for alpha_val in (0.60, 0.80, 0.95):
        wc_solver = hp.solvers.PredictorCorrector(
            dt=dt_wc,
            order=jnp.asarray(alpha_val, dtype=jnp.float64),
            weight_evaluation="stable",
        )
        e_batch = jax.vmap(
            lambda gi, slv=wc_solver: run_wc_for_g(slv, gi)
        )(g_grid)
        for idx, g_item in enumerate((0.25, 0.75)):
            e_tr = e_batch[idx]
            src_e = jnp.sum(e_tr * m0_mask[None, :], axis=1) / jnp.sum(m0_mask)
            dst_e = jnp.sum(e_tr * m3_mask[None, :], axis=1) / jnp.sum(m3_mask)
            dst_base = float(dst_e[0])
            dst_gain = float(jnp.max(dst_e) - dst_base)
            half_lvl = dst_base + 0.5 * dst_gain
            reached = jnp.where(dst_e >= half_lvl, ts_wc, ts_wc[-1])
            dst_thalf = float(jnp.min(reached))
            src_final = float(src_e[-1])
            row = {
                "alpha": alpha_val,
                "g": g_item,
                "dst_thalf": dst_thalf,
                "dst_gain": dst_gain,
                "dst_final": float(dst_e[-1]),
                "src_final": src_final,
            }
            sweep_metrics.append(row)
            print(
                f"  alpha={alpha_val:.2f}, g={g_item:.2f} | "
                f"t_half(M3)={dst_thalf:.2f} | gain(M3)={dst_gain:.4f} | "
                f"src_final={src_final:.4f}"
            )
            if abs(g_item - 0.75) < 1e-9:
                traj_samples[f"alpha={alpha_val:.2f}"] = dst_e

    # Compare diffusive vs. normalized_laplacian modes on GraphCoupledDynamics
    diff_modes = {}
    for mode_name in ("diffusive", "normalized_laplacian"):
        g_dyn = hp.nn.GraphCoupledDynamics(
            local_dynamics=local_decay,
            connectivity=conn.adjacency,
            coupling_strength=0.6,
            mode=mode_name,
            node_axis=0,
        )
        pc = hp.solvers.PredictorCorrector(
            dt=0.05, order=jnp.asarray(0.75, dtype=jnp.float64)
        )
        out = hp.solvers.simulate(
            model=g_dyn,
            ts=jnp.linspace(0.0, 3.0, 61, dtype=jnp.float64),
            solver=pc,
            initial_state=x0_lin,
            params={"gamma": jnp.asarray(0.4, dtype=jnp.float64)},
        ).latent_state
        dst_m3 = float(
            jnp.mean(out[-1, conn.module_ids == 3, 0])
        )
        diff_modes[mode_name] = dst_m3
    print(
        f"  Mode comparison M3(t=3.0): diffusive={diff_modes['diffusive']:.4f}"
        f" vs norm_laplacian={diff_modes['normalized_laplacian']:.4f}"
    )

    # [Part 4] Save deterministic SVG artifacts & runtime provenance
    prov = hp.config.current_provenance(
        config={"project": "project_01_anomalous_network_flow"}
    )
    hp.viz.plot_connectome(
        conn,
        title="Project 01 Synthetic 4-Module Connectome",
        provenance=prov,
    ).save(output_dir / "p01_connectome.svg")

    stacked = jnp.stack(
        [traj_samples[k] for k in sorted(traj_samples)], axis=-1
    )
    hp.viz.plot_trajectory(
        ts_wc,
        stacked,
        labels=sorted(traj_samples),
        title="Module 3 Excitatory Propagation Across Order (g=0.75)",
        xlabel="Time (model units)",
        ylabel="Mean E_M3(t)",
        provenance=prov,
    ).save(output_dir / "p01_module3_propagation.svg")

    summary = {
        "linear_max_errors": linear_errors,
        "wc_sweep": sweep_metrics,
        "mode_comparison": diff_modes,
        "provenance": prov.to_dict(),
    }
    (output_dir / "p01_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"\n[Part 4] Saved SVGs + summary JSON to {output_dir}")
    print("  Disclaimer:", conn.disclaimer[:78] + "...")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run HPFRACC Project 01 reference solution."
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.output_dir is None:
        with tempfile.TemporaryDirectory(prefix="hpfracc_p01_") as tmp:
            run_project(Path(tmp))
    else:
        run_project(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
