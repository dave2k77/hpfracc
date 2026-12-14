"""Project 04 Reference Solution: Neural FODE/FSDE vs. Caputo fPINN.

Pure HPFRACC + JAX reference implementation demonstrating:
  [Part 1] Track A: Grey-box NeuralFODE + GraphCoupledDynamics recovering
           coupling g and missing nonlinear local MLP + .npz checkpointing.
  [Part 2] Track B: Stochastic NeuralFSDE trained via ensemble_moment_loss
           to recover fractional Ornstein-Uhlenbeck drift and diffusion scale.
  [Part 3] Track C: Solver-free Caputo ansatz_pinn_loss (fft vs. full) and
           in-window vs. out-of-window extrapolation against NeuralFODE.
  [Part 4] Deterministic trajectory comparison SVG export.

Research software only under HPFRACC Domain Model Guardrails.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

import hpfracc as hp


def build_ring_connectome(n_nodes: int = 4) -> Any:
    """Create a normalized symmetric cyclic + next-nearest connectome."""
    w = jnp.zeros((n_nodes, n_nodes), dtype=jnp.float32)
    for i in range(n_nodes):
        w = w.at[i, (i + 1) % n_nodes].set(1.0)
        w = w.at[(i + 1) % n_nodes, i].set(1.0)
    return w


def mlp_apply(x: Any, p: dict[str, Any]) -> Any:
    """Tiny pure-JAX 1-hidden-layer tanh MLP (1 -> 8 -> 1)."""
    h = jnp.tanh(x @ p["w1"] + p["b1"])
    return h @ p["w2"] + p["b2"]


def run_project(output_dir: Path) -> dict[str, Any]:
    """Execute all four parts of Project 04 and return summary metrics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    k_mlp, k_noise, k_fsde, k_tr = jax.random.split(jax.random.PRNGKey(404), 4)

    # [Part 1] Track A: Grey-box NeuralFODE + GraphCoupledDynamics
    alpha_f = jnp.asarray(0.75, dtype=jnp.float32)
    ts_full = jnp.linspace(0.0, 3.2, 65, dtype=jnp.float32)
    ts_train = ts_full[:41]  # t in [0.0, 2.0]
    dt = float(ts_full[1] - ts_full[0])
    adj = build_ring_connectome(4)
    u_drive = jnp.array([[0.35], [0.10], [-0.15], [0.20]], dtype=jnp.float32)
    y0_graph = jnp.array([[1.0], [0.2], [-0.3], [0.5]], dtype=jnp.float32)

    def true_local(t, s, params, *, rng_key=None, inputs=None):
        del t, params, rng_key, inputs
        return -0.8 * s - 0.6 * jnp.tanh(1.5 * s) + u_drive

    true_dyn = hp.nn.GraphCoupledDynamics(
        local_dynamics=true_local,
        connectivity=adj,
        coupling_param="g",
        mode="normalized_laplacian",
        node_axis=0,
    )
    fode_solver = hp.solvers.PredictorCorrector(
        dt=dt, order=alpha_f, weight_evaluation="stable"
    )
    true_full = hp.nn.NeuralFODE(true_dyn, fode_solver)(
        ts=ts_full,
        initial_state=y0_graph,
        params={"g": jnp.asarray(0.65, dtype=jnp.float32)},
    ).latent_state
    y_train_noisy = true_full[:41] + 0.015 * jax.random.normal(
        k_noise, true_full[:41].shape, dtype=jnp.float32
    )

    def learned_local(t, s, params, *, rng_key=None, inputs=None):
        del t, rng_key, inputs
        return -0.8 * s + mlp_apply(s, params) + u_drive

    grey_dyn = hp.nn.GraphCoupledDynamics(
        local_dynamics=learned_local,
        connectivity=adj,
        coupling_param="g",
        mode="normalized_laplacian",
        node_axis=0,
    )
    grey_model = hp.nn.NeuralFODE(grey_dyn, fode_solver)

    init_a = {
        "g": jnp.asarray(0.15, dtype=jnp.float32),
        "w1": 0.2 * jax.random.normal(k_mlp, (1, 8), dtype=jnp.float32),
        "b1": jnp.zeros((8,), dtype=jnp.float32),
        "w2": jnp.zeros((8, 1), dtype=jnp.float32),
        "b2": jnp.zeros((1,), dtype=jnp.float32),
    }

    def track_a_loss(params):
        reg = 1e-4 * (jnp.sum(params["w1"] ** 2) + jnp.sum(params["w2"] ** 2))
        return reg + hp.train.trajectory_loss(
            grey_model,
            ts=ts_train,
            initial_state=y0_graph,
            params=params,
            target=y_train_noisy,
        )

    cb_hist = hp.train.HistoryCallback()
    cb_nan = hp.train.NaNGuardCallback()
    cb_early = hp.train.EarlyStopping(patience=35, min_delta=1e-6)
    res_a = hp.train.Trainer(
        track_a_loss,
        hp.train.adam(learning_rate=0.03, grad_clip_norm=1.0),
        callbacks=(cb_hist, cb_nan, cb_early),
    ).fit(init_a, n_steps=160)

    ckpt_path = hp.train.save_checkpoint(
        output_dir / "p04_fode_ckpt.npz",
        res_a.best_params,
        step=res_a.best_step,
        loss=float(res_a.best_loss),
    )
    loaded = hp.train.load_checkpoint(ckpt_path)
    ckpt_diff = float(
        jnp.max(jnp.abs(loaded.params["g"] - res_a.best_params["g"]))
    )
    pred_full = grey_model(
        ts=ts_full, initial_state=y0_graph, params=loaded.params
    ).latent_state
    train_rmse = float(
        jnp.sqrt(jnp.mean((pred_full[:41] - true_full[:41]) ** 2))
    )
    extrap_rmse = float(
        jnp.sqrt(jnp.mean((pred_full[41:] - true_full[41:]) ** 2))
    )
    g_rec = float(loaded.params["g"])
    print(
        f"[Part 1] Track A NeuralFODE: g={g_rec:.4f} (true 0.6500) | "
        f"train_rmse={train_rmse:.4f} | extrap_rmse={extrap_rmse:.4f} | "
        f"ckpt_diff={ckpt_diff:.1e}"
    )

    # [Part 2] Track B: Stochastic NeuralFSDE moment-matching
    ts_sde = jnp.linspace(0.0, 1.6, 33, dtype=jnp.float32)
    dt_sde = float(ts_sde[1] - ts_sde[0])
    sde_solver = hp.solvers.PredictorCorrector(
        dt=dt_sde, order=jnp.asarray(0.75, dtype=jnp.float32)
    )

    def sde_drift(t, s, params, *, rng_key=None, inputs=None):
        del t, rng_key, inputs
        return -jnp.exp(params["log_lam"]) * s

    def sde_diff(t, s, params, *, rng_key=None, inputs=None):
        del t, rng_key, inputs
        return jnp.full_like(s, jnp.exp(params["log_sig"]))

    fsde = hp.nn.NeuralFSDE(sde_drift, sde_diff, sde_solver)
    y0_sde = jnp.asarray([1.0], dtype=jnp.float32)
    true_sde = {"log_lam": jnp.log(1.1), "log_sig": jnp.log(0.22)}
    ens = fsde.ensemble(
        ts=ts_sde,
        initial_state=y0_sde,
        params=true_sde,
        rng_key=k_fsde,
        n_trajectories=64,
    ).latent_state
    target_mean = jnp.mean(ens, axis=1)
    target_var = jnp.var(ens, axis=1)

    def track_b_loss(params, rng_key):
        return hp.train.ensemble_moment_loss(
            fsde,
            ts=ts_sde,
            initial_state=y0_sde,
            params=params,
            target_mean=target_mean,
            target_var=target_var,
            rng_key=rng_key,
            n_trajectories=32,
            var_weight=2.0,
        )

    res_b = hp.train.Trainer(
        track_b_loss, hp.train.adam(0.04), stochastic=True
    ).fit(
        {
            "log_lam": jnp.asarray(0.4, dtype=jnp.float32),
            "log_sig": jnp.asarray(-0.9, dtype=jnp.float32),
        },
        n_steps=90,
        rng_key=k_tr,
    )
    lam_rec = float(jnp.exp(res_b.best_params["log_lam"]))
    sig_rec = float(jnp.exp(res_b.best_params["log_sig"]))
    print(
        f"\n[Part 2] Track B NeuralFSDE: lam={lam_rec:.4f} (true 1.1000) | "
        f"sig={sig_rec:.4f} (true 0.2200) | best_loss={res_b.best_loss:.3e}"
    )

    # [Part 3] Track C: Solver-free Caputo ansatz fPINN vs. NeuralFODE
    def scalar_true(t, s, params, *, rng_key=None, inputs=None):
        del t, params, rng_key, inputs
        return -0.8 * s - 0.6 * jnp.tanh(1.5 * s) + 0.45

    y0_1d = jnp.asarray([1.0], dtype=jnp.float32)
    ref_1d = hp.nn.NeuralFODE(scalar_true, fode_solver)(
        ts=ts_full, initial_state=y0_1d, params={}
    ).latent_state
    obs_idx = jnp.asarray([0, 10, 20, 30, 40], dtype=jnp.int32)
    obs_vals = ref_1d[obs_idx]

    def power_ansatz(t, p):
        u = t / 2.0
        poly = p["c0"] + u * (p["c1"] + u * (p["c2"] + u * p["c3"]))
        return (1.0 + (u ** 0.75) * poly)[:, None]

    pinn_metrics: dict[str, dict[str, float]] = {}
    pinn_preds: dict[str, Any] = {}
    print("\n[Part 3] Track C Solver-Free Caputo Ansatz fPINN (fft vs. full):")
    for hist in ("fft", "full"):
        def pinn_loss(p, history_mode=hist):
            return hp.nn.ansatz_pinn_loss(
                power_ansatz,
                ts_train,
                scalar_true,
                p,
                order=alpha_f,
                initial_condition=y0_1d,
                observations=obs_vals,
                obs_indices=obs_idx,
                ic_weight=5.0,
                obs_weight=10.0,
                residual_weight=1.0,
                history=history_mode,
                exclude_initial=True,
            )

        init_c = {
            k: jnp.asarray(0.0, dtype=jnp.float32)
            for k in ("c0", "c1", "c2", "c3")
        }
        p_fit = hp.train.Trainer(pinn_loss, hp.train.adam(0.05)).fit(
            init_c,
            n_steps=180,
        )
        pred_1d = power_ansatz(ts_full, p_fit.best_params)
        in_err = float(jnp.sqrt(jnp.mean((pred_1d[:41] - ref_1d[:41]) ** 2)))
        ex_err = float(jnp.sqrt(jnp.mean((pred_1d[41:] - ref_1d[41:]) ** 2)))
        pinn_metrics[hist] = {"in_rmse": in_err, "extrap_rmse": ex_err}
        pinn_preds[hist] = pred_1d[:, 0]
        print(
            f"  history={hist:<4} | in_window_rmse={in_err:.4f} | "
            f"extrap_rmse={ex_err:.4f}"
        )

    # [Part 4] Save deterministic comparison SVG
    prov = hp.config.current_provenance(
        config={"project": "project_04_sciml_neural_fode_fpinn"}
    )
    hp.viz.plot_trajectory(
        ts_full,
        jnp.stack([true_full[:, 0, 0], pred_full[:, 0, 0]], axis=-1),
        labels=["True Node 0", "Grey-Box NeuralFODE Node 0"],
        title="Grey-Box NeuralFODE Train (t<=2.0) & Extrapolation (t>2.0)",
        xlabel="Time",
        ylabel="State y_0(t)",
        provenance=prov,
    ).save(output_dir / "p04_fode_extrapolation.svg")

    out = {
        "track_a": {
            "g_recovered": g_rec,
            "train_rmse": train_rmse,
            "extrap_rmse": extrap_rmse,
            "nan_triggered": cb_nan.triggered,
        },
        "track_b": {
            "lambda_recovered": lam_rec,
            "sigma_recovered": sig_rec,
            "best_loss": float(res_b.best_loss),
        },
        "track_c": pinn_metrics,
    }
    (output_dir / "p04_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run HPFRACC Project 04 reference solution."
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.output_dir is None:
        with tempfile.TemporaryDirectory(prefix="hpfracc_p04_") as tmp:
            run_project(Path(tmp))
    else:
        run_project(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
