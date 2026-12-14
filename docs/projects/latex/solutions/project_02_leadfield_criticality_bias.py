"""Project 02 Reference Solution: Lead-Field Bias in Synthetic EEG Criticality.

Pure HPFRACC + JAX reference implementation demonstrating:
  [Part 1] 12-node modular Wilson-Cowan phantom with localized vs. broad
           zero-mean linear lead-field operators and condition numbers.
  [Part 2] Multi-regime synthetic dataset synthesis and pickle-free .npz + JSON
           persistence roundtrip verification.
  [Part 3] Criticality report comparison across source vs. sensor spaces plus
           short-series degenerate-signal negative control (valid=False).
  [Part 4] Sensitivity sweep over (alpha, dt) under Domain Model Guardrails and
           deterministic SVG visualization exports.

Research software only; no biological, clinical, or diagnostic claims.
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


def condition_number(mat: Any) -> float:
    """Compute subspace condition number on non-nullspace reference modes."""
    svals = jnp.linalg.svd(mat, compute_uv=False)
    # Zero-mean average reference removes 1 degree of freedom (s[-1] = 0).
    return float(svals[0] / jnp.maximum(svals[-2], 1e-8))


def make_phantom(connectome, lead_field, sigma: float = 0.045):
    """Assemble PhantomBrain with additive Gaussian latent diffusion."""
    node_model = hp.brain.FractionalWilsonCowan(connectivity=connectome)

    def diffusion(t, state, params, *, rng_key=None, inputs=None):
        del t, rng_key, inputs
        return jnp.full_like(state, params.get("sigma", sigma))

    return hp.brain.PhantomBrain(
        connectome=connectome,
        node_model=node_model,
        observation=lead_field,
        diffusion=diffusion,
    )


def build_regimes() -> tuple[hp.data.RegimeSpec, ...]:
    """Build calibrated multi-regime specifications with alpha=0.80 fixed."""
    return (
        hp.data.RegimeSpec(
            name="subcritical",
            params={"g": 0.20, "p_ext": -0.20, "c_ei": 12.0, "sigma": 0.045},
            order=0.80,
            initial_e=0.10,
            initial_i=0.10,
        ),
        hp.data.RegimeSpec(
            name="near_critical",
            params={"g": 0.45, "p_ext": 0.30, "c_ei": 12.0, "sigma": 0.045},
            order=0.80,
            initial_e=0.12,
            initial_i=0.10,
        ),
        hp.data.RegimeSpec(
            name="supercritical",
            params={"g": 1.35, "p_ext": 0.30, "c_ei": 12.0, "sigma": 0.045},
            order=0.80,
            initial_e=0.15,
            initial_i=0.10,
        ),
    )


def summarize_regime(
    signals: Any, *, dt: float, rng_key: Any
) -> dict[str, Any]:
    """Evaluate CriticalityReport per trial after discarding initial burn-in."""
    metric_names = ("psd_slope", "dfa", "avalanche", "branching_ratio")
    vals: dict[str, list[float]] = {m: [] for m in metric_names}
    first_intervals: dict[str, Any] = {}
    steady = signals[:, 40:, :]
    for t_idx in range(steady.shape[0]):
        rep = hp.metrics.criticality.report(
            steady[t_idx],
            dt=dt,
            rng_key=jax.random.fold_in(rng_key, t_idx),
            avalanche_threshold=1.50,
            min_avalanches=3,
            n_bootstrap=100,
        )
        if t_idx == 0:
            first_intervals = rep.interval_estimates
        for m in metric_names:
            est = rep.estimates[m]
            if est.valid and est.point is not None:
                vals[m].append(float(est.point))
    out: dict[str, Any] = {
        m: (sum(vals[m]) / len(vals[m])) if vals[m] else None
        for m in metric_names
    }
    out["intervals"] = first_intervals
    out["valid_flags"] = {m: bool(vals[m]) for m in metric_names}
    return out


def run_project(output_dir: Path) -> dict[str, Any]:
    """Execute all four parts of Project 02 and return quantitative summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    k_conn, k_loc, k_brd, k_gen, k_met = jax.random.split(
        jax.random.PRNGKey(202), 5
    )

    # [Part 1] Modular connectome + localized vs. broad lead-field projections
    conn = hp.brain.random_modular(
        n_nodes=12,
        n_modules=3,
        p_intra=0.65,
        p_inter=0.10,
        rng_key=k_conn,
        normalize="spectral_radius",
        target_spectral_radius=1.0,
    )
    lead_local = hp.observe.LinearLeadField.synthetic(
        n_channels=8,
        n_nodes=12,
        rng_key=k_loc,
        spatial_scale=0.16,
        zero_mean_reference=True,
    )
    lead_broad = hp.observe.LinearLeadField.synthetic(
        n_channels=8,
        n_nodes=12,
        rng_key=k_brd,
        spatial_scale=0.95,
        zero_mean_reference=True,
    )
    k_loc_num = condition_number(lead_local.matrix)
    k_brd_num = condition_number(lead_broad.matrix)
    print(
        f"[Part 1] Lead-field condition numbers (8x12): "
        f"localized kappa={k_loc_num:.2f}, broad kappa={k_brd_num:.2f}"
    )

    # [Part 2] Multi-regime generation and pickle-free dataset roundtrip
    ts = jnp.linspace(0.0, 24.0, 401, dtype=jnp.float32)
    dt = float(ts[1] - ts[0])
    solver = hp.solvers.PredictorCorrector(
        dt=dt, order=jnp.asarray(0.80, dtype=jnp.float32)
    )
    regimes = build_regimes()
    ds_local = hp.data.generate_synthetic_eeg(
        make_phantom(conn, lead_local),
        ts=ts,
        solver=solver,
        regimes=regimes,
        trials_per_regime=3,
        rng_key=k_gen,
        stochastic=True,
        observation_noise_scale=0.015,
    )
    ds_broad = hp.data.generate_synthetic_eeg(
        make_phantom(conn, lead_broad),
        ts=ts,
        solver=solver,
        regimes=regimes,
        trials_per_regime=3,
        rng_key=k_gen,
        stochastic=True,
        observation_noise_scale=0.015,
    )
    npz_path = output_dir / "p02_broad_dataset.npz"
    hp.data.save_synthetic_dataset(npz_path, ds_broad)
    reloaded = hp.data.load_synthetic_dataset(npz_path)
    roundtrip_err = float(jnp.max(jnp.abs(reloaded.signals - ds_broad.signals)))
    print(
        f"\n[Part 2] Dataset shape={ds_broad.signals.shape} | "
        f".npz roundtrip max_err={roundtrip_err:.2e}"
    )

    # [Part 3] Source-space vs. localized vs. broad criticality audit
    print("\n[Part 3] Source vs. Sensor Criticality Report (alpha=0.80):")
    regime_table: dict[str, dict[str, Any]] = {}
    labels_np = list(ds_local.regime_labels)
    for idx_r, reg_spec in enumerate(regimes):
        mask = jnp.asarray([lbl == reg_spec.name for lbl in labels_np])
        src_sigs = ds_local.latent_states[mask][..., 0]
        loc_sigs = ds_local.signals[mask]
        brd_sigs = ds_broad.signals[mask]

        k_s, k_l, k_b = jax.random.split(jax.random.fold_in(k_met, idx_r), 3)
        src_rep = summarize_regime(src_sigs, dt=dt, rng_key=k_s)
        loc_rep = summarize_regime(loc_sigs, dt=dt, rng_key=k_l)
        brd_rep = summarize_regime(brd_sigs, dt=dt, rng_key=k_b)
        regime_table[reg_spec.name] = {
            "source": src_rep,
            "localized": loc_rep,
            "broad": brd_rep,
        }
        print(f"  Regime: {reg_spec.name}")
        for tag, row in (
            ("source   ", src_rep),
            ("localized", loc_rep),
            ("broad    ", brd_rep),
        ):
            print(
                f"    {tag}: psd={row['psd_slope']} | "
                f"dfa={row['dfa']} | aval={row['avalanche']} | "
                f"br={row['branching_ratio']} | valid={row['valid_flags']}"
            )

    # Negative control: degenerate short/constant series must return valid=False
    const_sig = jnp.ones((10, 4), dtype=jnp.float32)
    neg_rep = hp.metrics.criticality.report(const_sig, dt=dt)
    neg_valid = {k: v.valid for k, v in neg_rep.estimates.items()}
    print(f"  Negative control (10-step constant): valid={neg_valid}")

    # [Part 4] Guardrail sensitivity sweep across alpha and dt + SVG export
    nc_spec = regimes[1]
    sens_rows: list[dict[str, Any]] = []
    print("\n[Part 4] Guardrail Sensitivity Check (near_critical broad lead):")
    for a_val in (0.65, 0.80, 0.92):
        for dt_val in (0.06, 0.12):
            n_t = int(round(24.0 / dt_val)) + 1
            ts_s = jnp.linspace(0.0, 24.0, n_t, dtype=jnp.float32)
            slv_s = hp.solvers.PredictorCorrector(
                dt=dt_val, order=jnp.asarray(a_val, dtype=jnp.float32)
            )
            sens_spec = hp.data.RegimeSpec(
                name=nc_spec.name,
                params=nc_spec.params,
                order=a_val,
                initial_e=nc_spec.initial_e,
                initial_i=nc_spec.initial_i,
                initial_jitter=nc_spec.initial_jitter,
            )
            sub_ds = hp.data.generate_synthetic_eeg(
                make_phantom(conn, lead_broad),
                ts=ts_s,
                solver=slv_s,
                regimes=(sens_spec,),
                trials_per_regime=3,
                rng_key=k_gen,
                stochastic=True,
                observation_noise_scale=0.015,
            )
            rep_s = summarize_regime(sub_ds.signals, dt=dt_val, rng_key=k_met)
            sens_rows.append(
                {
                    "alpha": a_val,
                    "dt": dt_val,
                    "psd_slope": rep_s["psd_slope"],
                    "dfa": rep_s["dfa"],
                    "branching_ratio": rep_s["branching_ratio"],
                }
            )
            print(
                f"  alpha={a_val:.2f}, dt={dt_val:.2f} -> "
                f"psd={rep_s['psd_slope']:.3f}, dfa={rep_s['dfa']:.3f}, "
                f"br={rep_s['branching_ratio']:.3f}"
            )

    # Export spectrum & benchmark SVG artifacts
    n_t_ref = int(ts.shape[0])
    nc_loc = ds_local.signals[3:6]
    nc_brd = ds_broad.signals[3:6]
    psd_loc = hp.metrics.power_spectral_density(
        jnp.transpose(nc_loc, (1, 0, 2)).reshape((n_t_ref, -1)), dt=dt
    )
    psd_brd = hp.metrics.power_spectral_density(
        jnp.transpose(nc_brd, (1, 0, 2)).reshape((n_t_ref, -1)), dt=dt
    )
    freqs = psd_loc.frequencies[1:]
    mean_loc = jnp.mean(psd_loc.psd[1:], axis=1)
    mean_brd = jnp.mean(psd_brd.psd[1:], axis=1)
    spectra = jnp.stack([mean_loc, mean_brd], axis=-1)
    prov = hp.config.current_provenance(
        config={"project": "project_02_leadfield_criticality_bias"}
    )
    hp.viz.plot_spectrum(
        freqs,
        spectra,
        labels=["Localized Lead Field", "Broad Lead Field"],
        title="Near-Critical Sensor PSD Under Contrast Lead Fields",
        provenance=prov,
    ).save(output_dir / "p02_psd_comparison.svg")

    nc_res = regime_table["near_critical"]
    hp.viz.plot_benchmark(
        labels=[
            "Source DFA",
            "Loc DFA",
            "Broad DFA",
            "Source |beta|",
            "Broad |beta|",
        ],
        values=[
            float(nc_res["source"]["dfa"] or 0.0),
            float(nc_res["localized"]["dfa"] or 0.0),
            float(nc_res["broad"]["dfa"] or 0.0),
            abs(float(nc_res["source"]["psd_slope"] or 0.0)),
            abs(float(nc_res["broad"]["psd_slope"] or 0.0)),
        ],
        title="Near-Critical Metric Shift: Source vs. Lead-Field Sensors",
        provenance=prov,
    ).save(output_dir / "p02_metric_shift.svg")

    out = {
        "kappa_localized": k_loc_num,
        "kappa_broad": k_brd_num,
        "roundtrip_err": roundtrip_err,
        "negative_control_valid": neg_valid,
        "sensitivity": sens_rows,
        "near_critical_summary": {
            k: {
                m: float(v[m]) if v[m] is not None else None
                for m in ("psd_slope", "dfa", "avalanche", "branching_ratio")
            }
            for k, v in nc_res.items()
        },
    }
    (output_dir / "p02_summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8"
    )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run HPFRACC Project 02 reference solution."
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.output_dir is None:
        with tempfile.TemporaryDirectory(prefix="hpfracc_p02_") as tmp:
            run_project(Path(tmp))
    else:
        run_project(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
