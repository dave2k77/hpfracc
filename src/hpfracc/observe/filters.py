"""Synaptic observation filters and affine observation maps for latent trajectories."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from hpfracc._backend import (
    get_jax,
    get_jnp,
    is_tracer_conversion_error,
    validate_positive_dt,
    validate_real_numeric_dtype,
)
from hpfracc.brain._guardrails import NON_CLINICAL_DISCLAIMER
from hpfracc.config import current_provenance
from hpfracc.observe.runner import ObservationResult
from hpfracc.prob._pytree import _validate_finite_float
from hpfracc.solvers import SimulationResult
from hpfracc.typing import PRNGKey, PyTree

_FILT_CTX = "hpfracc.observe synaptic filters"


def _maybe_float(value: Any, *, name: str) -> float | None:
    if value is None or isinstance(value, (bool, complex, str, bytes)):
        raise ValueError(f"Expected real scalar for {name}, got {value!r}.")
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        if is_tracer_conversion_error(exc):
            return None
        raise ValueError(f"Expected real scalar for {name}, got {value!r}.") from exc
    if not math.isfinite(scalar):
        raise ValueError(f"Expected finite {name}, got {value!r}.")
    return scalar


def _time_schedule(
    spec: Any, n_time: int, ts: Any | None, *, name: str, dtype: Any
) -> Any:
    jnp = get_jnp(_FILT_CTX)
    if callable(spec):
        if ts is None:
            raise ValueError(f"Callable {name}(ts) requires time coordinates ts.")
        raw = jnp.asarray(spec(ts), dtype=dtype)
    else:
        raw = jnp.asarray(spec, dtype=dtype)
    if raw.ndim == 0:
        return jnp.broadcast_to(raw, (n_time,))
    if raw.ndim == 1 and raw.shape[0] == n_time:
        return raw
    raise ValueError(
        f"Expected scalar or length-{n_time} schedule for {name}, got {raw.shape}."
    )


@dataclass(frozen=True, slots=True)
class TwoStageSynapticFilter:
    """Exact held-input discretisation of ``(1 + tau_e * d/dt)**2 y = gain * x``.

    For step ``dt``, ``r = dt / tau_e``, and ``e = exp(-r)``, updates internal
    cascaded exponential stages on each interval via Programme v6.0 Eq. (15):

    ``a_n = e a_{n-1} + (1 - e) x_n``,
    ``b_n = e b_{n-1} + r e a_{n-1} + (1 - e - r e) x_n``,

    returning ``gain * b`` along the leading time axis. Exact for piecewise-
    constant held inputs at sample nodes ``n * dt`` relative to the continuous
    second-order alpha-function impulse response.
    """

    tau_e: Any
    gain: Any = 1.0

    def __post_init__(self) -> None:
        tau_f = _maybe_float(self.tau_e, name="tau_e")
        gain_f = _maybe_float(self.gain, name="gain")
        if tau_f is not None and not tau_f > 0.0:
            raise ValueError(
                f"Expected positive filter time constant tau_e, got {self.tau_e!r}."
            )
        if gain_f is not None and gain_f < 0.0:
            raise ValueError(f"Expected non-negative gain, got {self.gain!r}.")

    def __call__(
        self,
        values: PyTree,
        *,
        dt: float,
        initial_a: Any = 0.0,
        initial_b: Any = 0.0,
    ) -> Any:
        validate_positive_dt(dt)
        jax, jnp = get_jax(_FILT_CTX), get_jnp(_FILT_CTX)
        x = jnp.asarray(values)
        if x.ndim < 1 or x.shape[0] < 1:
            raise ValueError(
                "Expected leading time axis with at least 1 sample, "
                f"got shape {x.shape}."
            )
        validate_real_numeric_dtype(
            x.dtype,
            message="Expected real numeric trajectory for TwoStageSynapticFilter.",
        )
        work_dtype = jnp.result_type(x.dtype, self.tau_e, self.gain, float)
        x_typed = jnp.asarray(x, dtype=work_dtype)
        a0 = jnp.broadcast_to(
            jnp.asarray(initial_a, dtype=work_dtype), x_typed.shape[1:]
        )
        b0 = jnp.broadcast_to(
            jnp.asarray(initial_b, dtype=work_dtype), x_typed.shape[1:]
        )
        gain_t = jnp.asarray(self.gain, dtype=work_dtype)

        if x_typed.shape[0] == 1:
            return (gain_t * b0)[jnp.newaxis, ...]

        r = jnp.asarray(float(dt), dtype=work_dtype) / jnp.asarray(
            self.tau_e, dtype=work_dtype
        )
        e = jnp.exp(-r)
        re = r * e
        one_minus_e = -jnp.expm1(-r)
        # Small-r stabilized weight: 1 - exp(-r) - r*exp(-r) ~ 0.5*r^2 - r^3/3.
        b_drive = jnp.where(
            r > 1e-4,
            one_minus_e - re,
            jnp.asarray(0.5, dtype=work_dtype) * r * r
            - jnp.asarray(1.0 / 3.0, dtype=work_dtype) * r * r * r,
        )

        def step_fn(carry: tuple[Any, Any], x_n: Any) -> tuple[tuple[Any, Any], Any]:
            a_prev, b_prev = carry
            a_next = e * a_prev + one_minus_e * x_n
            b_next = e * b_prev + re * a_prev + b_drive * x_n
            return (a_next, b_next), gain_t * b_next

        _, b_tail = jax.lax.scan(step_fn, (a0, b0), x_typed[1:])
        return jnp.concatenate([(gain_t * b0)[jnp.newaxis, ...], b_tail], axis=0)


@dataclass(frozen=True, slots=True)
class AffineObservationMap:
    """Composite observation model ``Y_n = m(t_n) + g(t_n) * (h_tau * X)_n + eps_n``.

    Separates deterministic drift ``drift``, multiplicative scaling ``gain``,
    and optional cascaded second-order filtering ``synaptic_filter`` from the
    latent dynamical trajectory ``X``.
    """

    drift: Any = 0.0
    gain: Any = 1.0
    synaptic_filter: TwoStageSynapticFilter | None = None

    def observe(
        self,
        source: SimulationResult | PyTree,
        *,
        dt: float | None = None,
        ts: PyTree | None = None,
        mode: str = "deterministic",
        noise_scale: float | None = None,
        rng_key: PRNGKey | None = None,
    ) -> ObservationResult:
        """Apply optional filter, multiplicative gain, drift, and sensor noise."""

        if mode not in ("deterministic", "probabilistic"):
            raise ValueError(f"Unknown observation mode {mode!r}.")
        if mode == "deterministic" and noise_scale is not None:
            raise ValueError("noise_scale must be None when mode='deterministic'.")
        sigma: float | None = None
        if mode == "probabilistic":
            sigma = _validate_finite_float(
                noise_scale, name="noise_scale", positive=True
            )
            if rng_key is None:
                raise ValueError(
                    "mode='probabilistic' requires an explicit JAX rng_key."
                )

        jax, jnp = get_jax(_FILT_CTX), get_jnp(_FILT_CTX)
        if isinstance(source, SimulationResult):
            latent = jnp.asarray(source.latent_state)
            ts_val = source.ts if ts is None else ts
            step_dt = (
                source.solver_info.step_size
                if dt is None and source.solver_info is not None
                else dt
            )
        else:
            latent = jnp.asarray(source)
            ts_val = ts
            step_dt = dt

        validate_real_numeric_dtype(
            latent.dtype,
            message="Expected real numeric latent values in AffineObservationMap.",
        )
        n_time = int(latent.shape[0])
        if self.synaptic_filter is not None:
            if step_dt is None:
                raise ValueError(
                    "dt must be supplied (or carried by SimulationResult.solver_info) "
                    "when synaptic_filter is set."
                )
            filtered = self.synaptic_filter(latent, dt=float(step_dt))
        else:
            filtered = latent

        work_dtype = jnp.result_type(filtered.dtype, float)
        filtered_t = jnp.asarray(filtered, dtype=work_dtype)
        ts_arr = None if ts_val is None else jnp.asarray(ts_val, dtype=work_dtype)
        m_seq = _time_schedule(
            self.drift, n_time, ts_arr, name="drift", dtype=work_dtype
        )
        g_seq = _time_schedule(self.gain, n_time, ts_arr, name="gain", dtype=work_dtype)

        expand = (slice(None),) + (None,) * (filtered_t.ndim - 1)
        clean = m_seq[expand] + g_seq[expand] * filtered_t

        if mode == "probabilistic":
            assert sigma is not None
            noise = jnp.asarray(sigma, dtype=work_dtype) * jax.random.normal(
                rng_key, clean.shape, dtype=work_dtype
            )
            signals = clean + noise
        else:
            signals = clean

        return ObservationResult(
            ts=ts_val,
            signals=signals,
            clean_signals=clean,
            mode=mode,
            noise_scale=sigma,
            disclaimer=NON_CLINICAL_DISCLAIMER,
            diagnostics={
                "signal_shape": list(signals.shape),
                "has_synaptic_filter": self.synaptic_filter is not None,
                "dtype": str(work_dtype),
            },
            metadata=current_provenance(
                config={
                    "observation_model": "AffineObservationMap",
                    "mode": mode,
                    "noise_scale": sigma,
                    "has_synaptic_filter": self.synaptic_filter is not None,
                }
            ),
        )
