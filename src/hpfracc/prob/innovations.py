"""Stochastic innovation laws and admissibility checks for Caputo-Levy FSDEs."""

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
from hpfracc.typing import PRNGKey

_INNOV_CTX = "hpfracc.prob stochastic innovations"
_VALID_FAMILIES = ("gaussian", "alpha_stable", "student_t")


def _maybe_float(value: Any, *, name: str) -> float | None:
    if value is None or isinstance(value, (bool, complex, str, bytes)):
        raise ValueError(f"Expected real scalar for {name}, got {value!r}.")
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        validate_real_numeric_dtype(
            dtype, message=f"Expected real {name}, got {value!r}."
        )
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        if is_tracer_conversion_error(exc):
            return None
        raise ValueError(f"Expected real scalar for {name}, got {value!r}.") from exc
    if not math.isfinite(scalar):
        raise ValueError(f"Expected finite {name}, got {value!r}.")
    return scalar


def validate_fractional_levy_admissibility(
    order: Any, tail_index: Any
) -> tuple[Any, Any]:
    """Validate the L^alpha-integrability condition ``order > 1 - 1 / tail_index``.

    For a linear Caputo/Volterra stochastic integral driven by symmetric
    ``alpha``-stable Levy noise (or heavy-tailed innovations with effective tail
    index ``alpha`` in ``(1, 2]``), local integrability of the resolvent kernel
    ``t**(order - 1)`` in ``L^alpha(0, T)`` holds if and only if
    ``order > 1 - 1 / tail_index`` (reducing to ``order > 0.5`` in the finite-
    variance Gaussian class ``tail_index = 2``). Integer-order limit
    ``order = 1`` is admissible across ``1 < tail_index <= 2``.

    Concrete values are validated eagerly; JAX tracers bypass concretization so
    ``jax.jit`` and ``jax.grad`` remain supported when inputs are validated at
    call boundaries.
    """

    order_f = _maybe_float(order, name="order")
    alpha_f = _maybe_float(tail_index, name="tail_index")

    if alpha_f is not None and not 1.0 < alpha_f <= 2.0:
        raise ValueError(
            "Expected tail_index in (1, 2] for Caputo-Levy L^alpha admissibility, "
            f"got {tail_index!r}."
        )
    if order_f is not None and not 0.0 < order_f <= 1.0:
        raise ValueError(f"Expected fractional order in (0, 1], got {order!r}.")
    if order_f is not None and alpha_f is not None:
        threshold = 1.0 - 1.0 / alpha_f
        margin = order_f - threshold
        if not margin > 0.0:
            raise ValueError(
                "Caputo-Levy L^alpha kernel integrability violated: require "
                f"order > 1 - 1/tail_index ({threshold:.6f}), got order={order_f:.6f}, "
                f"tail_index={alpha_f:.6f} (margin={margin:.3e} <= 0)."
            )
    return order, tail_index


def sample_symmetric_alpha_stable(
    rng_key: PRNGKey,
    shape: tuple[int, ...],
    *,
    tail_index: Any,
    scale: Any = 1.0,
    dtype: Any | None = None,
) -> Any:
    """Sample symmetric S_alpha(scale, 0, 0) variates in pure JAX via CMS.

    Implements the Chambers-Mallows-Stuck (1976) representation whose
    characteristic function is ``phi(u) = exp(-|scale * u|**tail_index)`` for
    ``1 < tail_index <= 2``. At ``tail_index = 2``, the CMS formula reduces
    smoothly to ``2 * sin(U) * sqrt(W) ~ Normal(0, 2)``, matching
    ``exp(-|scale * u|**2)`` without a branch discontinuity so reverse-mode
    autodiff with respect to ``tail_index`` and ``scale`` stays finite across
    the Gaussian boundary.
    """

    alpha_f = _maybe_float(tail_index, name="tail_index")
    scale_f = _maybe_float(scale, name="scale")
    if alpha_f is not None and not 1.0 < alpha_f <= 2.0:
        raise ValueError(f"Expected tail_index in (1, 2], got {tail_index!r}.")
    if scale_f is not None and not scale_f > 0.0:
        raise ValueError(f"Expected positive scale, got {scale!r}.")

    jax, jnp = get_jax(_INNOV_CTX), get_jnp(_INNOV_CTX)
    inferred_dtype = jnp.result_type(tail_index, scale, float)
    work_dtype = inferred_dtype if dtype is None else jnp.dtype(dtype)
    validate_real_numeric_dtype(
        work_dtype, message="Expected floating real dtype for alpha-stable sampling."
    )
    if jnp.issubdtype(work_dtype, jnp.integer):
        work_dtype = jnp.dtype(float)

    eps = 1e-12 if jnp.finfo(work_dtype).bits > 32 else 1e-6
    half_pi = jnp.asarray(0.5 * math.pi, dtype=work_dtype)
    eps_t = jnp.asarray(eps, dtype=work_dtype)
    one_t = jnp.asarray(1.0, dtype=work_dtype)

    k_u, k_v = jax.random.split(rng_key)
    u = jax.random.uniform(
        k_u,
        shape=shape,
        dtype=work_dtype,
        minval=-half_pi + eps_t,
        maxval=half_pi - eps_t,
    )
    v = jax.random.uniform(
        k_v,
        shape=shape,
        dtype=work_dtype,
        minval=eps_t,
        maxval=one_t,
    )
    w = jnp.maximum(-jnp.log(v), eps_t)

    alpha = jnp.asarray(tail_index, dtype=work_dtype)
    cos_u = jnp.maximum(jnp.cos(u), eps_t)
    cos_rem = jnp.maximum(jnp.cos((one_t - alpha) * u), eps_t)
    inv_alpha = one_t / alpha
    factor1 = jnp.sin(alpha * u) / (cos_u**inv_alpha)
    factor2 = (cos_rem / w) ** ((one_t - alpha) * inv_alpha)
    return jnp.asarray(scale, dtype=work_dtype) * (factor1 * factor2)


def sample_student_t(
    rng_key: PRNGKey,
    shape: tuple[int, ...],
    *,
    df: Any,
    scale: Any = 1.0,
    normalize_variance: bool = False,
    dtype: Any | None = None,
) -> Any:
    """Sample Student-t variates in pure JAX with optional unit-variance scaling.

    When ``normalize_variance=True``, requires concrete ``df > 2`` and rescales
    by ``sqrt((df - 2) / df)`` so marginal variance equals ``scale**2``.
    """

    df_f = _maybe_float(df, name="df")
    scale_f = _maybe_float(scale, name="scale")
    if df_f is not None and not df_f > 0.0:
        raise ValueError(f"Expected positive degrees of freedom df, got {df!r}.")
    if normalize_variance and df_f is not None and not df_f > 2.0:
        raise ValueError(
            "Student-t variance normalization requires df > 2 so the second moment is "
            f"finite; got df={df!r}."
        )
    if scale_f is not None and not scale_f > 0.0:
        raise ValueError(f"Expected positive scale, got {scale!r}.")

    jax, jnp = get_jax(_INNOV_CTX), get_jnp(_INNOV_CTX)
    inferred_dtype = jnp.result_type(df, scale, float)
    work_dtype = inferred_dtype if dtype is None else jnp.dtype(dtype)
    validate_real_numeric_dtype(
        work_dtype, message="Expected floating real dtype for Student-t sampling."
    )
    if jnp.issubdtype(work_dtype, jnp.integer):
        work_dtype = jnp.dtype(float)

    k_norm, k_gamma = jax.random.split(rng_key)
    z = jax.random.normal(k_norm, shape=shape, dtype=work_dtype)
    df_t = jnp.asarray(df, dtype=work_dtype)
    half_df = jnp.asarray(0.5, dtype=work_dtype) * df_t
    chi2_over_df = (
        jax.random.gamma(k_gamma, half_df, shape=shape, dtype=work_dtype) / half_df
    )
    eps_t = jnp.asarray(
        1e-12 if jnp.finfo(work_dtype).bits > 32 else 1e-6, dtype=work_dtype
    )
    raw = z / jnp.sqrt(jnp.maximum(chi2_over_df, eps_t))

    scale_t = jnp.asarray(scale, dtype=work_dtype)
    if normalize_variance:
        scale_t = scale_t * jnp.sqrt((df_t - jnp.asarray(2.0, dtype=work_dtype)) / df_t)
    return scale_t * raw


@dataclass(frozen=True, slots=True)
class InnovationSpec:
    """Declarative innovation law for controlled stochastic fractional models.

    Conventions follow Programme v6.0 Section 3.3 and Section 9.2:

    - ``family="gaussian"`` generates Brownian increments ``dW ~ Normal(0, dt)``
      (characteristic function ``exp(-0.5 * dt * u**2)``).
    - ``family="alpha_stable"`` generates symmetric Chambers-Mallows-Stuck Levy
      increments ``dL ~ S_{tail_index}(dt**(1/tail_index), 0, 0)`` with
      characteristic function ``exp(-dt * |u|**tail_index)`` (so ``tail_index=2``
      corresponds to variance ``2 * dt``).
    - ``family="student_t"`` generates ``sqrt(dt) * T_{df}`` increments with
      optional finite-variance normalization when ``df > 2``.
    """

    family: str = "gaussian"
    tail_index: float = 2.0
    df: float | None = None
    normalize_variance: bool = False

    def __post_init__(self) -> None:
        if self.family not in _VALID_FAMILIES:
            raise ValueError(
                f"Unknown innovation family {self.family!r}; "
                f"expected one of {_VALID_FAMILIES}."
            )
        if self.family == "gaussian":
            if self.df is not None:
                raise ValueError("df must be None when family='gaussian'.")
            alpha_f = _maybe_float(self.tail_index, name="tail_index")
            if alpha_f is not None and not math.isclose(
                alpha_f, 2.0, rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError("tail_index must equal 2.0 when family='gaussian'.")
        elif self.family == "alpha_stable":
            if self.df is not None:
                raise ValueError("df must be None when family='alpha_stable'.")
            alpha_f = _maybe_float(self.tail_index, name="tail_index")
            if alpha_f is not None and not 1.0 < alpha_f <= 2.0:
                raise ValueError(
                    "Expected tail_index in (1, 2] for alpha_stable, "
                    f"got {self.tail_index!r}."
                )
        else:
            if self.df is None:
                raise ValueError(
                    "family='student_t' requires finite degrees of freedom df > 0."
                )
            df_f = _maybe_float(self.df, name="df")
            if df_f is not None and not df_f > 0.0:
                raise ValueError(
                    f"Expected positive df for student_t, got {self.df!r}."
                )
            if self.normalize_variance and df_f is not None and not df_f > 2.0:
                raise ValueError(
                    f"normalize_variance=True requires df > 2; got df={self.df!r}."
                )

    def effective_tail_index(self) -> Any:
        """Return the tail exponent governing ``order > 1 - 1 / tail_index``."""

        if self.family == "gaussian":
            return 2.0
        if self.family == "alpha_stable":
            return self.tail_index
        assert self.df is not None
        df_f = _maybe_float(self.df, name="df")
        if df_f is None:
            jnp = get_jnp(_INNOV_CTX)
            return jnp.minimum(2.0, jnp.asarray(self.df))
        return min(2.0, df_f)

    def sample_increments(
        self,
        rng_key: PRNGKey,
        shape: tuple[int, ...],
        dt: float,
        *,
        dtype: Any | None = None,
    ) -> Any:
        """Draw stochastic increments over uniform step ``dt``."""

        validate_positive_dt(dt)
        jax, jnp = get_jax(_INNOV_CTX), get_jnp(_INNOV_CTX)
        work_dtype = jnp.dtype(float) if dtype is None else jnp.dtype(dtype)

        if self.family == "gaussian":
            scale = jnp.sqrt(jnp.asarray(float(dt), dtype=work_dtype))
            return scale * jax.random.normal(rng_key, shape=shape, dtype=work_dtype)

        if self.family == "alpha_stable":
            alpha_t = jnp.asarray(self.tail_index, dtype=work_dtype)
            scale = jnp.asarray(float(dt), dtype=work_dtype) ** (
                jnp.asarray(1.0, dtype=work_dtype) / alpha_t
            )
            return sample_symmetric_alpha_stable(
                rng_key,
                shape,
                tail_index=alpha_t,
                scale=scale,
                dtype=work_dtype,
            )

        assert self.df is not None
        scale = jnp.sqrt(jnp.asarray(float(dt), dtype=work_dtype))
        return sample_student_t(
            rng_key,
            shape,
            df=self.df,
            scale=scale,
            normalize_variance=self.normalize_variance,
            dtype=work_dtype,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize concrete specification metadata into a JSON-compatible mapping."""

        return {
            "family": self.family,
            "tail_index": float(self.effective_tail_index()),
            "df": None if self.df is None else float(self.df),
            "normalize_variance": bool(self.normalize_variance),
        }
