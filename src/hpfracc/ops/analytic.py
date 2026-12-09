"""Analytic reference formulas for fractional-operator validation."""

from __future__ import annotations

from math import exp, lgamma
from typing import Any

from hpfracc._backend import get_jnp
from hpfracc.ops.orders import validate_order


def caputo_power_law(t: Any, *, power: float, order: float) -> Any:
    """Analytic Caputo derivative of ``t**power`` for ``0 < order < 1``.

    For ``power = beta`` and ``beta > 0``, the Caputo derivative is

    ``Gamma(beta + 1) / Gamma(beta + 1 - alpha) * t**(beta - alpha)``.

    For a constant power ``beta = 0``, the Caputo derivative is zero.
    """

    alpha = validate_order(order)
    if float(power) < 0.0:
        msg = f"Expected nonnegative power for validation formula, got {power}."
        raise ValueError(msg)

    jnp = get_jnp("hpfracc.ops analytic validation helpers")
    values = jnp.asarray(t)
    if float(power) == 0.0:
        return jnp.zeros_like(values)

    p = float(power)
    coefficient = exp(lgamma(p + 1.0) - lgamma(p + 1.0 - alpha))
    return coefficient * values ** (p - alpha)


def riemann_liouville_power_law(t: Any, *, power: float, order: float) -> Any:
    """Analytic Riemann-Liouville derivative of ``t**power`` for ``0 < order < 1``.

    For ``power = beta >= 0`` the lower-terminal (a = 0) RL derivative is

    ``Gamma(beta + 1) / Gamma(beta + 1 - alpha) * t**(beta - alpha)``.

    Unlike the Caputo derivative, this is **not** specialised to zero for a
    constant: at ``beta = 0`` it gives ``t**(-alpha) / Gamma(1 - alpha)``, which
    is nonzero and singular at ``t = 0``. This is the term by which the RL and
    Caputo derivatives differ, ``D_RL^alpha f = D_C^alpha f + f(0) t^(-alpha) /
    Gamma(1 - alpha)``, and it is the analytic ground truth that distinguishes
    the two operators. Evaluate away from ``t = 0`` when ``beta - alpha < 0``.
    """

    alpha = validate_order(order)
    if float(power) < 0.0:
        msg = f"Expected nonnegative power for validation formula, got {power}."
        raise ValueError(msg)

    jnp = get_jnp("hpfracc.ops analytic validation helpers")
    values = jnp.asarray(t)
    p = float(power)
    coefficient = exp(lgamma(p + 1.0) - lgamma(p + 1.0 - alpha))
    return coefficient * values ** (p - alpha)

