"""Regression tests for deterministic solver defect fixes (SOL-01, SOL-02)."""

from __future__ import annotations

import subprocess
import sys
import warnings

import jax
import jax.numpy as jnp
import pytest

import hpfracc as hp
from hpfracc.solvers.predictor_corrector import _pece_weights


def _linear_model(t, state, params, *, rng_key=None, inputs=None):
    del t, rng_key, inputs
    return params * state


def _make_solver(kind: str, option: str | None, order):
    if kind == "explicit":
        return hp.solvers.PredictorCorrector(
            dt=0.1, order=order, weight_evaluation=option or "direct"
        )
    if kind == "implicit":
        return hp.solvers.ImplicitPredictorCorrector(
            dt=0.1, order=order, weight_evaluation=option or "direct"
        )
    if kind == "nonuniform":
        return hp.solvers.NonUniformPredictorCorrector(order=order)
    if kind == "adaptive":
        return hp.solvers.AdaptivePredictorCorrector(
            order=order,
            max_steps=4,
            error_estimator=option or "step_doubling",
        )
    raise AssertionError(f"Unexpected solver kind: {kind}")


_SOLVER_CASES = [
    ("explicit", "direct"),
    ("explicit", "stable"),
    ("implicit", "direct"),
    ("implicit", "stable"),
    ("nonuniform", None),
    ("adaptive", "step_doubling"),
    ("adaptive", "subdivision"),
]


@pytest.mark.parametrize("kind,option", _SOLVER_CASES)
@pytest.mark.parametrize(
    "bad_order_factory",
    [
        lambda: jnp.array([0.4, 0.6]),
        lambda: [0.5],
        lambda: jnp.ones((1, 1)) * 0.5,
    ],
)
def test_sol01_solvers_reject_non_scalar_orders_at_construction(
    kind, option, bad_order_factory
):
    order = bad_order_factory()
    with pytest.raises(NotImplementedError, match="scalar fractional order"):
        _make_solver(kind, option, order)


@pytest.mark.parametrize("kind,option", _SOLVER_CASES)
def test_sol01_solvers_reject_non_scalar_orders_at_execution_len2_edge_case(
    kind, option
):
    """Guard execution entry points even if solver construction is bypassed.

    Covers the silent-corruption shape edge case len(order) == n_time == len(y0) == 2.
    """
    called = False

    def spy_model(t, state, params, *, rng_key=None, inputs=None):
        nonlocal called
        called = True
        return _linear_model(t, state, params, rng_key=rng_key, inputs=inputs)

    solver = _make_solver(kind, option, 0.5)
    object.__setattr__(solver, "order", jnp.array([0.4, 0.6]))

    with pytest.raises(NotImplementedError, match="scalar fractional order"):
        hp.solvers.simulate(
            model=spy_model,
            ts=jnp.array([0.0, 0.1]),
            solver=solver,
            initial_state=jnp.array([1.0, 2.0]),
            params=jnp.asarray(-0.5),
        )
    assert called is False


@pytest.mark.parametrize("kind,option", _SOLVER_CASES)
def test_sol01_solvers_reject_traced_vector_order_under_jit(kind, option):
    def run(order):
        solver = _make_solver(kind, option, order)
        return hp.solvers.simulate(
            model=_linear_model,
            ts=jnp.array([0.0, 0.1]),
            solver=solver,
            initial_state=jnp.array([1.0, 2.0]),
            params=jnp.asarray(-0.5),
        ).latent_state

    with pytest.raises(NotImplementedError, match="scalar fractional order"):
        jax.jit(run)(jnp.array([0.4, 0.6]))


@pytest.mark.parametrize(
    "bad_order_factory",
    [
        lambda: jnp.array([0.4, 0.6]),
        lambda: [0.5],
        lambda: jnp.ones((1, 1)) * 0.5,
    ],
)
def test_sol01_pece_weights_rejects_non_scalar_orders(bad_order_factory):
    order = bad_order_factory()
    with pytest.raises(NotImplementedError, match="scalar order"):
        _pece_weights(jnp.asarray(2), jnp.arange(3), order, jnp.float32)


def test_sol01_pece_weights_rejects_traced_vector_order_under_jit():
    with pytest.raises(NotImplementedError, match="scalar order"):
        jax.jit(
            lambda order: _pece_weights(
                jnp.asarray(2), jnp.arange(3), order, jnp.float32
            )
        )(jnp.array([0.4, 0.6]))


def test_sol01_scalar_solver_config_does_not_import_jax():
    script = """
import importlib.abc
import sys

class NoJax(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'jax' or fullname.startswith('jax.'):
            raise ModuleNotFoundError('JAX deliberately unavailable', name=fullname)

sys.meta_path.insert(0, NoJax())
from hpfracc.solvers import (
    AdaptivePredictorCorrector,
    ImplicitPredictorCorrector,
    NonUniformPredictorCorrector,
    PredictorCorrector,
)

PredictorCorrector(dt=0.1, order=0.5)
ImplicitPredictorCorrector(dt=0.1, order=0.5)
NonUniformPredictorCorrector(order=0.5)
AdaptivePredictorCorrector(order=0.5)
assert 'jax' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize("kind,option", _SOLVER_CASES)
@pytest.mark.parametrize(
    "invalid_order_factory",
    [
        lambda: 0.5 + 0.1j,
        lambda: jnp.asarray(0.5 + 0j),
        lambda: jnp.array([]),
        lambda: [],
    ],
)
def test_sol02_solvers_reject_complex_and_empty_orders_without_warnings(
    kind, option, invalid_order_factory
):
    order = invalid_order_factory()
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        with pytest.raises(ValueError):
            _make_solver(kind, option, order)

    unexpected = [
        f"{w.category.__name__}: {w.message}"
        for w in recorded
        if "ComplexWarning" in w.category.__name__
        or (issubclass(w.category, FutureWarning) and "scatter" in str(w.message))
    ]
    assert unexpected == []
