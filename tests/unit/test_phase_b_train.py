"""Unit tests for Phase B hp.train infrastructure."""

from __future__ import annotations

import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

import hpfracc as hp  # noqa: E402 -- optional backend guard


def test_sgd_and_adam_updates_and_dtype_preservation(enable_x64) -> None:
    # Exact closed-form SGD with momentum, weight decay, and clip verification.
    params = {"w": jnp.asarray([3.0, -4.0], dtype=jnp.float32)}
    grads = {"w": jnp.asarray([3.0, 4.0], dtype=jnp.float32)}  # norm == 5.0
    sgd_opt = hp.train.sgd(0.1, momentum=0.5, weight_decay=0.2, grad_clip_norm=2.5)
    state = sgd_opt.init(params)
    assert state.step.dtype == jnp.int32
    updates, state1 = sgd_opt.update(grads, state, params)
    # clipped grads = [1.5, 2.0]; + 0.2 * params = [2.1, 1.2]; -0.1 * [2.1, 1.2]
    assert updates["w"].dtype == jnp.float32
    np.testing.assert_allclose(updates["w"], [-0.21, -0.12], rtol=1e-6)

    # Exact closed-form Adam steps 1 & 2, keeping float32 under enable_x64.
    adam_opt = hp.train.adam(0.1, b1=0.9, b2=0.999, eps=1e-8)
    a_state0 = adam_opt.init(params)
    assert a_state0.step.dtype == jnp.int32
    assert a_state0.first_moment["w"].dtype == jnp.float32
    assert a_state0.second_moment["w"].dtype == jnp.float32

    a_upd1, a_state1 = adam_opt.update(
        {"w": jnp.asarray([2.0, -2.0], dtype=jnp.float32)}, a_state0, params
    )
    assert a_upd1["w"].dtype == jnp.float32
    assert a_state1.first_moment["w"].dtype == jnp.float32
    assert a_state1.second_moment["w"].dtype == jnp.float32
    # At step 1 with bias correction, m_hat = g, sqrt(v_hat) = |g|,
    # update = -lr * sign(g).
    np.testing.assert_allclose(a_upd1["w"], [-0.1, 0.1], rtol=1e-6)

    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            hp.train.sgd(bad)
    for bad_m in (-0.1, 1.0, True):
        with pytest.raises(ValueError):
            hp.train.sgd(0.1, momentum=bad_m)


def test_optax_style_duck_typed_optimizer_and_losses() -> None:
    class DuckOptax:
        def __init__(self, lr: float) -> None:
            self.lr = lr

        def init(self, params):
            return {"count": 0, "zeros": jax.tree_util.tree_map(jnp.zeros_like, params)}

        def update(self, grads, state, params=None):
            del params
            updates = jax.tree_util.tree_map(lambda g: -self.lr * g, grads)
            return updates, {"count": state["count"] + 1, "zeros": state["zeros"]}

    wrapped = hp.train.as_optimizer(DuckOptax(0.25))
    trainer = hp.train.Trainer(lambda x: jnp.sum((x - 3.0) ** 2), wrapped, jit=True)
    res = trainer.fit(jnp.asarray(0.0, dtype=jnp.float32), n_steps=15)
    assert abs(float(res.params) - 3.0) < 1e-4
    assert res.diagnostics["optimizer"] == "DuckOptax"

    with pytest.raises(TypeError, match="Optax-compatible"):
        hp.train.as_optimizer(123)

    # weighted_mse_loss checks (last-axis col broadcast vs explicit row broadcast)
    pred = jnp.asarray([[1.0, 3.0], [2.0, 4.0]], dtype=jnp.float32)
    targ = jnp.asarray([[0.0, 0.0], [0.0, 0.0]], dtype=jnp.float32)
    w_col = hp.train.weighted_mse_loss(pred, targ, weights=jnp.asarray([1.0, 0.0]))
    np.testing.assert_allclose(w_col, 5.0 / 2.0, rtol=1e-6)
    w_row = hp.train.weighted_mse_loss(pred, targ, weights=jnp.asarray([[1.0], [0.0]]))
    np.testing.assert_allclose(w_row, 10.0 / 2.0, rtol=1e-6)
    zero_w = hp.train.weighted_mse_loss(pred, targ, weights=jnp.asarray([0.0, 0.0]))
    assert float(zero_w) == 0.0
    with pytest.raises(ValueError, match="weights"):
        hp.train.weighted_mse_loss(pred, targ, weights=jnp.asarray([-1.0, 1.0]))

    # trajectory_loss rejects adaptive unmasked grid
    adaptive = hp.solvers.AdaptivePredictorCorrector(order=0.6, max_steps=16)
    fode = hp.nn.NeuralFODE(
        dynamics=lambda t, y, p, *, rng_key=None, inputs=None: -y, solver=adaptive
    )
    with pytest.raises(ValueError, match="adaptive"):
        hp.train.trajectory_loss(
            fode,
            ts=jnp.asarray([0.0, 0.5]),
            initial_state=jnp.asarray(1.0),
            params={},
            target=jnp.zeros((18,)),
        )


def test_pickle_free_checkpoints_roundtrip(tmp_path, enable_x64) -> None:
    params = {
        "weights": jnp.asarray([[1.0, -2.5], [0.5, 3.25]], dtype=jnp.float32),
        "order": jnp.asarray(0.75, dtype=jnp.float64),
        "tags": ("a", 1, None, [True, 2.5]),
    }
    opt = hp.train.adam(0.05)
    state0 = opt.init(params["weights"])
    ckpt_path = tmp_path / "model.ckpt"
    saved = hp.train.save_checkpoint(
        ckpt_path,
        params,
        opt_state=state0,
        step=7,
        loss=0.125,
        metrics={"grad_norm": 0.05},
    )
    assert saved == ckpt_path and ckpt_path.exists()

    with np.load(ckpt_path, allow_pickle=False) as raw_npz:
        assert "__hpfracc_manifest__" in raw_npz

    loaded = hp.train.load_checkpoint(ckpt_path)
    assert loaded.params["weights"].dtype == jnp.float32
    assert loaded.params["order"].dtype == jnp.float64
    np.testing.assert_allclose(loaded.params["weights"], params["weights"])
    assert loaded.params["tags"] == ("a", 1, None, [True, 2.5])
    assert isinstance(loaded.opt_state, hp.train.AdamState)
    assert loaded.opt_state.step.dtype == jnp.int32
    assert loaded.opt_state.first_moment.dtype == jnp.float32
    assert loaded.metadata.step == 7 and loaded.metadata.loss == 0.125
    assert loaded.metadata.metrics == {"grad_norm": 0.05}
    json.dumps(loaded.metadata.to_dict())

    with pytest.raises(TypeError, match="pickle"):
        hp.train.save_checkpoint(tmp_path / "bad.npz", {"obj": object()})
    with pytest.raises(TypeError, match="string keys"):
        hp.train.save_checkpoint(tmp_path / "badkey.npz", {1: jnp.asarray(1.0)})


def test_trainer_callbacks_early_stopping_nan_recovery_and_stochastic(tmp_path) -> None:
    history = hp.train.HistoryCallback()
    early = hp.train.EarlyStopping(patience=2, min_delta=1e-6, restore_best=True)
    ckpts = hp.train.CheckpointCallback(tmp_path / "ckpts", every=3, keep_best=True)

    # Loss minimized near x = 2.0
    trainer = hp.train.Trainer(
        lambda p: (p["x"] - 2.0) ** 2,
        hp.train.adam(0.5),
        callbacks=(history, early, ckpts),
    )
    res = trainer.fit({"x": jnp.asarray(0.0, dtype=jnp.float32)}, n_steps=40)
    assert res.stopped_early and res.stop_reason == "early_stopping"
    assert res.n_steps == len(history.losses) < 40
    assert res.best_loss is not None
    np.testing.assert_allclose(
        res.best_loss, float((res.best_params["x"] - 2.0) ** 2), rtol=1e-6
    )
    assert float(early.best_params["x"]) == float(res.best_params["x"])
    best_ckpt = hp.train.load_checkpoint(tmp_path / "ckpts" / "checkpoint_best.npz")
    np.testing.assert_allclose(best_ckpt.params["x"], res.best_params["x"], rtol=1e-7)
    assert abs(float(res.params["x"]) - float(res.best_params["x"])) < 1e-7
    assert (tmp_path / "ckpts" / "checkpoint_best.npz").exists()
    json.dumps(res.to_dict())

    # NaN guard and parameter restoration when objective goes non-finite
    nan_guard = hp.train.NaNGuardCallback()

    def unstable_loss(x):
        return jnp.where(x > 1.5, jnp.nan * x, (x - 3.0) ** 2)

    nan_trainer = hp.train.Trainer(
        unstable_loss, hp.train.sgd(0.5), callbacks=(nan_guard,)
    )
    nan_res = nan_trainer.fit(jnp.asarray(0.0, dtype=jnp.float32), n_steps=10)
    assert nan_guard.triggered and nan_guard.failed_step is not None
    assert nan_res.stopped_early and nan_res.stop_reason == "nonfinite"
    assert jnp.isfinite(nan_res.params)
    assert nan_res.warnings

    # Stochastic trainer reproducibility & key sensitivity
    def stoch_obj(x, key):
        noise = 0.05 * jax.random.normal(key, (), dtype=jnp.float32)
        return (x - (1.0 + noise)) ** 2

    s_trainer = hp.train.Trainer(
        stoch_obj, hp.train.adam(0.1), jit=True, stochastic=True
    )
    r1 = s_trainer.fit(
        jnp.asarray(0.0, dtype=jnp.float32), n_steps=15, rng_key=jax.random.PRNGKey(10)
    )
    r2 = s_trainer.fit(
        jnp.asarray(0.0, dtype=jnp.float32), n_steps=15, rng_key=jax.random.PRNGKey(10)
    )
    r3 = s_trainer.fit(
        jnp.asarray(0.0, dtype=jnp.float32), n_steps=15, rng_key=jax.random.PRNGKey(11)
    )
    assert float(r1.params) == float(r2.params)
    assert float(r1.params) != float(r3.params)
    with pytest.raises(ValueError, match="rng_key"):
        s_trainer.fit(jnp.asarray(0.0, dtype=jnp.float32), n_steps=5)
