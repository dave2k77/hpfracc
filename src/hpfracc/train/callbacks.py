"""Callbacks for experimental ``hp.train`` training loops."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral
from pathlib import Path
from typing import Any

from hpfracc.train.checkpoint import save_checkpoint
from hpfracc.typing import PyTree


@dataclass(frozen=True, slots=True)
class TrainStepInfo:
    """Snapshot delivered to callbacks after each training step."""

    step: int
    loss: float
    grad_norm: float
    params: PyTree
    finite: bool
    opt_state: PyTree | None = None
    evaluated_params: PyTree | None = None


class Callback:
    """Base lifecycle interface for ``hp.train.Trainer`` callbacks."""

    def on_train_start(self, params: PyTree, opt_state: PyTree) -> None:
        """Called once before step 1 begins."""

    def on_step_end(self, info: TrainStepInfo) -> bool | None:
        """Called after each step; return ``True`` to request early stopping."""
        return None

    def on_train_end(self, result: Any) -> None:
        """Called once after training finishes."""


@dataclass
class HistoryCallback(Callback):
    """Collects per-step loss and gradient-norm scalars on the host."""

    losses: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)

    def on_train_start(self, params: PyTree, opt_state: PyTree) -> None:
        del params, opt_state
        self.losses.clear()
        self.grad_norms.clear()

    def on_step_end(self, info: TrainStepInfo) -> None:
        self.losses.append(float(info.loss))
        self.grad_norms.append(float(info.grad_norm))


@dataclass
class EarlyStopping(Callback):
    """Stops training after ``patience`` steps without sufficient improvement."""

    patience: int = 20
    min_delta: float = 0.0
    restore_best: bool = True
    best_loss: float | None = field(default=None, init=False)
    best_step: int = field(default=0, init=False)
    best_params: PyTree = field(default=None, init=False)
    wait: int = field(default=0, init=False)
    stopped_step: int | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if (
            isinstance(self.patience, bool)
            or not isinstance(self.patience, Integral)
            or int(self.patience) < 1
        ):
            raise ValueError(
                f"Expected positive integer patience, got {self.patience!r}."
            )
        if isinstance(self.min_delta, bool) or not isinstance(
            self.min_delta, (int, float)
        ):
            raise ValueError(
                f"Expected finite non-negative min_delta, got {self.min_delta!r}."
            )
        delta = float(self.min_delta)
        if not isfinite(delta) or delta < 0.0:
            raise ValueError(
                f"Expected finite non-negative min_delta, got {self.min_delta!r}."
            )

    def on_train_start(self, params: PyTree, opt_state: PyTree) -> None:
        del opt_state
        self.best_loss = None
        self.best_step = 0
        self.best_params = params
        self.wait = 0
        self.stopped_step = None

    def on_step_end(self, info: TrainStepInfo) -> bool:
        if not info.finite or not isfinite(info.loss):
            return False
        loss_val = float(info.loss)
        delta = float(self.min_delta)
        if self.best_loss is None or loss_val < self.best_loss - delta:
            self.best_loss = loss_val
            self.best_step = int(info.step)
            self.best_params = (
                info.evaluated_params
                if info.evaluated_params is not None
                else info.params
            )
            self.wait = 0
            return False
        self.wait += 1
        if self.wait >= int(self.patience):
            self.stopped_step = int(info.step)
            return True
        return False


@dataclass
class NaNGuardCallback(Callback):
    """Requests immediate halt on any non-finite loss or gradient norm."""

    triggered: bool = field(default=False, init=False)
    failed_step: int | None = field(default=None, init=False)

    def on_train_start(self, params: PyTree, opt_state: PyTree) -> None:
        del params, opt_state
        self.triggered = False
        self.failed_step = None

    def on_step_end(self, info: TrainStepInfo) -> bool:
        if not info.finite:
            self.triggered = True
            self.failed_step = int(info.step)
            return True
        return False


@dataclass
class CheckpointCallback(Callback):
    """Writes periodic and/or best-loss pickle-free ``.npz`` checkpoints."""

    directory: str | Path
    every: int | None = 50
    keep_best: bool = True
    prefix: str = "checkpoint"
    best_loss: float | None = field(default=None, init=False)
    saved_paths: list[Path] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.every is not None and (
            isinstance(self.every, bool)
            or not isinstance(self.every, Integral)
            or int(self.every) < 1
        ):
            raise ValueError(
                f"Expected positive integer every or None, got {self.every!r}."
            )

    def on_train_start(self, params: PyTree, opt_state: PyTree) -> None:
        del params, opt_state
        Path(self.directory).mkdir(parents=True, exist_ok=True)
        self.best_loss = None
        self.saved_paths.clear()

    def on_step_end(self, info: TrainStepInfo) -> None:
        if not info.finite or not isfinite(info.loss):
            return
        step = int(info.step)
        loss_val = float(info.loss)
        out_dir = Path(self.directory)
        if self.every is not None and step % int(self.every) == 0:
            path = out_dir / f"{self.prefix}_step_{step:05d}.npz"
            save_checkpoint(
                path,
                info.params,
                opt_state=info.opt_state,
                step=step,
                loss=loss_val,
                metrics={"grad_norm": float(info.grad_norm)},
            )
            self.saved_paths.append(path)
        if self.keep_best and (self.best_loss is None or loss_val < self.best_loss):
            self.best_loss = loss_val
            best_path = out_dir / f"{self.prefix}_best.npz"
            best_params = (
                info.evaluated_params
                if info.evaluated_params is not None
                else info.params
            )
            save_checkpoint(
                best_path,
                best_params,
                opt_state=info.opt_state,
                step=step,
                loss=loss_val,
                metrics={"grad_norm": float(info.grad_norm)},
            )
            if best_path not in self.saved_paths:
                self.saved_paths.append(best_path)
