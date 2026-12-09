#! /usr/bin/env python

__author__ = "Carles Cantero Mitjans"

"""
    How the learning rate and the weights of the auxiliary losses move during a run. A linear warm-up per
    batch tames the first updates of a randomly initialised network; afterwards the learning rate follows
    half a cosine per epoch down to a floor (for a run of a fixed length), is lowered on a plateau of the
    validation loss (for a run of unknown length), or stays constant. The weight of an auxiliary loss
    (temporal, flux) ramps linearly from zero over its first epochs so that the reconstruction settles
    first. Everything here is a pure function of the epoch and the step, which is what makes a resumed
    run follow the same curve.
"""

import math

import torch

SCHEDULES = ("cosine", "plateau", "constant")


def cosine_lr(epoch, lr, lr_min, epochs, warmup_epochs=0.0):
    """Learning rate of ``epoch`` (0 at the start of the run) on half a cosine from ``lr`` after the warm-up
    down to ``lr_min`` at the last epoch."""
    e = max(float(epoch) - float(warmup_epochs), 0.0)
    t = max(float(epochs) - float(warmup_epochs), 1.0)
    return float(lr_min) + 0.5 * (float(lr) - float(lr_min)) * (1.0 + math.cos(math.pi * min(e / t, 1.0)))


def ramp(epoch, ramp_epochs):
    """Linear ramp from 0 to 1 over ``ramp_epochs`` (1 from the start when it is 0); ``epoch`` counts from 1."""
    if not ramp_epochs or ramp_epochs <= 0:
        return 1.0
    return float(min(1.0, float(epoch) / float(ramp_epochs)))


class LRSchedule:
    """The learning rate of an optimiser along a run.

    Parameters
    ----------
    optimizer : torch.optim.Optimizer
    kind : {"cosine", "plateau", "constant"}
    lr, lr_min : float
    epochs : int
        Length of the run (the cosine reaches ``lr_min`` there).
    warmup_steps : int
        Batches of linear warm-up from ``lr / warmup_steps`` to ``lr``.
    steps_per_epoch : int
        Converts the warm-up length to epochs for the cosine.
    plateau : dict, optional
        ``factor``, ``patience``, ``threshold`` of ``ReduceLROnPlateau`` (``mode="min"``).

    ``reductions`` counts the times the plateau rule lowered the learning rate; the cosine is not a
    reduction, it is the curve itself.
    """

    def __init__(self, optimizer, kind, lr, lr_min, epochs, warmup_steps=0, steps_per_epoch=1, plateau=None):
        if kind not in SCHEDULES:
            raise ValueError(f"schedule must be one of {SCHEDULES}, got {kind!r}")
        self.optimizer, self.kind = optimizer, str(kind)
        self.lr, self.lr_min, self.epochs = float(lr), float(lr_min), int(epochs)
        self.warmup_steps = int(warmup_steps)
        self.warmup_epochs = self.warmup_steps / max(int(steps_per_epoch), 1)
        self.reductions = 0
        self.plateau = None
        if self.kind == "plateau":
            p = {"factor": 0.5, "patience": 20, "threshold": 5e-6, **(plateau or {})}
            self.plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=float(p["factor"]), patience=int(p["patience"]),
                threshold=float(p["threshold"]), min_lr=self.lr_min)

    @property
    def current(self):
        return float(self.optimizer.param_groups[0]["lr"])

    def _set(self, value):
        for g in self.optimizer.param_groups:
            g["lr"] = float(value)

    def step_batch(self, global_step):
        """Warm-up: call before every optimiser step with the step count from the start of the run."""
        if self.warmup_steps and global_step < self.warmup_steps:
            self._set(self.lr * (global_step + 1) / self.warmup_steps)
            return True
        return False

    def step_epoch(self, epoch, val_loss=None):
        """Set the learning rate of the next epoch; ``epoch`` is the one just finished (1 = the first)."""
        before = self.current
        if self.kind == "cosine":
            self._set(cosine_lr(epoch, self.lr, self.lr_min, self.epochs, self.warmup_epochs))
        elif self.kind == "plateau" and val_loss is not None:
            self.plateau.step(float(val_loss))
            if self.current < before:
                self.reductions += 1
        return self.current

    def state_dict(self):
        return {"kind": self.kind, "reductions": self.reductions,
                "plateau": None if self.plateau is None else self.plateau.state_dict()}

    def load_state_dict(self, state):
        self.reductions = int(state.get("reductions", 0))
        if self.plateau is not None and state.get("plateau") is not None:
            self.plateau.load_state_dict(state["plateau"])
