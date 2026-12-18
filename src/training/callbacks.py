"""Training callbacks: EarlyStopping and ModelCheckpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch


class EarlyStopping:
    """Stop training when a monitored metric stops improving."""

    def __init__(
        self,
        patience: int = 5,
        min_delta: float = 0.0,
        mode: str = "max",
    ) -> None:
        if mode not in {"min", "max"}:
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best_score: float | None = None
        self.counter: int = 0
        self.should_stop: bool = False

    def _is_improved(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "max":
            return score > self.best_score + self.min_delta
        return score < self.best_score - self.min_delta

    def step(self, score: float) -> bool:
        """Update state with latest score and return True if training should stop."""
        if self._is_improved(score):
            self.best_score = float(score)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


class ModelCheckpoint:
    """Save the best model weights according to a monitored metric."""

    def __init__(
        self,
        save_path: Path | str,
        monitor: str = "val_macro_f1",
        mode: str = "max",
    ) -> None:
        if mode not in {"min", "max"}:
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        self.save_path = Path(save_path)
        self.monitor = monitor
        self.mode = mode
        self.best_score: float | None = None
        self.best_epoch: int | None = None

    def _is_improved(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "max":
            return score > self.best_score
        return score < self.best_score

    def step(
        self,
        score: float,
        model: torch.nn.Module,
        epoch: int,
        extra: dict[str, Any] | None = None,
    ) -> bool:
        """Save checkpoint if score improved; return True when saved."""
        if not self._is_improved(score):
            return False

        self.best_score = float(score)
        self.best_epoch = int(epoch)
        self.save_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "epoch": self.best_epoch,
            "score": self.best_score,
            "monitor": self.monitor,
            "model_state_dict": model.state_dict(),
        }
        if extra:
            payload.update(extra)
        torch.save(payload, self.save_path)
        return True
