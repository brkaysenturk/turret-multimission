"""Ortak Optuna TPE yardimcilari."""

from __future__ import annotations


def recommended_startup_trials(n_dim: int, n_trials: int) -> int:
    """Boyut sayisina orantili dengeli baslangic kesif denemesi sayisini dondurur."""
    return max(10, min(6 * int(n_dim), max(10, int(n_trials) // 3)))
