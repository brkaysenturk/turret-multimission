"""Ortak Optuna TPE yardimcilari."""

from __future__ import annotations


def recommended_startup_trials(n_dim: int, n_trials: int) -> int:
    """Boyut sayisina orantili dengeli baslangic kesif denemesi sayisini dondurur."""
    return max(10, min(6 * int(n_dim), max(10, int(n_trials) // 3)))


def recommended_webots_startup_trials(n_dim: int, n_trials: int, n_enqueued: int = 0) -> int:
    """Stage-1 warm-start adaylari yuklendiginde Webots TPE baslangic kesif sayisini ayarlar."""
    if int(n_enqueued) >= 2:
        floor = int(n_enqueued) + 4
        return max(floor, min(2 * int(n_dim) + int(n_enqueued), max(floor, int(n_trials) // 4)))
    return recommended_startup_trials(n_dim, n_trials)
