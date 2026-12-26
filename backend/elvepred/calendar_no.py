"""Norske fridager. Kraftverkene kjører mindre i helger og på helligdager, og det ser man i regulerte elver."""
from functools import lru_cache

import numpy as np
import pandas as pd


def _easter(y: int) -> pd.Timestamp:
    """Første påskedag (gregoriansk, Meeus/Jones/Butcher)."""
    a, b, c = y % 19, y // 100, y % 100
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return pd.Timestamp(y, month, day + 1)


@lru_cache
def holidays(y: int) -> frozenset:
    e = _easter(y)
    moving = [e + pd.Timedelta(days=d) for d in (-3, -2, 0, 1, 39, 49, 50)]
    fixed = [pd.Timestamp(y, m, d) for m, d in ((1, 1), (5, 1), (5, 17), (12, 24), (12, 25), (12, 26), (12, 31))]
    return frozenset(moving + fixed)


def free(days: pd.DatetimeIndex) -> np.ndarray:
    """True for lørdag, søndag og helligdager (også jul- og nyttårsaften)."""
    out = np.asarray(days.day_of_week >= 5)
    red = set().union(*(holidays(y) for y in set(days.year))) if len(days) else set()
    return out | np.asarray(days.normalize().isin(list(red)))
