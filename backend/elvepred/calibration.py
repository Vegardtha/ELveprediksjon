"""Slår sammen modellene og kalibrerer p10–p90-båndet (data/models/ensemble.json).

Døgnprognosen er et veid snitt av XGBoost og nettet (`days`). De første dagene trekkes i tillegg mot timesmodellen
(`first`), som starter fra siste måling og ser når på døgnet det regner. Vekten der avhenger av klokkeslettet: kl. 03 er
nesten hele dag 1 igjen, kl. 21 er den nesten målt, og da rekker timesmodellen også ut dag 3.

Båndet strekkes i stedet for å få et fast tillegg: nedre og øvre halvdel ganges med hver sin faktor per dag. Et fast
tillegg gjør båndet like mye bredere på en tørr sommerdag som midt i en flom. En faktor følger modellens egen
usikkerhet, så båndet blir bredt når det trengs og smalt ellers.
"""
import json
from pathlib import Path

import numpy as np

FILE = "ensemble.json"
TARGET = 0.1  # andel som skal ligge under p10, og over p90
WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 2)
_MIN = 1e-4  # minste halve båndbredde i log-rom, så en faktor alltid har noe å strekke


def blend(tree, net, w: float) -> np.ndarray:
    """Veid snitt av kvantilene i log-rom, sortert. Siste akse er p10, p50, p90."""
    return np.sort((1 - w) * np.asarray(tree, float) + w * np.asarray(net, float), axis=-1)


def shift(p, mid, w: float) -> np.ndarray:
    """Flytter båndet mot nivået `mid` fra en modell som bare gir p50, med vekt w."""
    p = np.asarray(p, float)
    return p + w * (np.asarray(mid, float) - p[..., 1])[..., None]


def at(hours: dict[int, dict], hour: float) -> dict:
    """Vekt og strekkfaktorer for klokkeslettet `hour`, mellom dem som er tilpasset (features.HOURS)."""
    x = sorted(hours)
    return {k: float(np.interp(hour, x, [hours[h][k] for h in x])) for k in hours[x[0]]}


def apply(p, c: dict) -> np.ndarray:
    p = np.asarray(p, float)
    lo, mid, hi = p[..., 0], p[..., 1], p[..., 2]
    return np.stack([mid - c["low"] * np.maximum(mid - lo, _MIN), mid, mid + c["high"] * np.maximum(hi - mid, _MIN)], -1)


def pinball(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    d = y[:, None] - p
    tau = np.array([0.1, 0.5, 0.9])
    return np.maximum(tau * d, (tau - 1) * d).sum(axis=1)


def best_weight(tree: np.ndarray, net: np.ndarray, y: np.ndarray, station: np.ndarray) -> float:
    """Vekten på nettet som gir lavest kvantiltap, der hver stasjon teller like mye uansett størrelse."""
    _, s = np.unique(station, return_inverse=True)
    n = np.bincount(s)
    spread = np.sqrt(np.maximum(np.bincount(s, y ** 2) / n - (np.bincount(s, y) / n) ** 2, 1e-6))
    share = 1 / (n * spread)
    return float(WEIGHTS[np.argmin([np.sum(pinball(blend(tree, net, w), y) * share[s]) for w in WEIGHTS])])


def fit(p: np.ndarray, y: np.ndarray) -> dict:
    """Faktorene som gir riktig andel utenfor hver side på valideringsradene (konform kalibrering)."""
    lo, mid, hi = p.T
    return {"low": float(np.quantile((mid - y) / np.maximum(mid - lo, _MIN), 1 - TARGET)),
            "high": float(np.quantile((y - mid) / np.maximum(hi - mid, _MIN), 1 - TARGET))}


def load(path: Path) -> tuple[dict[int, dict], dict[int, dict[int, dict]]]:
    """(dag -> vekt på nettet og strekkfaktorer, dag 1–3 -> klokkeslett -> vekt på timesmodellen og strekkfaktorer)"""
    j = json.loads(path.read_text())
    return {int(h): c for h, c in j["days"].items()}, \
        {int(h): {int(t): c for t, c in v.items()} for h, v in j["first"].items()}
