"""Gammelt mot nytt oppsett på testperioden, på alle stasjonene i driftsmodellen. Endrer ingen modeller.

    uv run --directory backend python scripts/compare.py        (trenger PyTorch, se train_lstm.py)

For hver dag trenes XGBoost to ganger, slik den var før 25.12.2026 og med inndataene i train.OPTS, begge på data før
november 2024. Nettet, og timesmodellen som brukes på de første dagene, trenes én gang på det samme. Vektene mellom dem velges
på november 2024–juni 2025, og alt testes fra juli 2025 med ekte arkiverte værprognoser, på de samme radene.

Skriver data/eval/compare.json. Intervallene er 90 % bootstrap over stasjonene.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from calibrate import FIRST, hour_forecasts, net_forecasts, net_rows, periods, tree_forecasts, with_hours

from elvepred import calibration
from elvepred.evaluation import nse
from elvepred.model.train import MODELS, OPTS
from elvepred.settings import DATA, load_stations

p = argparse.ArgumentParser()
p.add_argument("--horizons", default="1,2,3,5,8")
p.add_argument("--seeds", type=int, default=2, help="antall nett i snittet; driften bruker fit_lstm.SEEDS")
p.add_argument("--updates", type=int)
args = p.parse_args()

stations = joblib.load(MODELS / "h1_p50.joblib")["stations"]
names = {r["station"]: r["name"] for r in load_stations()}
P50 = {"p50": 0.5}


def per_station(d: pd.DataFrame, lq: np.ndarray) -> pd.DataFrame:
    """NSE, typisk feil i prosent, og feilen på dager der elva stiger eller faller mer enn 20 %."""
    q, o, q0 = np.expm1(lq), d["q_true"].to_numpy(float), d["q0"].to_numpy(float)
    rows = {}
    for st, i in d.groupby("station").indices.items():
        c = 0.05 * o[i].mean() + 1e-6  # så tørre elver ikke gir uendelig prosentfeil
        e = np.log(np.maximum(q[i], 0) + c) - np.log(o[i] + c)
        change = np.log(o[i] + c) - np.log(q0[i] + c)
        rms = lambda m: np.sqrt(np.mean(e[m] ** 2)) if m.sum() >= 20 else np.nan
        rows[st] = {"NSE": nse(o[i], q[i]), "error": np.mean(np.abs(e)), "rise": rms(change > np.log(1.2)),
                    "fall": rms(change < -np.log(1.2))}
    return pd.DataFrame(rows).T


def interval(x: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    m = np.nanmean(x[rng.integers(0, len(x), (2000, len(x)))], axis=1)
    return float(np.quantile(m, 0.05)), float(np.quantile(m, 0.95))


t0 = time.perf_counter()
P, hist = net_forecasts(stations, seeds=args.seeds, **({"updates": args.updates} if args.updates else {}))
horizons = [int(h) for h in args.horizons.split(",")]
mid = hour_forecasts(stations) if set(FIRST) & set(horizons) else None
print(f"nettet og timesmodellen trent ({(time.perf_counter() - t0) / 60:.0f} min)", flush=True)
out, change = {}, {}
for h in horizons:
    old, new = (tree_forecasts(stations, h, opts, P50) for opts in ((), OPTS))
    assert (old["date"].to_numpy() == new["date"].to_numpy()).all()
    va, te = periods(new, h)
    y = np.log1p(new["q_true"].to_numpy(float))
    tree = new["p50"].to_numpy(float)
    net, known = net_rows(P, hist, new, h)
    seen = ~np.isnan(net[:, 1])  # nettet trenger prognoser for alle ni dagene; test alt på de samme radene
    net = np.where(known, net[:, 1], tree)  # som i drift: elver med kort måleserie får XGBoost alene
    va, te = va & seen, te & seen
    three = lambda x: np.repeat(x[:, None], 3, axis=1)  # calibration regner med p10, p50 og p90; her er de like
    w = calibration.best_weight(three(tree[va & known]), three(net[va & known]), y[va & known],
                                new["station"].to_numpy()[va & known])
    both = (1 - w) * tree + w * net
    final = with_hours(new, three(both), mid, h, va)[0][:, 1] if h in FIRST else both
    t = new[te].reset_index(drop=True)
    r = {"før": per_station(t, old["p50"].to_numpy(float)[te]), "xgb": per_station(t, tree[te]),
         "nett": per_station(t, net[te]), "begge": per_station(t, both[te]), "ny": per_station(t, final[te])}
    d, e = r["ny"]["NSE"] - r["før"]["NSE"], r["ny"]["error"] - r["før"]["error"]
    lo, hi = interval(d.to_numpy())
    change[h] = d
    pct = lambda k, c: 100 * np.expm1(r[k][c].mean())
    out[h] = {"w": w, "dNSE": [float(d.mean()), lo, hi], "dError": [float(e.mean()), *interval(e.to_numpy())],
              "better": int((d > 0).sum()), "stations": len(d),
              **{k: {**{c: float(v[c].mean()) for c in v}, "per_station": v["NSE"].round(4).to_dict()} for k, v in r.items()}}
    print(f"dag {h}: NSE {r['før']['NSE'].mean():.3f} -> {r['ny']['NSE'].mean():.3f} ({d.mean():+.3f}, {lo:+.3f} til {hi:+.3f}), "
          f"bedre i {(d > 0).sum()} av {len(d)} elver. Typisk feil {pct('før', 'error'):.1f} % -> {pct('ny', 'error'):.1f} %, "
          f"ved stigning {pct('før', 'rise'):.0f} % -> {pct('ny', 'rise'):.0f} %, ved fall {pct('før', 'fall'):.0f} % -> "
          f"{pct('ny', 'fall'):.0f} %. NSE alene: XGBoost {r['xgb']['NSE'].mean():.3f}, nettet {r['nett']['NSE'].mean():.3f}, "
          f"sammen {r['begge']['NSE'].mean():.3f} (vekt på nettet {w:.1f})"
          f"{'; det nye har også timesmodellen' if h in FIRST else ''} ({(time.perf_counter() - t0) / 60:.0f} min)", flush=True)

total = pd.DataFrame(change).mean(axis=1).sort_values()
show = lambda s: ", ".join(f"{names.get(k, k)} {v:+.2f}" for k, v in s.items())
print(f"\nStørst framgang: {show(total[::-1].head(8))}\nStørst tilbakegang: {show(total.head(8))}")
days = lambda ok: ", ".join(str(h) for h, r in out.items() if ok(r)) or "ingen"
lower_error, higher, lower = (lambda r: r["dError"][2] < 0), (lambda r: r["dNSE"][1] > 0), (lambda r: r["dNSE"][2] < 0)
print(f"\nDager med sikker forskjell (90 %). Lavere typisk feil: {days(lower_error)}. Høyere NSE: {days(higher)}. "
      f"Lavere NSE: {days(lower)}.")
good = sum(map(lower_error, out.values())) * 2 >= len(out) and not any(map(lower, out.values()))
print("Det nye oppsettet er bedre: tren driftsmodellene som i README («Ny trening»)." if good else
      "Ikke entydig bedre: se på elvene med størst tilbakegang før du tar det i bruk.")
(DATA / "eval" / "compare.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
