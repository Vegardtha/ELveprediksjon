"""Kalibrering og test av driftsoppsettet: samme features, vekter og antall trær som model/train.py, pluss nettet, og
timesmodellen for de første dagene.

Trening på mål før 2024-11, vekter og kalibrering på 2024-11..2025-06, test fra 2025-07 med ekte arkiverte
værprognoser. Kjøres til slutt, etter train.py, train_lstm.py og train_hourly.py, og trenger PyTorch (se train_lstm.py):

    uv run --directory backend python scripts/calibrate.py

Skriver data/models/calibration.json (tillegg når XGBoost brukes alene), data/models/ensemble.json (vektene på nettet
og timesmodellen, og strekkfaktorer for båndet) og data/eval/metrics_prod.json. Uten PyTorch, eller med --no-net, er
nettet ikke med, heller ikke i driften. --reuse bruker prognosene fra XGBoost og timesmodellen fra forrige kjøring, så
bare nettet trenes på nytt.
Med --baseline: oppsettet før feltsignaturer og vekting (2026-11-02), bare til data/eval/metrics_baseline.json.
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

from elvepred import calibration, features, hourly, lstm
from elvepred.evaluation import scores
from elvepred.model.train import (FC_MODEL, MODELS, N_ESTIMATORS, OPTS, QUANTILES, SIGNATURES, UPSTREAM, WEATHER,
                                  fit_quantile, weights)
from elvepred.settings import DATA

VAL_START, TEST_START = "2024-11-01", "2025-07-01"
SPLIT = DATA / "eval" / "split"
NEW_COLS = {"wx_fc", "dlq_max7", "days_since_max"}  # fra 2026-11-02, sammen med signaturene
KEEP = ["station", "date", "hour", "q_true", "q0", "lq_now", "lq0"]
FIRST = (1, 2, 3)  # dagene timesmodellen rekker over; dag 3 bare for kjøringer om kvelden


def tree_forecasts(stations: list[str], h: int, opts=OPTS, quantiles=QUANTILES, baseline: bool = False) -> pd.DataFrame:
    """Prognoser (log1p) for alle rader fra VAL_START med ekte værprognose, fra modeller trent på alt før."""
    kw = dict(fc_model=FC_MODEL, sig_until=VAL_START if SIGNATURES and not baseline else None,
              upstream=UPSTREAM and not baseline, opts=() if baseline else opts)
    mixed = features.dataset(stations, h, WEATHER, **kw)
    cols = [c for c in mixed.columns if c not in features.NON_FEATURES and not (baseline and c in NEW_COLS)]
    tr = (mixed["date"] + pd.Timedelta(days=h) < VAL_START).to_numpy()
    X, y, w = mixed.loc[tr, cols], mixed.loc[tr, "y"], None if baseline else weights(mixed[tr])
    del mixed
    real = features.dataset(stations, h, "wx_fc", **kw)
    real = real[(real["date"] >= VAL_START) & real["rr_fsum"].notna()]
    out = real[KEEP].copy()
    start = real["lq0"].to_numpy(float) + real["base"].to_numpy(float)
    for n, a in quantiles.items():
        out[n] = start + fit_quantile(X, y, a, N_ESTIMATORS, sample_weight=w).predict(real[cols])
    out["station"] = out["station"].astype(str)
    return out.reset_index(drop=True)


def net_forecasts(stations: list[str], log=print, **kw) -> tuple[np.ndarray, lstm.History]:
    """Nettets prognoser fra VAL_START, trent på alt før. Se `net_rows` for å hente ut enkeltrader."""
    from elvepred.model import fit_lstm

    hist = lstm.History(stations, str((pd.Timestamp(VAL_START) - pd.Timedelta(days=1)).date()), FC_MODEL)
    nets = fit_lstm.fit(hist, log=log, **kw).nets
    first = hist.days.get_loc(VAL_START)
    known = np.flatnonzero(hist.has_fc.any(axis=(0, 2))) + hist.arch
    return hist.predict(nets, np.arange(first, known[-1] + 1)), hist


def net_rows(P: np.ndarray, hist: lstm.History, d: pd.DataFrame, h: int) -> tuple[np.ndarray, np.ndarray]:
    """(rader, 3) i log1p(m³/s) for radene i `d`, og hvilke av dem som har lang nok måleserie til at nettet brukes."""
    i = d["station"].map({s: k for k, s in enumerate(hist.stations)}).to_numpy()
    t = hist.days.get_indexer(pd.DatetimeIndex(d["date"])) - hist.days.get_loc(VAL_START)
    j = d["hour"].map({x: k for k, x in enumerate(features.HOURS)}).to_numpy()
    s = pd.DataFrame(hist.scales).T
    mean, mu, sd = (s.loc[hist.stations, c].to_numpy()[i][:, None] for c in ("mean", "mu", "sd"))
    p = np.log1p(np.maximum((np.exp(P[i, t, j, h - 1].astype(float) * sd + mu) - lstm.EPS) * mean, 0))
    return p, d["station"].isin(hist.known).to_numpy()


def hour_forecasts(stations: list[str], cols: list[str] | None = None) -> pd.DataFrame:
    """Timesmodellens prognose for dagene i FIRST som døgnmiddel (`mid`, log1p), fra en modell trent på mål før VAL_START.

    cols: inndata, som i modellen i drift; uten dem brukes alle."""
    stations = [st for st in stations if hourly.load(st)[0].notna().any()]
    d = hourly.dataset(stations, history=True)
    cols = cols or [c for c in d.columns if c not in (*hourly.NON_FEATURES, *hourly.NO_GAIN)]
    d = d[(d["time"] + pd.to_timedelta(d["k"], unit="h") < VAL_START).to_numpy()]
    model = fit_quantile(d[cols], d["y"], 0.5, hourly.N_TREES, sample_weight=hourly.weights(d))
    del d
    parts = []
    for st in stations:
        q, fc, g = hourly.load(st)
        up = hourly.load_upstream(st)
        dates = pd.date_range(VAL_START, min(q.last_valid_index(), fc.index[-1]).normalize() - pd.Timedelta(days=3), freq="D")
        for hour in features.HOURS:
            T = dates + pd.Timedelta(days=1, hours=hour)
            T = T[q.reindex(T).notna().to_numpy()]
            if not len(T):
                continue
            X = hourly.build(q, fc, g, T, ks=range(1, hourly.MAX_K + 1), with_target=False, up=up)
            X["station"] = pd.Categorical([st] * len(X), categories=stations)
            X["q"] = np.expm1(X["lq_now"].to_numpy() + model.predict(X[cols]))
            path = X.pivot(index="time", columns="k", values="q").reindex(columns=range(1, hourly.MAX_K + 1))
            date = path.index.normalize() - pd.Timedelta(days=1)
            for h in FIRST:
                mean = hourly.day_means(q, path.index, path.to_numpy(), date + pd.Timedelta(days=h))
                parts.append(pd.DataFrame({"station": st, "date": date, "hour": hour, "h": h, "mid": np.log1p(mean)}))
    return pd.concat(parts, ignore_index=True)


def with_hours(d: pd.DataFrame, p: np.ndarray, mid: pd.DataFrame, h: int, va: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Trekker kvantilene `p` for dag h mot timesmodellen. Vekten og strekkfaktorene velges per klokkeslett på radene `va`.

    Gir nye kvantiler, hvilke rader det gjelder, og faktorene til ensemble.json."""
    key = ["station", "date", "hour"]
    m = d[key].merge(mid[mid["h"] == h].drop(columns="h"), on=key, how="left")["mid"].to_numpy(float)
    y, st, hours = np.log1p(d["q_true"].to_numpy(float)), d["station"].to_numpy(), d["hour"].to_numpy()
    out, used, factors = p.copy(), np.zeros(len(d), bool), {}
    for hour in features.HOURS:
        i = (hours == hour) & ~np.isnan(m)
        v = i & va
        if not v.any():
            continue
        w = calibration.best_weight(p[v], calibration.shift(p[v], m[v], 1.0), y[v], st[v])
        factors[hour] = {"w": w, **calibration.fit(calibration.shift(p[v], m[v], w), y[v])}
        out[i] = calibration.apply(calibration.shift(p[i], m[i], w), factors[hour])
        used |= i
    return out, used, factors


def periods(d: pd.DataFrame, h: int) -> tuple[np.ndarray, np.ndarray]:
    known = d["q_true"].notna()
    return ((d["date"] + pd.Timedelta(days=h) < TEST_START) & known).to_numpy(), \
        ((d["date"] >= TEST_START) & known).to_numpy()


def report(d: pd.DataFrame, p: np.ndarray) -> dict:
    y = np.log1p(d["q_true"].to_numpy(float))
    d = d.reset_index(drop=True)
    sc = scores(d, pd.Series(np.expm1(p[:, 1])))
    return {"scores": {r: {k: round(float(v), 4) for k, v in m.items()} for r, m in sc.items()},
            "coverage": float(np.mean((y >= p[:, 0]) & (y <= p[:, 2]))),
            "below": float(np.mean(y < p[:, 0])), "above": float(np.mean(y > p[:, 2]))}


def mean(r: dict, k: str) -> float:
    return float(np.mean([v[k] for v in r["scores"].values()]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-net", action="store_true", help="uten nettet")
    ap.add_argument("--baseline", action="store_true", help="oppsettet før 2026-11-02")
    ap.add_argument("--reuse", action="store_true", help="bruk alt unntatt nettet fra forrige kjøring")
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--updates", type=int)
    args = ap.parse_args()
    stations = joblib.load(MODELS / "h1_p50.joblib")["stations"]
    SPLIT.mkdir(parents=True, exist_ok=True)

    P = None
    if not args.no_net and not args.baseline:
        try:
            kw = {k: v for k, v in (("seeds", args.seeds), ("updates", args.updates)) if v}
            P, hist = net_forecasts(stations, **kw)
        except ImportError as e:
            print(f"Uten nettet: {e}", flush=True)
    mid, f = None, SPLIT / "hours.parquet"
    if args.reuse and f.exists():
        mid = pd.read_parquet(f)
    elif not args.baseline:
        t0 = time.perf_counter()
        mid = hour_forecasts(stations, joblib.load(MODELS / "hourly_p50.joblib")["cols"])
        mid.to_parquet(f)
        print(f"timesmodellen for de første dagene klar ({time.perf_counter() - t0:.0f}s)", flush=True)

    alone, mixed, first, metrics = {}, {}, {}, {}
    for h in features.HORIZONS:
        t0 = time.perf_counter()
        f = SPLIT / f"tree_h{h}.parquet"
        if args.reuse and f.exists() and not args.baseline:
            d = pd.read_parquet(f)
        else:
            d = tree_forecasts(stations, h, baseline=args.baseline)
            if not args.baseline:
                d.to_parquet(f)
        va, te = periods(d, h)
        y = np.log1p(d["q_true"].to_numpy(float))
        tree = d[list(QUANTILES)].to_numpy(float)
        alone[h] = {"p10": float(np.quantile(tree[va, 0] - y[va], 0.9)), "p90": float(np.quantile(y[va] - tree[va, 2], 0.9))}
        short = np.sort(tree + [-alone[h]["p10"], 0, alone[h]["p90"]], axis=1)  # XGBoost alene, også for korte serier
        t, res, p, final = d[te], {}, tree, short
        if P is not None:
            net, known = net_rows(P, hist, d, h)
            seen = ~np.isnan(net[:, 1])  # nettet trenger prognoser for alle ni dagene; test begge på de samme radene
            va, te, t = va & seen, te & seen, d[te & seen]
            v = va & known
            if not v.any():
                sys.exit(f"ingen stasjoner har {lstm.MIN_DAYS} døgn med målinger før {VAL_START}: bruk --no-net")
            w = calibration.best_weight(tree[v], net[v], y[v], d["station"].to_numpy()[v])
            p = calibration.blend(tree, net, w)
            mixed[h] = {"w": w, **calibration.fit(p[v], y[v])}
            res["net"] = report(t, np.sort(net[te], axis=1))
            final = np.where(known[:, None], calibration.apply(p, mixed[h]), short)
            p = np.where(known[:, None], p, tree)
        if h in FIRST and mid is not None and not args.baseline:
            res["days"] = report(t, final[te])  # før timesmodellen er med
            better, used, factors = with_hours(d, p, mid, h, va)
            final = np.where(used[:, None], better, final)
            if factors:
                first[h] = factors
        res["model"] = report(t, final[te])
        now = t["lq_now"].fillna(t["lq0"]).to_numpy(float)
        res |= {"persistence_now": report(t, np.repeat(now[:, None], 3, axis=1)), "xgb": report(t, short[te])}
        line = f"XGBoost {mean(res['xgb'], 'NSE'):.3f}"
        if P is not None:
            line += f"  nettet {mean(res['net'], 'NSE'):.3f}  sammen {mean(res.get('days', res['model']), 'NSE'):.3f} (vekt på nettet {w:.1f})"
        if h in first:
            line += f"  med timesmodellen {mean(res['model'], 'NSE'):.3f} (vekt " + \
                    ", ".join(f"kl. {t} {c['w']:.1f}" for t, c in first[h].items()) + ")"
        metrics[h] = res
        print(f"h={h} NSE: {line}  persistens {mean(res['persistence_now'], 'NSE'):.3f}  F1 padlbart "
              f"{mean(res['model'], 'F1_paddleable'):.3f}  dekning {res['model']['coverage']:.2f} "
              f"(under {res['model']['below']:.2f}, over {res['model']['above']:.2f}) ({time.perf_counter() - t0:.0f}s)",
              flush=True)

    if not args.baseline:
        (MODELS / "calibration.json").write_text(json.dumps(alone, indent=1))
        (MODELS / calibration.FILE).write_text(json.dumps(
            {"fitted_on": [VAL_START, TEST_START], "days": mixed, "first": first}, indent=1))
    (DATA / "eval" / f"metrics_{'baseline' if args.baseline else 'prod'}.json").write_text(json.dumps(
        {"results": metrics, "calibration": alone, "ensemble": mixed, "first": first, "opts": [] if args.baseline else list(OPTS),
         "split": {"val_start": VAL_START, "test_start": TEST_START}, "stations": list(stations)}))


if __name__ == "__main__":
    main()
