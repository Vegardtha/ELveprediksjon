"""Prediksjon: siste døgn- og timesvannføring (HydAPI), observert vær/snø/HBV-tilstand (GTS) og
værprognose (MET Nordic via Open-Meteo) → p10/p50/p90 per dag.

Døgnprognosen er et veid snitt av XGBoost og nettet i elvepred/lstm.py, og de første dagene trekkes mot timesmodellen.
Vektene og kalibreringen av p10/p90 kommer fra scripts/calibrate.py (data/models/ensemble.json). Mangler nettet eller
vektene, eller har stasjonen for kort historikk, brukes XGBoost alene med tilleggene i calibration.json.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import joblib
import numpy as np
import pandas as pd

from elvepred import calibration, classify, features, hourly, lstm
from elvepred.clients import gts, hydapi, openmeteo
from elvepred.model.train import FC_MODEL, MODELS, QUANTILES
from elvepred.settings import DATA, load_rivers

HISTORY_DAYS = lstm.WARM + 35 if lstm.FILE.exists() else 60  # nettet leser det siste året, XGBoost bare 60 døgn
OBSERVED_DAYS = 30
OBSERVED_HOURS = 72
# Timesprognosen trekkes i log-rom mot døgnprognosens bane med vekt α(k), lineært fra 0 ved 6 t til 1
# ved 48 t. Backtest (scripts/backtest_blend.py): beste α ≈ 0.25 / 0.5 / 0.75 / 1 ved 12 / 24 / 36 / 48 t,
# og NSE ved 48 t går fra 0.65 til 0.72. Da møtes de to prognosene ved 48 t uten sprang.
BLEND_K0, BLEND_K1 = 6, hourly.MAX_K
HOURLY_HISTORY = hourly.LOOK_BACK  # timer med timesmålinger som timesmodellen trenger
MAX_AGE = 120  # timer; er siste timesmåling eldre, får stasjonen ingen prognose
OUT = DATA / "predictions"
# seNorge (GTS) oppdateres én gang i døgnet, om morgenen. Feltmiddelet (~115 kall per stasjon) hentes derfor
# bare ved første kjøring hver dag og første kjøring etter GTS_REFRESH_UTC, og ellers fra hurtiglageret.
GTS_CACHE = DATA / "cache" / "gts"
GTS_REFRESH_UTC = 8
GTS_STALE_DAYS = 2  # eldre hurtiglager brukes bare hvis GTS ikke svarer
GTS_REFETCH_DAYS = 60  # seNorge retter bare de siste ukene; eldre døgn hentes én gang og ligger i hurtiglageret
GTS_KEEP_DAYS = 30  # er hurtiglageret eldre enn dette, hentes alt på nytt
GTS_EXTEND_S = 15 * 60  # så lenge kan én kjøring bruke på å hente det siste året til nettet; driftsjobben stoppes etter 45 min
FETCH_WORKERS = 8  # 145 stasjoner uten GTS-hurtiglager: ca. 13 min med 8


def gts_state(station: str, today: pd.Timestamp, extend_until: float = np.inf) -> tuple[pd.DataFrame, bool]:
    """Feltmiddel fra GTS for HISTORY_DAYS bakover til siste prognosedag. Returnerer (frame, fra hurtiglager).

    Nettet trenger det siste året, og første gang mangler det i hurtiglageret. Det hentes for de stasjonene som rekkes før
    `extend_until` (time.monotonic). Resten får bare de siste 60 døgnene, og dermed XGBoost alene, til neste kjøring."""
    f, meta = GTS_CACHE / f"{station}.parquet", GTS_CACHE / f"{station}.json"
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    cached = pd.Timestamp(json.loads(meta.read_text())["fetched_at"]) if f.exists() and meta.exists() else None
    start = today - pd.Timedelta(days=HISTORY_DAYS)
    old = pd.read_parquet(f) if cached is not None else None
    whole = old is not None and old.index[0] <= start and now - cached < pd.Timedelta(days=GTS_KEEP_DAYS)
    extend = not whole and time.monotonic() < extend_until
    fresh = cached is not None and cached.normalize() == now.normalize() and (
        cached.hour >= GTS_REFRESH_UTC or now.hour < GTS_REFRESH_UTC)
    if fresh and not extend:
        return old, True
    since = start if extend else max(start, today - pd.Timedelta(days=GTS_REFETCH_DAYS))
    try:
        end = gts.last_available(station, today)
        w = gts.frame(station, since.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d"))
        if whole:
            w = pd.concat([old[(old.index >= start) & (old.index < since)], w])
    except Exception as e:
        if cached is None or now - cached > pd.Timedelta(days=GTS_STALE_DAYS):
            raise
        print(f"::warning::{station}: GTS feilet ({type(e).__name__}), bruker hurtiglager fra {cached}", file=sys.stderr)
        return old, True
    GTS_CACHE.mkdir(parents=True, exist_ok=True)
    w.to_parquet(f)
    meta.write_text(json.dumps({"fetched_at": now.isoformat()}))
    return w, False


def current_inputs(station: str, today: pd.Timestamp, extend_until: float = np.inf
                   ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, bool]:
    start = today - pd.Timedelta(days=HISTORY_DAYS)
    q = hydapi.daily_discharge(station, start.strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d"))[["q"]]
    hq = hydapi.hourly_discharge(station, (today - pd.Timedelta(hours=HOURLY_HISTORY)).strftime("%Y-%m-%d"),
                                 today.strftime("%Y-%m-%d")).dropna()
    # f.eks. stasjon ute av drift: uten siste nivå kan verken døgn- eller timesmodellen kjøres
    if hq.empty or today - hq.index[-1] > pd.Timedelta(hours=MAX_AGE):
        raise ValueError(f"ingen timesmålinger siste {MAX_AGE} timer")
    w, from_cache = gts_state(station, today, extend_until)
    w = w[w.index >= start]
    fch = openmeteo.live_hourly(station, FC_MODEL)
    return w.join(q, how="left").asfreq("D"), hq, openmeteo.daily_forecasts(fch), fch, from_cache


def measured(station: str, today: pd.Timestamp) -> tuple[pd.Series, pd.Series]:
    """Bare målt døgn- og timesvannføring, for seksjoner uten prognose."""
    q = hydapi.daily_discharge(station, (today - pd.Timedelta(days=OBSERVED_DAYS)).strftime("%Y-%m-%d"),
                               today.strftime("%Y-%m-%d"))["q"].dropna()
    hq = hydapi.hourly_discharge(station, (today - pd.Timedelta(hours=OBSERVED_HOURS)).strftime("%Y-%m-%d"),
                                 today.strftime("%Y-%m-%d")).dropna()
    return q, hq


def upstream_inputs(station: str, today: pd.Timestamp, inputs: dict) -> tuple[pd.Series, pd.Series] | None:
    """Døgn- og timesvannføring ved stasjonen oppstrøms. Er den selv en prognosestasjon, er dataene allerede
    hentet; ellers hentes de nå. None hvis det feiler (da mangler `up_*`, som modellen tåler)."""
    if isinstance(inputs.get(station), tuple):
        df, hq = inputs[station][:2]
        return df["q"].astype(float), hq
    try:
        start = today - pd.Timedelta(days=HISTORY_DAYS)
        q = hydapi.daily_discharge(station, start.strftime("%Y-%m-%d"), today.strftime("%Y-%m-%d"))["q"]
        hq = hydapi.hourly_discharge(station, (today - pd.Timedelta(hours=HOURLY_HISTORY)).strftime("%Y-%m-%d"),
                                     today.strftime("%Y-%m-%d")).dropna()
        if q.dropna().empty or hq.empty:
            raise ValueError("ingen målinger")
        return q.astype(float), hq.astype(float)
    except Exception as e:
        print(f"::warning::{station} (oppstrøms): kunne ikke hente data ({type(e).__name__}: {e})", file=sys.stderr)
        return None


def fetch_all(stations: list[str], today: pd.Timestamp) -> dict[str, tuple | Exception]:
    """Henter inndata for alle stasjoner parallelt. En feilet stasjon gir unntaket i stedet for data."""
    extend_until = time.monotonic() + GTS_EXTEND_S

    def one(st):
        try:
            return current_inputs(st, today, extend_until)
        except Exception as e:  # én utilgjengelig kilde skal ikke stoppe de andre elvene
            return e
    with ThreadPoolExecutor(FETCH_WORKERS) as ex:
        return dict(zip(stations, ex.map(one, stations)))


def predict_all(today: pd.Timestamp | None = None) -> tuple[pd.DataFrame, dict]:
    today = (today or pd.Timestamp.today()).normalize()
    models = {(h, n): joblib.load(MODELS / f"h{h}_{n}.joblib") for h in features.HORIZONS for n in QUANTILES}
    calib = {int(h): v for h, v in json.loads((MODELS / "calibration.json").read_text()).items()}
    hmodels = {n: joblib.load(MODELS / f"hourly_{n}.joblib") for n in QUANTILES}
    hcal = {int(k): v for k, v in json.loads((MODELS / "hourly_calibration.json").read_text()).items()}
    hk = sorted(hcal)
    ups = models[(1, "p50")].get("upstream") or {}
    mix, first = calibration.load(MODELS / calibration.FILE) if (MODELS / calibration.FILE).exists() else ({}, {})
    net = lstm.Bundle.load() if mix and lstm.FILE.exists() else None
    net_ups = net.meta["upstream"] if net else {}
    rivers = load_rivers()
    # seksjoner med `forecast: false` får bare målt vannføring
    observe = [r for r in rivers if r.get("forecast") is False]
    rivers = [r for r in rivers if r.get("forecast") is not False]
    t0 = time.perf_counter()
    inputs = fetch_all(list(dict.fromkeys(r["station"] for r in rivers)), today)
    timing = {"fetch_s": time.perf_counter() - t0, "predict_s": 0.0,
              "gts_cached": sum(1 for v in inputs.values() if not isinstance(v, Exception) and v[4])}
    rows, obs, hrows, failed, errors = [], [], [], [], {}
    by_station = {}
    for r in rivers:
        by_station.setdefault(r["station"], []).append(r)
    for st, secs in by_station.items():
        if isinstance(inputs[st], Exception):
            e = inputs[st]
            print(f"::warning::{st}: kunne ikke hente data ({type(e).__name__}: {e})", file=sys.stderr)
            errors[st] = f"henting: {type(e).__name__}: {str(e)[:200]}"
            failed.extend(r["id"] for r in secs)
            continue
        try:  # én stasjon med uventede data skal ikke stoppe de andre
            df, hq, fc, fch, _ = inputs[st]
            t0 = time.perf_counter()
            issue = df["q"].last_valid_index()
            d = df["q"].dropna().iloc[-OBSERVED_DAYS:]
            hobs = hq[hq.index > hq.index[-1] - pd.Timedelta(hours=OBSERVED_HOURS)]
            days = []
            # klokkeslett (UTC) for siste timesmåling, regnet fra starten av dagen etter issue
            hour = int(np.clip((hq.index[-1] - issue - pd.Timedelta(days=1)) / pd.Timedelta(hours=1), 0, 23))
            # stasjonen oppstrøms er lagret i hver modell, og kan være ulik hvis de er trent til ulik tid
            above = {ups[st][0] if st in ups else None, net_ups.get(st)} - {None}
            above = {a: upstream_inputs(a, today, inputs) for a in above}
            u = above.get(ups[st][0]) if st in ups else None
            up = (*u, ups[st][1]) if u else None
            for h in features.HORIZONS:
                if h >= 2 and pd.isna(fc[f"rr_fc{h}"].get(issue)):
                    break
                m = models[(h, "p50")]
                X = features.build(df, h, "wx_fc", hq=hq, hour=hour, fc=fc, up=up, opts=m.get("opts", ()))
                X["station"] = pd.Categorical([st] * len(X), categories=models[(h, "p50")]["stations"])
                sig = (models[(h, "p50")].get("signatures") or {}).get(st)
                if sig:  # feltsignaturen er beregnet fra hele historikken ved trening
                    features.add_signature(X, sig, h)
                x = X.loc[[issue]]
                row = {"station": st, "issue_date": issue, "date": issue + pd.Timedelta(days=h),
                       "horizon": h, "q_yesterday": float(df.loc[issue, "q"]), "q_now": float(hq.iloc[-1]),
                       "q_now_time": hq.index[-1]}
                for n in QUANTILES:
                    m = models[(h, n)]
                    # reindex: stasjoner modellen ikke har signatur for får manglende verdier
                    row[n] = float(x["lq0"].iloc[0] + x["base"].iloc[0]
                                   + m["model"].predict(x.reindex(columns=m["cols"]))[0])  # log1p
                row["rr_forecast"] = float(df["rr"].get(row["date"]) if h == 1 else fc[f"rr_fc{h}"].get(issue))
                row["tm_forecast"] = float(df["tm"].get(row["date"]) if h == 1 else fc[f"tm_fc{h}"].get(issue))
                days.append(row)
            y = None
            if net and st in net.known and len(df.loc[:issue]) >= lstm.WARM:
                try:
                    y = net.station(st, df, hq, fc, issue, hour, above.get(net_ups.get(st)))
                except Exception as e:  # XGBoost klarer seg alene
                    print(f"::warning::{st}: nettet feilet ({type(e).__name__}: {e}), bruker XGBoost alene", file=sys.stderr)
            hours = hourly_paths(st, hq, fch, df, hmodels, u[1] if u else None)
            path = []  # døgnmodellene uten timesmodellen: det er dem timesprognosen trekkes mot
            for row in days:
                h, p = row["horizon"], np.array([row[n] for n in QUANTILES])
                mean = hourly.day_means(hq, hq.index[-1:], np.expm1(hours["p50"].to_numpy()[None]),
                                        pd.DatetimeIndex([row["date"]]))[0]
                # hver modell for seg lagres i arkivet, så verify_live.py kan vise hvem som treffer best
                row["p50_xgb"], row["p50_net"] = np.expm1(p[1]), np.nan if y is None else np.expm1(y[h - 1, 1])
                row["p50_hour"] = mean
                if y is None:
                    own = p + [-calib[h]["p10"], 0.0, calib[h]["p90"]]
                else:
                    p = calibration.blend(p, y[h - 1], mix[h]["w"])
                    own = calibration.apply(p, mix[h])
                path.append({"horizon": h, **dict(zip(QUANTILES, own))})
                if h in first and not np.isnan(mean):
                    c = calibration.at(first[h], hour)
                    own = calibration.apply(calibration.shift(p, np.log1p(mean), c["w"]), c)
                row.update(zip(QUANTILES, map(float, own)))
            hourly_q = predict_hourly(hours, hq, fch, hcal, hk, path, issue)
            for row in days:
                # kvantilkryssing kan skje med separate modeller – sorter
                row["p10"], row["p50"], row["p90"] = sorted(float(np.expm1(row[n])) for n in QUANTILES)
            # prognosen er per målestasjon; status og sannsynligheter per seksjon
            for r in secs:
                t = r["thresholds"]
                obs.append(pd.DataFrame({"river": r["id"], "time": d.index, "q": d.values, "resolution": "day"}))
                obs.append(pd.DataFrame({"river": r["id"], "time": hobs.index, "q": hobs.values, "resolution": "hour"}))
                for row in days:
                    rows.append(row | {"river": r["id"], **classified(row["p10"], row["p50"], row["p90"], t, optimal=True)})
                hrows.append(hourly_q.assign(river=r["id"], **pd.DataFrame(
                    [classified(*v, t) for v in hourly_q[["p10", "p50", "p90"]].to_numpy()], index=hourly_q.index)))
            timing["predict_s"] += time.perf_counter() - t0
        except Exception as e:
            print(f"::warning::{st}: prognosen feilet ({type(e).__name__}: {e})", file=sys.stderr)
            errors[st] = f"prognose: {type(e).__name__}: {str(e)[:200]}"
            failed.extend(r["id"] for r in secs)
    for r in observe:
        try:
            d, hobs = measured(r["station"], today)
        except Exception as e:
            print(f"::warning::{r['station']}: kunne ikke hente målinger ({type(e).__name__}: {e})", file=sys.stderr)
            failed.append(r["id"])
            continue
        obs.append(pd.DataFrame({"river": r["id"], "time": d.index, "q": d.values, "resolution": "day"}))
        obs.append(pd.DataFrame({"river": r["id"], "time": hobs.index, "q": hobs.values, "resolution": "hour"}))
    if not rows:
        raise RuntimeError(f"ingen elver fikk prognose (feilet: {failed})")
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / "latest.parquet")
    pd.concat(obs, ignore_index=True).to_parquet(OUT / "observed.parquet")
    pd.concat(hrows, ignore_index=True).to_parquet(OUT / "hourly.parquet")
    (OUT / "run.json").write_text(json.dumps({"run_at": pd.Timestamp.now(tz="UTC").isoformat(), "failed": failed,
                                           "errors": errors, **timing}))
    return out, timing


def classified(p10: float, p50: float, p90: float, t: dict, optimal: bool = False) -> dict:
    out = {"status": classify.LABELS[classify.interval(p50, t)],
           "prob_paddleable": classify.prob_between(t["minimum"], t["maximum"], p10, p50, p90)}
    if optimal:
        out["prob_optimal"] = classify.prob_between(t["optimum"], t["maximum"], p10, p50, p90)
    return out


def hourly_paths(station: str, hq: pd.Series, fch: pd.DataFrame, df: pd.DataFrame, models: dict,
                 up: pd.Series | None = None) -> pd.DataFrame:
    """Timesmodellens egne p10/p50/p90 (log1p) for hver time k = 1–48 t etter siste timesmåling."""
    sig = (models["p50"].get("signatures") or {}).get(station)
    X = hourly.build(hq, fch, df, hq.index[-1:], ks=range(1, hourly.MAX_K + 1), with_target=False, sig=sig, up=up)
    X["station"] = pd.Categorical([station] * len(X), categories=models["p50"]["stations"])
    lq = X["lq_now"].to_numpy()
    return pd.DataFrame({n: lq + m["model"].predict(X.reindex(columns=m["cols"])) for n, m in models.items()},
                        index=X["k"].to_numpy()).reindex(range(1, hourly.MAX_K + 1))


def predict_hourly(raw: pd.DataFrame, hq: pd.Series, fch: pd.DataFrame, calib: dict, ks: list[int], days: list[dict],
                   issue: pd.Timestamp) -> pd.DataFrame:
    """p10/p50/p90 for hver time 1–48 t etter siste timesmåling, gradvis blandet med døgnprognosen.

    `raw` er fra `hourly_paths`. `days` er døgnprognosene i log1p-rom (døgn h plottes kl. 12 UTC på dato issue + h).
    """
    T = hq.index[-1]
    raw = raw.dropna()
    k = raw.index.to_numpy()
    adj = {"p10": -np.interp(k, ks, [calib[x]["p10"] for x in ks]), "p50": 0.0,
           "p90": np.interp(k, ks, [calib[x]["p90"] for x in ks])}
    out = pd.DataFrame({"issue_time": T, "time": T + pd.to_timedelta(k, unit="h"), "k": k})
    a = np.clip((k - BLEND_K0) / (BLEND_K1 - BLEND_K0), 0, 1) if days else np.zeros(len(k))
    pos = ((out["time"] - issue - pd.Timedelta(hours=12)) / pd.Timedelta(days=1)).to_numpy()
    hs = [d["horizon"] for d in days]
    for n in QUANTILES:
        lh = raw[n].to_numpy() + adj[n]
        ld = np.interp(pos, hs, [d[n] for d in days]) if days else lh
        out[n] = np.expm1((1 - a) * lh + a * ld)
    out[["p10", "p50", "p90"]] = np.sort(out[["p10", "p50", "p90"]].to_numpy(), axis=1)
    out["rr"] = fch["rr_l0"].reindex(out["time"]).to_numpy()
    return out
