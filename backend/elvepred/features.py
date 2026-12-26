"""Features for direkte multi-horisont-prediksjon.

Utstedelsesdag t = siste dag med observert døgnvannføring (i går). For horisont h brukes
observasjoner til og med t og vær/HBV-verdier for t+1..t+h (prognose i drift,
arkivverdier i trening). h=1 er i dag.

Nowcast: i tillegg brukes timesmålinger fra i dag fram til klokkeslett `hour` (UTC).
I trening lages én rad per (dag, time) for HOURS, slik at modellen fungerer uansett
når på døgnet den kjøres.

Vær framover (`weather`):
- "gts": GTS-nedbør/temp/snø og NVEs HBV-prognose. Kan ikke etterprøves på ekte prognoser.
- "wx_perfect": bare nedbør og temperatur, fasit fra GTS-arkivet.
- "wx_fc": bare nedbør og temperatur, fra arkiverte værprognoser (Open-Meteo, fra mars 2024).
- "wx_mixed": som wx_fc der arkivet finnes, ellers fasit – for trening på lang historikk.

Tillegg (`opts`, se OPTIONS): uten dem gir modulen nøyaktig de samme tallene som før, så modeller trent på det
gamle oppsettet virker fortsatt.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from elvepred import upstream
from elvepred.clients import openmeteo
from elvepred.settings import DATA, load_stations

HORIZONS = list(range(1, 10))
HOURS = (3, 9, 15, 21)
OPTIONS = {
    "next": "regn, temperatur og smelting på selve måldøgnet (etter kl. 06 UTC), som ligger i neste GTS-døgn",
    "today": "dag 1 regnes fra det som alt er målt i dag, i stedet for gårsdagens døgnmiddel",
}


def load_hourly(station: str) -> pd.Series:
    return pd.read_parquet(DATA / "raw" / "hydapi_hourly" / f"{station}.parquet")["q"].dropna()


def load_station(station: str) -> pd.DataFrame:
    q = pd.read_parquet(DATA / "raw" / "hydapi" / f"{station}.parquet")[["q"]]
    w = pd.read_parquet(DATA / "raw" / "gts" / f"{station}.parquet")
    df = w.join(q, how="left")
    return df.asfreq("D")


def _past(df: pd.DataFrame) -> pd.DataFrame:
    lq = np.log1p(df["q"])
    f = pd.DataFrame(index=df.index)
    f["lq0"] = lq
    for k in (1, 2, 3, 7):
        f[f"dlq{k}"] = lq - lq.shift(k)
    f["lq_mean7"] = lq.rolling(7, min_periods=5).mean()
    f["lq_mean30"] = lq.rolling(30, min_periods=20).mean()
    f["lq_min30"] = lq.rolling(30, min_periods=20).min()
    f["lq_max7"] = lq.rolling(7, min_periods=5).max()
    # hvor langt under siste topp og hvor lenge siden: skiller tidlig og sen resesjon
    f["dlq_max7"] = lq - f["lq_max7"]
    f["days_since_max"] = lq.rolling(7, min_periods=5).apply(lambda x: len(x) - 1 - np.argmax(x), raw=True)
    f["rr0"] = df["rr"]
    for k in (3, 7, 14, 30):
        f[f"rr_sum{k}"] = df["rr"].rolling(k, min_periods=1).sum()
    f["tm0"] = df["tm"]
    f["tm_mean3"] = df["tm"].rolling(3, min_periods=1).mean()
    f["tm_mean7"] = df["tm"].rolling(7, min_periods=1).mean()
    f["swe0"] = df["swe"]
    f["dswe7"] = df["swe"] - df["swe"].shift(7)
    f["qtt_sum3"] = df["qtt"].rolling(3, min_periods=1).sum()
    f["qtt_sum7"] = df["qtt"].rolling(7, min_periods=1).sum()
    f["hbv0"] = df["gwb_q"]
    f["hbv_sum7"] = df["gwb_q"].rolling(7, min_periods=1).sum()
    f["lhbv0"] = np.log1p(df["gwb_q"])
    f["dlhbv3"] = f["lhbv0"] - f["lhbv0"].shift(3)
    f["soil0"] = df["gwb_sssrel"]
    f["gw0"] = df["gwb_gwt"]
    doy = df.index.dayofyear
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return f


def _future(df: pd.DataFrame, h: int) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    for k in range(1, h + 1):
        f[f"rr_f{k}"] = df["rr"].shift(-k)
    fut = lambda col: pd.concat([df[col].shift(-k) for k in range(1, h + 1)], axis=1)
    f["rr_fsum"] = fut("rr").sum(axis=1, min_count=h)
    f["qtt_fsum"] = fut("qtt").sum(axis=1, min_count=h)
    f["tm_fmean"] = fut("tm").mean(axis=1)
    f["dswe_f"] = df["swe"].shift(-h) - df["swe"]
    f["hbv_fh"] = df["gwb_q"].shift(-h)
    f["hbv_fsum"] = fut("gwb_q").sum(axis=1, min_count=h)
    f["dlhbv_f"] = np.log1p(df["gwb_q"].shift(-h)) - np.log1p(df["gwb_q"])
    return f


def load_forecasts(station: str, model: str) -> pd.DataFrame | None:
    """None hvis arkivet ikke er hentet ennå; wx_mixed bruker da fasit for hele perioden."""
    f = DATA / "raw" / "forecasts" / model / f"{station}.parquet"
    return pd.read_parquet(f) if f.exists() else None


@lru_cache(maxsize=None)
def issued_forecasts(station: str, model: str, hour: int | None = None) -> pd.DataFrame | None:
    """Døgnprognosene regnet fra timesarkivet, med dag 10 og regnet time for time rundt måldøgnet
    (`openmeteo.daily_forecasts`). `hour`: utstedelsesklokkeslettet som ledetiden regnes fra."""
    f = DATA / "raw" / "forecasts" / model / f"{station}_hourly.parquet"
    if not f.exists():
        return load_forecasts(station, model)
    return openmeteo.daily_forecasts(pd.read_parquet(f), hour=hour).astype("float32")


@lru_cache
def regulation() -> dict[str, float]:
    code = {"unregulated": 0.0, "partly": 1.0, "regulated": 2.0}
    return {r["station"]: code.get(r.get("regulation"), np.nan) for r in load_stations()}


def _future_wx(df: pd.DataFrame, h: int, fc: pd.DataFrame | None, mixed: bool = False) -> pd.DataFrame:
    """Framtidig vær kun fra nedbør og temperatur. fc=None gir fasit (GTS-arkivet).
    k=1 (GTS-døgnet som slutter 06 UTC i dag) er observert når modellen kjører, så det tas alltid fra GTS.

    `wx_fc` er 1 når været framover er en ekte prognose og 0 når det er fasit, så modellen kan lære hvor mye
    den skal stole på været (i drift alltid 1). For h=1 sier den bare om raden er fra prognoseperioden."""
    rr, tm = {}, {}
    from_fc = pd.Series(0.0 if fc is None else 1.0, index=df.index)
    if fc is not None and mixed:
        from_fc = fc["rr_fc2"].reindex(df.index).notna().astype(float)
    for k in range(1, h + 1):
        rr[k], tm[k] = df["rr"].shift(-k), df["tm"].shift(-k)
        if fc is not None and k >= 2:
            frr, ftm = fc[f"rr_fc{k}"].reindex(df.index), fc[f"tm_fc{k}"].reindex(df.index)
            if mixed:
                has = frr.notna() & ftm.notna()
                frr, ftm = frr.where(has, rr[k]), ftm.where(has, tm[k])
                from_fc = from_fc.where(has, 0.0)
            rr[k], tm[k] = frr, ftm
    f = pd.DataFrame(index=df.index)
    f["wx_fc"] = from_fc
    for k in range(1, h + 1):
        f[f"rr_f{k}"] = rr[k]
    R, T = pd.concat(rr.values(), axis=1), pd.concat(tm.values(), axis=1)
    f["rr_fsum"] = R.sum(axis=1, min_count=h)
    f["rr_fmax"] = R.max(axis=1)
    f["tm_fmean"] = T.mean(axis=1)
    f["tm_f1"] = tm[1]
    f["pdd_fsum"] = T.clip(lower=0).sum(axis=1, min_count=h)  # graddager → snøsmelting
    f["rain_fsum"] = R.where(T.values > 0.5, 0).sum(axis=1, min_count=h)
    f = f.join(_snow_forward(df["swe"], R.to_numpy(float), T.to_numpy(float)))
    return f


DDF, T_MELT, T_RAIN = 3.5, 0.0, 0.5  # mm/°C/døgn, °C, °C


def snow_model(swe0: np.ndarray, R: np.ndarray, T: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(smelting, regn, regn på snø, snø igjen) per døgn framover, alle (rader, døgn). Uten hull i inndata."""
    s = swe0.astype(float).copy()
    n, h = R.shape
    melt, ros, left = np.zeros((n, h)), np.zeros((n, h)), np.zeros((n, h))
    for k in range(h):
        r, t = R[:, k], T[:, k]
        s += np.where(t <= T_RAIN, r, 0.0)
        m = np.minimum(s, DDF * np.clip(t - T_MELT, 0, None))
        s -= m
        melt[:, k] = m
        ros[:, k] = np.where((t > T_RAIN) & (s > 5), r, 0.0)
        left[:, k] = s
    return melt, np.where(T > T_RAIN, R, 0.0), ros, left


def _filled(swe0: pd.Series, R: np.ndarray, T: np.ndarray) -> tuple[pd.Series, np.ndarray, np.ndarray]:
    # Hull i vær eller snø fylles i stedet for å gi NaN: manglende verdier her var så sjeldne i treningen at
    # XGBoost lærte en tilfeldig retning for dem (i eval_fast ga ett manglende temperaturdøgn +0.9 i log-q).
    swe0 = swe0.ffill(limit=7).fillna(0.0)
    mean = np.nansum(T, axis=1, keepdims=True) / np.maximum((~np.isnan(T)).sum(axis=1, keepdims=True), 1)
    return swe0, np.nan_to_num(R, nan=0.0), np.where(np.isnan(T), mean, T)


def _snow_forward(swe0: pd.Series, R: np.ndarray, T: np.ndarray) -> pd.DataFrame:
    """Graddagsmodell for snøen i feltet framover, startet fra seNorges snømengde i dag.

    Treet ser ellers bare snø nå og temperatur framover hver for seg, og må selv finne at smeltingen
    begrenses av snøen som ligger. Her regnes det ut: smelting = min(snø, DDF · graddager), nedbør
    under T_RAIN legges til snøen, regn på snødekke telles for seg (det renner fort av)."""
    swe0, R, T = _filled(swe0, R, T)
    melt, rain, ros, left = snow_model(swe0.to_numpy(float), R, T)
    return pd.DataFrame({
        "melt_fsum": melt.sum(axis=1),
        "melt_flast2": melt[:, -2:].sum(axis=1),  # smelting de siste døgnene før målet slår mest ut
        "ros_fsum": ros.sum(axis=1),
        "liq_fsum": melt.sum(axis=1) + rain.sum(axis=1),  # regn + smelting: vannet som når bakken
        "swe_fh": left[:, -1],
        "melt_frac": melt.sum(axis=1) / (swe0.to_numpy(float) + 1),
    }, index=swe0.index)


def future_weather(df: pd.DataFrame, h: int, fc: pd.DataFrame | None, mixed: bool) -> tuple[np.ndarray, np.ndarray]:
    """Nedbør og temperatur i GTS-døgnene t+1..t+h, (rader, h): prognose der den finnes og brukes, ellers fasit."""
    R, T = np.full((len(df), h), np.nan), np.full((len(df), h), np.nan)
    for k in range(1, h + 1):
        r, t = df["rr"].shift(-k), df["tm"].shift(-k)
        if fc is not None and k >= 2:
            frr, ftm = (fc[c].reindex(df.index) if c in fc else pd.Series(np.nan, df.index)
                        for c in (f"rr_fc{k}", f"tm_fc{k}"))
            has = frr.notna() & ftm.notna()
            r, t = (frr.where(has, r), ftm.where(has, t)) if mixed else (frr, ftm)
        R[:, k - 1], T[:, k - 1] = r, t
    return R, T


# Andel av et GTS-døgn (06–06 UTC) i hver bolk av TARGET_HOURS når vi ikke vet når på døgnet det regnet
_SHARE = (12 / 24, 6 / 24, 6 / 24, 5 / 24)


def _next_day(df: pd.DataFrame, h: int, R: np.ndarray, T: np.ndarray, fc: pd.DataFrame | None) -> pd.DataFrame:
    """Været på selve måldøgnet. Vannføringsdøgnet går fra midnatt til midnatt, men GTS-døgn t+h slutter kl. 06 UTC den
    dagen. Regn og smelting etter kl. 06 ligger i GTS-døgn t+h+1, som modellen ellers aldri ser. I timesmodellen løfter
    20 mm regn på dagtid i måldøgnet døgnmiddelet med 24 % i en typisk elv (median av 143 stasjoner)."""
    swe0, Rf, Tf = _filled(df["swe"], R, T)
    melt, rain, _, _ = snow_model(swe0.to_numpy(float), Rf, Tf)
    f = pd.DataFrame({"rr_next": Rf[:, h], "tm_next": Tf[:, h], "melt_next": melt[:, h],
                      "liq_next": melt[:, h] + rain[:, h]}, index=df.index)
    for j, share in enumerate(_SHARE):
        even = share * Rf[:, h if j else h - 1]
        known = fc[f"rr_h{h}_{j}"].reindex(df.index).to_numpy(float) if fc is not None and f"rr_h{h}_{j}" in fc else np.nan
        f[f"rr_t{j}"] = np.where(np.isnan(known), even, known)
    return f


def _today(X: pd.DataFrame) -> pd.Series:
    """Utgangspunktet for dag 1, som tillegg til gårsdagens log-vannføring: snittet av det som alt er målt i dag og siste
    nivå resten av døgnet. Ellers må trærne bruke det meste av kapasiteten på å gjenskape målingene. 0 uten målinger.

    For dag 2–9 hjelper det ikke å starte fra siste måling: midt i en flomtopp blir prognosen da for høy."""
    done = (X["hour"] + 1) / 24
    now = np.expm1(X["lq_now"])
    day = done * np.expm1(X["lq_sofar"]).fillna(now) + (1 - done) * now
    return (np.log1p(day) - X["lq0"]).fillna(0.0)


def _nowcast(hq: pd.Series, index: pd.DatetimeIndex, hour: int) -> pd.DataFrame:
    """Dagens timesmålinger for t+1 fram til `hour` UTC."""
    if hq.empty:  # stasjon uten timesmålinger: alt mangler, men døgnmodellen kan fortsatt brukes
        f = pd.DataFrame(np.nan, index=index, columns=["lq_now", *(f"dlq_now{k}h" for k in (3, 6, 12, 24)), "lq_sofar"])
        return f.assign(hour=hour)
    lq = np.log1p(hq)
    sofar = lq.rolling(f"{hour + 1}h").mean()
    now = index + pd.Timedelta(days=1, hours=hour)
    at = lambda s, ts: s.reindex(ts, method="ffill", tolerance=pd.Timedelta("3h")).values
    f = pd.DataFrame(index=index)
    f["lq_now"] = at(lq, now)
    for k in (3, 6, 12, 24):
        f[f"dlq_now{k}h"] = f["lq_now"] - at(lq, now - pd.Timedelta(hours=k))
    f["lq_sofar"] = at(sofar, now)
    f["hour"] = hour
    return f


def load_upstream(station: str) -> tuple[pd.Series, pd.Series, float] | None:
    """(døgn- og timesvannføring, andel av feltet) for nærmeste stasjon oppstrøms, eller None."""
    p = upstream.pairs().get(station)
    if p is None or not (DATA / "raw" / "hydapi" / f"{p[0]}.parquet").exists():
        return None
    return pd.read_parquet(DATA / "raw" / "hydapi" / f"{p[0]}.parquet")["q"], load_hourly(p[0]), p[1]


def _upstream(up: tuple[pd.Series, pd.Series, float], index: pd.DatetimeIndex, lq0: pd.Series,
              hour: int | None) -> pd.DataFrame:
    """Vannføring ved stasjonen oppstrøms. Et slipp fra magasin eller en flombølge der viser seg her
    før den når stasjonen nedstrøms, og andelen av vannet som kommer ovenfra sier hvor mye det betyr."""
    q, hq, share = up
    lu = np.log1p(q.reindex(index))
    f = pd.DataFrame(index=index)
    f["up_share"] = share
    f["up_rel0"] = lu - lq0
    f["up_rel_anom"] = f["up_rel0"] - f["up_rel0"].rolling(30, min_periods=20).mean()
    for k in (1, 3):
        f[f"up_dlq{k}"] = lu - lu.shift(k)
    if hour is not None:
        lh = np.log1p(hq)
        now = index + pd.Timedelta(days=1, hours=hour)
        at = lambda ts: lh.reindex(ts, method="ffill", tolerance=pd.Timedelta("3h")).values
        f["up_dlq_now"] = at(now) - lu
        f["up_dlq_now6h"] = at(now) - at(now - pd.Timedelta(hours=6))
    return f


def build(df: pd.DataFrame, h: int, weather: str | None = "gts", hq: pd.Series | None = None,
          hour: int | None = None, fc: pd.DataFrame | None = None,
          up: tuple[pd.Series, pd.Series, float] | None = None, opts=()) -> pd.DataFrame:
    """Featurematrise for horisont h med mål `y` = log1p(q[t+h]) - log1p(q[t]) - `base`.

    up: (døgn- og timesvannføring, feltandel) for stasjonen oppstrøms (`load_upstream`); uten den mangler
    `up_*`-kolonnene, og modellen behandler dem som manglende verdier.
    opts: tillegg fra OPTIONS. `base` er 0 uten «today» og for h > 1."""
    parts = [_past(df)]
    if weather == "gts":
        parts.append(_future(df, h))
    elif weather == "wx_perfect":
        parts.append(_future_wx(df, h, None))
    elif weather in ("wx_fc", "wx_mixed"):
        parts.append(_future_wx(df, h, fc, mixed=weather == "wx_mixed"))
    if hq is not None:
        parts.append(_nowcast(hq, df.index, hour))
    if up is not None:
        parts.append(_upstream(up, df.index, parts[0]["lq0"], hour if hq is not None else None))
    if "next" in opts:
        fc = None if weather == "wx_perfect" else fc
        R, T = future_weather(df, h + 1, fc, mixed=weather == "wx_mixed")
        parts.append(_next_day(df, h, R, T, fc))
    X = pd.concat(parts, axis=1)
    if hq is not None:
        X["dlq_now"] = X["lq_now"] - X["lq0"]
    X["base"] = _today(X) if "today" in opts and h == 1 and hq is not None else 0.0
    X["y"] = np.log1p(df["q"].shift(-h)) - X["lq0"] - X["base"]
    return X


def signature(df: pd.DataFrame, until: str | None = None) -> dict[str, float]:
    """Faste egenskaper ved feltet, beregnet fra stasjonens egen historikk (til og med `until`).

    Gir modellen et mål på hvor fort akkurat denne elva faller og svinger, så raske felt med kort historikk
    (f.eks. Lysakerelva fra 2020) ikke arver resesjonen til trege, innsjørike felt.
    """
    d = df.loc[:until] if until else df
    lq = np.log1p(d["q"])
    d1 = lq.diff()
    dry = (d["rr"].rolling(3, min_periods=1).sum() < 3) & (d1 < 0)
    high = lq > lq.quantile(0.9)
    q = d["q"].dropna()
    # Resesjonskurve -dq/dt = a·q^b (Brutsaert–Nieber), tilpasset medianer i 10 nivåbånd på tørre dager
    dq = d["q"].diff()
    ok = dry & (dq < 0) & (d["q"] > 0)
    x, yv = np.log(((d["q"] + d["q"].shift()) / 2)[ok]), np.log(-dq[ok])
    bins = pd.qcut(x, 10, duplicates="drop")
    xb, yb = x.groupby(bins, observed=True).median(), yv.groupby(bins, observed=True).median()
    b = float(np.clip(np.polyfit(xb, yb, 1)[0], 0.5, 3.0))
    loga = float(np.median(yb - b * xb))  # konsistent med avklippet b
    return {
        "sig_rec": float(d1[dry].median()),  # typisk døgnlig fall i log-vannføring når det er tørt
        "sig_rec_hi": float(d1[dry & high].median()),  # samme etter flomtopper
        "sig_flash": float(q.diff().abs().sum() / q.sum()),  # Richards-Baker-indeks
        "sig_lq_range": float(lq.quantile(0.95) - lq.quantile(0.05)),
        "sig_rec_loga": float(loga),
        "sig_rec_b": b,
        "sig_q01": float(q.quantile(0.01)),
    }


def recession(q0: np.ndarray, h: float, sig: dict) -> np.ndarray:
    """Endring i log1p-vannføring etter h døgn uten nedbør, fra stasjonens resesjonskurve."""
    a, b = np.exp(sig["sig_rec_loga"]), sig["sig_rec_b"]
    q0 = np.maximum(np.asarray(q0, dtype=float), 1e-6)
    if abs(b - 1) < 0.02:
        qh = q0 * np.exp(-a * h)
    else:
        base = q0 ** (1 - b) - (1 - b) * a * h
        qh = np.where(base > 0, np.abs(base) ** (1 / (1 - b)), 0.0)
    qh = np.clip(qh, min(sig["sig_q01"], q0.min()), q0)
    return np.log1p(qh) - np.log1p(q0)


def add_signature(X: pd.DataFrame, sig: dict, h: int) -> None:
    """Feltsignatur som faste kolonner, pluss `rec_h`: forventet fall de neste h døgnene hvis det er tørt."""
    for k, v in sig.items():
        X[k] = v
    X["rec_h"] = recession(np.expm1(X["lq0"].to_numpy()), h, sig)
    if "lq_now" in X:  # samme fra siste timesmåling, som ligger 1 døgn + `hour` timer etter t
        rest = np.clip(h - 1 - X["hour"].to_numpy() / 24, 0, None)
        X["rec_h_now"] = recession(np.expm1(X["lq_now"].fillna(X["lq0"]).to_numpy()), rest, sig) + X["dlq_now"].fillna(0)


def dataset(stations: list[str], h: int, weather: str | None = "gts", nowcast: bool = True,
            fc_model: str = "ecmwf_ifs025", sig_until: str | bool | None = None,
            upstream: bool = False, opts=()) -> pd.DataFrame:
    """Treningsdata for alle stasjoner. Kolonner utenom features: NON_FEATURES.

    sig_until: legg til feltsignaturer (`signature`) beregnet til og med denne datoen, eller fra all historikk
    hvis True. upstream: legg til vannføring ved stasjonen oppstrøms (`up_*`). opts: tillegg fra OPTIONS.

    Vannføringen modellen gir, er expm1(lq0 + base + modell)."""
    parts = []
    use_fc = weather in ("wx_fc", "wx_mixed")
    for st in stations:
        df = load_station(st)
        sig = signature(df, None if sig_until is True else sig_until) if sig_until else {}
        hq = load_hourly(st) if nowcast else None
        up = load_upstream(st) if upstream else None
        fc = (issued_forecasts(st, fc_model) if opts else load_forecasts(st, fc_model)) if use_fc else None
        if weather == "wx_fc" and fc is None:  # ingen ekte prognoser: radene skal falle ut av testen, ikke få fasit
            fc = pd.DataFrame(columns=[f"{v}_fc{k}" for v in ("rr", "tm") for k in range(2, 11)], dtype=float)
        for hour in (HOURS if nowcast else (None,)):
            X = build(df, h, weather, hq, hour, fc, up, opts)
            X["station"] = st
            if sig:
                add_signature(X, sig, h)
            X["q0"] = df["q"]
            X["q_true"] = df["q"].shift(-h)
            X = X.dropna(subset=["y", "lq0", "dlq1"])
            if opts:  # halverer minnebruken; XGBoost regner uansett med float32
                X = X.astype({c: "float32" for c in X.columns if c not in ("station", "q0", "q_true")})
            parts.append(X)
    d = pd.concat(parts)
    d["station"] = d["station"].astype(pd.CategoricalDtype(stations))
    d.index.name = "date"
    return d.reset_index()


NON_FEATURES = ("date", "y", "q0", "q_true", "base")
