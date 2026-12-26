"""Open-Meteo Previous Runs API – arkiverte værprognoser med ledetid 0–7 døgn (fra mars 2024).

`<var>_previous_dayN` for et tidspunkt er verdien fra modellkjøringen N døgn før tidspunktets dato.
Brukes til å trene og evaluere på ekte prognoser i stedet for fasitvær.
"""
import threading
import time

import httpx
import numpy as np
import pandas as pd
from pyproj import Transformer

from elvepred.clients import gts, http

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
ARCHIVE_START = "2024-03-01"
LEADS = range(0, 8)
VARS = ("precipitation", "temperature_2m")
# Gratis-API-et har kvote per minutt/time/døgn vektet etter variabler × dager × punkter.
# ECMWF har ~25 km rutenett, så få punkter er nok; MET Nordic (1 km) får noen flere.
N_POINTS = {"ecmwf_ifs025": 3, "metno_seamless": 4}
_utm_to_wgs = Transformer.from_crs(25833, 4326, always_xy=True)


def points(station: str, n: int = 8) -> list[tuple[float, float]]:
    """Inntil n av GTS-punktene i feltet, jevnt fordelt, som (lat, lon)."""
    pts = gts.sample_points(station)
    pick = pts[:: max(1, len(pts) // n)][:n]
    return [tuple(reversed(_utm_to_wgs.transform(x, y))) for x, y in pick]


QUOTA_WAIT_S = 2 * 3600


class DailyQuotaExceeded(RuntimeError):
    pass


def _get(url: str, params: dict, wait_daily: bool = True) -> dict | list:
    """GET med venting på kvoten og nye forsøk ved nettbrudd og serverfeil."""
    attempt, waited = 0, 0
    while True:
        try:
            r = httpx.get(url, timeout=300, params=params)
            # gratiskvoten gjelder per minutt, time og døgn, og deles av alle API-ene (også ERA5-arkivet).
            # Døgnkvoten nullstilles ved midnatt UTC: da ventes det til neste døgn, så store hentinger går over
            # flere dager
            if r.status_code == 429 and "daily" in r.text.lower():
                if not wait_daily:
                    raise DailyQuotaExceeded(r.text[:120])
                reset = pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=1, minutes=10)
                print(f"Open-Meteo døgnkvote brukt opp, venter til {reset:%Y-%m-%d %H:%M} UTC", flush=True)
                while pd.Timestamp.now(tz="UTC") < reset:  # korte søvner: tiden PC-en sover telles ikke av sleep()
                    time.sleep(60)
                continue
            if r.status_code == 429 and waited < QUOTA_WAIT_S:
                # for mange samtidige kall (f.eks. to hentinger på en gang) går over på sekunder
                pause = 15 if "concurrent" in r.text.lower() else 65 if "minutely" in r.text.lower() else 300
                print(f"Open-Meteo 429 ({r.text[:80]}), venter {pause}s", flush=True)
                time.sleep(pause)
                waited += pause
                continue
            if r.status_code >= 500:  # midlertidig serverfeil (f.eks. 503): prøv igjen som ved nettbrudd
                raise httpx.TransportError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()  # kan feile ved avkuttet svar
        except (httpx.TransportError, ValueError):
            attempt += 1
            if attempt == 30:
                raise
            time.sleep(60)  # også nettbrudd (f.eks. DNS) som varer noen minutter


def hourly(station: str, model: str, start: str, end: str, wait_daily: bool = True) -> pd.DataFrame:
    """Feltmiddel per time. Kolonner `rr_l{N}` (mm) og `tm_l{N}` (°C) for ledetid N døgn."""
    pts = points(station, N_POINTS.get(model, 4))
    names = {f"{v}{'' if n == 0 else f'_previous_day{n}'}": f"{'rr' if v == 'precipitation' else 'tm'}_l{n}"
             for v in VARS for n in LEADS}
    parts, s = [], pd.Timestamp(start)
    while s <= pd.Timestamp(end):
        e = min(s + pd.DateOffset(months=6) - pd.Timedelta(days=1), pd.Timestamp(end))
        j = _get(URL, {
            "latitude": ",".join(f"{p[0]:.4f}" for p in pts), "longitude": ",".join(f"{p[1]:.4f}" for p in pts),
            "hourly": ",".join(names), "models": model, "start_date": f"{s:%Y-%m-%d}", "end_date": f"{e:%Y-%m-%d}",
        }, wait_daily)
        js = j if isinstance(j, list) else [j]
        frames = [pd.DataFrame(j["hourly"]).set_index("time").rename(columns=names) for j in js]
        df = pd.concat(frames).groupby(level=0).mean()
        df.index = pd.to_datetime(df.index)
        parts.append(df)
        s = e + pd.Timedelta(days=1)
    return pd.concat(parts)


ERA5_URL = "https://archive-api.open-meteo.com/v1/archive"


def era5_hourly(station: str, start: str, end: str, wait_daily: bool = True) -> pd.DataFrame:
    """ERA5 (reanalyse, ~25 km) per time i ett punkt i feltet, kolonner `rr` og `tm`. Brukes bare til å fordele
    seNorge-døgnnedbøren på timer (hourly.truth_weather), så ett grovt punkt holder."""
    lat, lon = points(station, 1)[0]
    j = _get(ERA5_URL, {"latitude": f"{lat:.4f}", "longitude": f"{lon:.4f}", "hourly": "precipitation,temperature_2m",
                        "models": "era5", "start_date": start, "end_date": end}, wait_daily)
    df = pd.DataFrame(j["hourly"]).set_index("time").rename(columns={"precipitation": "rr", "temperature_2m": "tm"})
    df.index = pd.to_datetime(df.index)
    return df


MAX_LEAD = LEADS[-1]
TARGET_HOURS = ((18, 6), (6, 12), (12, 18), (18, 23))  # UTC: kvelden og natta før måldøgnet, og tre deler av det


def _lead(day: int, hour: int | None) -> np.ndarray:
    """Ledetid i arkivet (hele døgn) for hver av de 24 timene `day` døgn etter utstedelsesdagen.

    `hour` er klokkeslettet prognosen utstedes. Arkivet har bare hele døgn, så vi tar det nærmeste: kl. 03 er det
    21–44 timer til i morgen (1 døgn før kl. 15, 2 døgn etter), kl. 21 er det 3–26 timer (0 eller 1 døgn). Uten
    `hour` brukes forskjellen i dato, som ga for godt vær til kjøringer om natta og for dårlig om kvelden."""
    if hour is None:
        return np.full(24, min(max(day, 0), MAX_LEAD))
    return np.clip(np.floor((24 * day + np.arange(24) - hour) / 24 + 0.5), 0, MAX_LEAD).astype(int)


def daily_forecasts(h: pd.DataFrame, horizons=range(2, 11), hour: int | None = None) -> pd.DataFrame:
    """Døgnprognoser per utstedelsesdag t (i går), slik features.py forventer.

    GTS/seNorge stempler et døgn på slutten: dato T = 06 UTC T-1 til 06 UTC T. Kolonne
    rr_fc{k}/tm_fc{k} er prognosen for GTS-døgn t+k fra kjøringen i dag (t+1). Timer på dato X
    har da ledetid X-(t+1) døgn: k-2 for timene på T-1, k-1 for timene på T. k=1 (fram til 06 UTC
    i dag) er allerede observert og tas fra GTS. Ledetid over 7 settes til 7 (arkivets grense),
    svakt optimistisk for k=9 og 10. Med `hour` (utstedelsestimen) velges ledetiden time for time (`_lead`).

    rr_h{h}_{j} er regnet rundt måldøgnet T = t+h, delt i TARGET_HOURS. Vannføringsdøgnet går fra midnatt til
    midnatt, så regnet etter 06 UTC på selve måldøgnet ligger i GTS-døgnet *etter* (k = h+1).
    """
    first = h.index.min().normalize() - pd.Timedelta(days=1)  # utstedt første dag i arkivet: t er dagen før
    last = h.index.max().normalize()
    grid = pd.date_range(first, last + pd.Timedelta(hours=23), freq="h")
    days = pd.date_range(first, last, freq="D")
    x = h.reindex(grid)
    A = {v: x[[f"{v}_l{n}" for n in LEADS]].to_numpy(dtype=float).reshape(len(days), 24, len(LEADS))
         for v in ("rr", "tm")}
    H24 = np.arange(24)

    def on(var: str, ahead: int, day: int) -> np.ndarray:
        """(døgn t, 24 timer) for datoen `ahead` døgn etter t, med ledetid `day` døgn fra utstedelsen."""
        a = A[var][:, H24, _lead(day, hour)]
        return np.concatenate([a[ahead:], np.full((min(ahead, len(a)), 24), np.nan)])

    out = {}
    for var, agg in (("rr", np.nansum), ("tm", np.nanmean)):
        for k in horizons:
            v = np.concatenate([on(var, k - 1, k - 2)[:, 6:], on(var, k, k - 1)[:, :6]], axis=1)
            ok = (~np.isnan(v)).sum(axis=1) >= 20
            r = np.full(len(days), np.nan)
            r[ok] = agg(v[ok], axis=1)
            out[f"{var}_fc{k}"] = r
    for hz in range(1, max(horizons)):
        eve, day = on("rr", hz - 1, hz - 2), on("rr", hz, hz - 1)
        out[f"rr_h{hz}_0"] = eve[:, TARGET_HOURS[0][0]:].sum(axis=1) + day[:, :TARGET_HOURS[0][1]].sum(axis=1)
        for j, (a, b) in enumerate(TARGET_HOURS[1:], 1):
            out[f"rr_h{hz}_{j}"] = day[:, a:b].sum(axis=1)
    return pd.DataFrame(out, index=days)


LIVE_URL = "https://api.open-meteo.com/v1/forecast"
# Open-Meteo avviser mange samtidige kall («too many concurrent»), særlig fra delte GitHub-runnere, mens
# HydAPI og GTS tåler flere. Driften henter derfor med flere tråder, men maks to mot Open-Meteo om gangen.
LIVE_SLOTS = threading.Semaphore(2)


def live_hourly(station: str, model: str, past_days: int = 3, forecast_days: int = 10) -> pd.DataFrame:
    """Siste prognose per time med kolonner rr_l{N}/tm_l{N}. Én kjøring, så alle ledetider er like."""
    pts = points(station, N_POINTS.get(model, 4))
    with LIVE_SLOTS:
        r = http.get(LIVE_URL, attempts=8, timeout=60, params={
            "latitude": ",".join(f"{p[0]:.4f}" for p in pts), "longitude": ",".join(f"{p[1]:.4f}" for p in pts),
            "hourly": "precipitation,temperature_2m", "models": model, "past_days": past_days,
            "forecast_days": forecast_days,
        })
    js = r.json() if isinstance(r.json(), list) else [r.json()]
    df = pd.concat(pd.DataFrame(j["hourly"]).set_index("time") for j in js).groupby(level=0).mean()
    df.index = pd.to_datetime(df.index)
    return pd.DataFrame({f"{v}_l{n}": df[src] for v, src in (("rr", "precipitation"), ("tm", "temperature_2m"))
                         for n in LEADS}, index=df.index)


def live_daily(station: str, model: str) -> pd.DataFrame:
    """Siste prognose i samme format som daily_forecasts (én kjøring, ledetid ut fra dagens dato)."""
    return daily_forecasts(live_hourly(station, model, past_days=2))
