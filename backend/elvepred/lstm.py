"""Nevralt nett for døgnprognosen (dag 1–9), felles for alle stasjoner.

To LSTM-lag etter hverandre, samme oppsett som i Googles flomvarsling (Nearing mfl. 2024). Det første, enkoderen, leser
vær, snø og vannføring døgn for døgn det siste året og bygger opp en tilstand: hvor mye snø som ligger, hvor våt jorda
er, og hvor mye vann som er på vei. Det andre, dekoderen, starter fra den tilstanden og går ni døgn fram med
værprognosen. Ut kommer p10, p50 og p90 som avvik fra siste målte nivå.

XGBoost får historikken som ferdige summer over 3, 7, 14 og 30 døgn. Nettet lærer i stedet selv hvor lenge hver elv
husker regn og snø. De to gjør ulike feil, så et veid snitt slår begge (scripts/calibrate.py finner vektene).

Treningen bruker PyTorch (elvepred/model/fit_lstm.py). Alt som er felles for trening og drift, ligger her, og nettet
regnes ut med NumPy, så driften på GitHub slipper PyTorch.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from elvepred import analogs, calendar_no, features, upstream
from elvepred.clients import openmeteo
from elvepred.features import HORIZONS, HOURS
from elvepred.settings import CONFIG, DATA

WARM = 365  # døgn enkoderen leser før utstedelsen
N_H = len(HORIZONS)
AHEAD = N_H + 1  # GTS-døgn framover; det siste dekker dagtid på dag 9
EPS = 0.05  # andel av middelvannføringen, så tørre elver ikke sprenger logaritmen
MIN_DAYS = 3 * 365  # nettet må ha sett elva i tre år før det får være med; før det treffer XGBoost bedre
CAL = ("doy_sin", "doy_cos", "dow_sin", "dow_cos", "free")
ENCODER = ("rr", "rr_next", "tm", "tm_next", "qtt", "qtt_next", "swe", "soil", "hbv", "y", "y_ok", "y_up", "up_ok", *CAL)
NOW = ("ok", "level", "d3", "d6", "d12", "d24", "today", "hour", "up_level")
DECODER = ("rr", "rr_next", "tm", "tm_next", "liq", "liq_next", "swe", "rr_t0", "rr_t1", "rr_t2", "rr_t3", "lead",
           "forecast", *CAL, *NOW)
FILE = DATA / "models" / "lstm.npz"


# --- skalering: hver elv måles mot seg selv, så små bekker og Glomma kan læres med samme nett

def scale(q: pd.Series) -> dict:
    mean = float(q.mean())
    y = np.log(q.clip(lower=0) / mean + EPS)
    return {"mean": mean, "mu": float(y.mean()), "sd": max(float(y.std()), 0.1)}


def to_y(q, s: dict) -> np.ndarray:
    return (np.log(np.maximum(np.asarray(q, float), 0) / s["mean"] + EPS) - s["mu"]) / s["sd"]


def to_q(y, s: dict) -> np.ndarray:
    return np.maximum((np.exp(np.asarray(y, float) * s["sd"] + s["mu"]) - EPS) * s["mean"], 0)


# --- inndata

def calendar(days: pd.DatetimeIndex) -> np.ndarray:
    a, b = 2 * np.pi * days.day_of_year.to_numpy() / 365.25, 2 * np.pi * days.day_of_week.to_numpy() / 7
    return np.column_stack([np.sin(a), np.cos(a), np.sin(b), np.cos(b), calendar_no.free(days)]).astype("float32")


def _rain(x):
    return np.sqrt(np.maximum(x, 0)) / 3


def encoder_inputs(df: pd.DataFrame, s: dict, up: tuple[pd.Series, dict] | None = None) -> np.ndarray:
    """(døgn, ENCODER) for sammenhengende døgn. Rad d bruker GTS-døgn d+1, som er observert morgenen etter."""
    g = df[["rr", "tm", "qtt", "swe", "gwb_sssrel", "gwb_q"]].astype(float)
    g[["rr", "qtt"]] = g[["rr", "qtt"]].fillna(0)
    g = g.ffill().bfill().fillna(0)
    nxt = g.shift(-1).ffill()
    y = to_y(df["q"], s)
    ok = ~np.isnan(y)
    if up is not None:
        yu = to_y(up[0].reindex(df.index), up[1])
    else:
        yu = np.full(len(df), np.nan)
    return np.column_stack([
        _rain(g["rr"]), _rain(nxt["rr"]), g["tm"] / 10, nxt["tm"] / 10, _rain(g["qtt"]), _rain(nxt["qtt"]),
        np.sqrt(np.maximum(g["swe"], 0)) / 10, g["gwb_sssrel"] / 50 - 1.5, np.log1p(np.maximum(g["gwb_q"], 0)),
        np.nan_to_num(y), ok, np.nan_to_num(yu), ~np.isnan(yu), calendar(df.index)]).astype("float32")


def now_inputs(hq: pd.Series, index: pd.DatetimeIndex, hour: int, y0: np.ndarray, s: dict,
               up: tuple[pd.Series, np.ndarray, dict] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(rader, NOW) fra dagens timesmålinger, og (rader, N_H) nivået hver dag regnes fra.

    y0: gårsdagens døgnmiddel (skalert). For dag 1 er nivået snittet av det som alt er målt i dag og siste måling
    resten av døgnet; for de andre dagene siste måling. Mangler timesmålinger, brukes gårsdagens døgnmiddel."""
    f = features._nowcast(hq, index, hour)
    q = np.expm1(f["lq_now"].to_numpy(float))
    day = np.expm1(f["lq_sofar"].to_numpy(float))
    ok = ~np.isnan(q) & ~np.isnan(day)
    y0 = np.nan_to_num(y0)
    pick = lambda x, other: np.where(ok, np.nan_to_num(x), other)
    y = to_y(q, s)
    done = (hour + 1) / 24
    today = to_y(done * day + (1 - done) * q, s)
    steps = [pick(y - to_y(np.expm1((f["lq_now"] - f[f"dlq_now{k}h"]).to_numpy(float)), s), 0.0) for k in (3, 6, 12, 24)]
    up_level = np.zeros(len(index))
    if up is not None:
        qu = np.expm1(features._nowcast(up[0], index, hour)["lq_now"].to_numpy(float))
        up_level = np.nan_to_num(to_y(qu, up[2]) - up[1])
    x = np.column_stack([ok, pick(y - y0, 0.0), *steps, pick(today - y0, 0.0), np.full(len(index), hour / 24), up_level])
    base = np.repeat(pick(y, y0)[:, None], N_H, axis=1)
    base[:, 0] = pick(today, y0)
    return x.astype("float32"), base.astype("float32")


def decoder_inputs(R: np.ndarray, T: np.ndarray, swe0: np.ndarray, rain_t: np.ndarray, cal: np.ndarray, now: np.ndarray,
                   forecast: np.ndarray) -> np.ndarray:
    """(rader, N_H, DECODER). R og T er GTS-døgn t+1..t+AHEAD, rain_t (rader, N_H, 4) regnet rundt hvert måldøgn."""
    melt, rain, _, left = features.snow_model(swe0, R, T)
    liq = melt + rain
    n = len(R)
    lead = np.broadcast_to(np.arange(1, N_H + 1) / N_H, (n, N_H))
    each = [_rain(R[:, :-1]), _rain(R[:, 1:]), T[:, :-1] / 10, T[:, 1:] / 10, _rain(liq[:, :-1]), _rain(liq[:, 1:]),
            np.sqrt(np.maximum(left[:, :-1], 0)) / 10, *np.moveaxis(_rain(rain_t), 2, 0), lead,
            np.broadcast_to(np.asarray(forecast, float)[:, None], (n, N_H))]
    x = np.stack(each, axis=2)
    return np.concatenate([x, cal, np.repeat(now[:, None], N_H, axis=1)], axis=2).astype("float32")


def spread_rain(R: np.ndarray) -> np.ndarray:
    """Regnet rundt hvert måldøgn når vi ikke vet når på døgnet det falt: jevnt fordelt."""
    share = features._SHARE
    return np.stack([share[0] * R[:, :-1], *(p * R[:, 1:] for p in share[1:])], axis=2)


# --- nettet i NumPy

def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def _softplus(x):
    return np.logaddexp(0, x)


def _lstm(p: dict, name: str, x: np.ndarray, h: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Samme regning som torch.nn.LSTM med ett lag. x: (rader, steg, inn). Gir (rader, steg, skjult)."""
    W, U = p[f"{name}.weight_ih_l0"].T, p[f"{name}.weight_hh_l0"].T
    b = p[f"{name}.bias_ih_l0"] + p[f"{name}.bias_hh_l0"]
    out = np.empty((x.shape[1], *h.shape), h.dtype)
    for t in range(x.shape[1]):
        i, f, g, o = np.split(x[:, t] @ W + h @ U + b, 4, axis=1)
        c = _sigmoid(f) * c + _sigmoid(i) * np.tanh(g)
        h = _sigmoid(o) * np.tanh(c)
        out[t] = h
    return out.swapaxes(0, 1)


def _linear(p: dict, name: str, x: np.ndarray) -> np.ndarray:
    return x @ p[f"{name}.weight"].T + p[f"{name}.bias"]


def encode(p: dict, who: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Enkoderens tilstand etter hvert døgn, (stasjoner, døgn, skjult)."""
    e = np.repeat(p["emb.weight"][who][:, None], x.shape[1], axis=1)
    n, k = len(x), p["enc.weight_hh_l0"].shape[1]
    return _lstm(p, "enc", np.concatenate([x, e], axis=2), np.zeros((n, k), "float32"), np.zeros((n, k), "float32"))


def decode(p: dict, who: np.ndarray, state: np.ndarray, x: np.ndarray, base: np.ndarray) -> np.ndarray:
    """(rader, N_H, 3): p10, p50 og p90, skalert."""
    e, ctx = p["emb.weight"][who], np.tanh(_linear(p, "ctx", state))
    x = np.concatenate([x, np.repeat(np.concatenate([e, ctx], axis=1)[:, None], N_H, axis=1)], axis=2)
    z = _linear(p, "head", _lstm(p, "dec", x, np.tanh(_linear(p, "h0", state)), _linear(p, "c0", state)))
    mid = base + z[..., 0]
    return np.stack([mid - _softplus(z[..., 1] - 1), mid, mid + _softplus(z[..., 2] - 1)], axis=-1)


class Bundle:
    """Trente nett (ett per frø) med skalaer, som de ligger i data/models/lstm.npz. `known`: stasjonene med lang nok
    måleserie til at nettet skal brukes for dem."""

    def __init__(self, nets: list[dict], meta: dict):
        self.nets, self.meta = nets, meta
        self.stations, self.known = meta["stations"], set(meta["known"])

    @classmethod
    def load(cls, path: Path = FILE) -> "Bundle":
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        return cls([{k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"{i}/")} for i in range(meta["seeds"])],
                   meta)

    def save(self, path: Path = FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"{i}/{k}": v.astype("float32") for i, p in enumerate(self.nets) for k, v in p.items()}
        np.savez_compressed(path, meta=json.dumps(self.meta | {"seeds": len(self.nets)}), **arrays)

    def station(self, st: str, df: pd.DataFrame, hq: pd.Series, fc: pd.DataFrame, issue: pd.Timestamp, hour: int,
                up: tuple[pd.Series, pd.Series] | None = None) -> np.ndarray:
        """Prognose for én stasjon i drift: (N_H, 3) med log1p(m³/s).

        df: døgnvannføring og GTS (minst WARM døgn til og med `issue`). fc: `openmeteo.daily_forecasts`.
        up: (døgn- og timesvannføring) ved stasjonen oppstrøms, hvis nettet er trent med en."""
        s, i = self.meta["scales"][st], np.array([self.stations.index(st)])
        su = self.meta["scales"].get(self.meta["upstream"].get(st))
        up = up if su else None
        past = df.loc[:issue].iloc[-WARM:]
        enc = encoder_inputs(df.loc[past.index[0]:issue + pd.Timedelta(days=1)], s, (up[0], su) if up else None)
        row = pd.DatetimeIndex([issue])
        y0 = to_y(df["q"].reindex(row), s)
        yu = to_y(up[0].reindex(row), su) if up else None
        now, base = now_inputs(hq, row, hour, y0, s, (up[1], yu, su) if up else None)
        R, T = features.future_weather(df, AHEAD, fc, mixed=False)
        at = df.index.get_indexer(row)
        swe0, R, T = features._filled(df["swe"], R, T)
        R, T = R[at], T[at]
        rain_t = np.array([[[fc[f"rr_h{h}_{j}"].get(issue, np.nan) for j in range(4)] for h in HORIZONS]], float)
        rain_t = np.where(np.isnan(rain_t), spread_rain(R), rain_t)
        cal = calendar(pd.DatetimeIndex([issue + pd.Timedelta(days=h) for h in HORIZONS]))[None]
        x = decoder_inputs(R, T, swe0.to_numpy(float)[at], rain_t, cal, now, np.ones(1))
        y = np.mean([decode(p, i, encode(p, i, enc[None, :len(past)])[:, -1], x, base) for p in self.nets], axis=0)[0]
        return np.log1p(to_q(y, s))


# --- data for trening og etterprøving

def traits(frames: dict[str, pd.DataFrame], scales: dict, until: str | None) -> np.ndarray:
    """Faste trekk ved hvert felt, (stasjoner, trekk), standardisert på tvers av stasjonene. En elv med kort måleserie
    kan da lære av felt som likner: like raske, like store, like mye avløp, like mye regulert."""
    area = {f["properties"]["stasjonnr"]: f["properties"]["nedborfeltaareal_km2"]
            for f in json.loads((CONFIG / "catchments.geojson").read_text(encoding="utf-8"))["features"]}
    rows = []
    for st, df in frames.items():
        try:
            g = features.signature(df, until)
        except (ValueError, TypeError, np.linalg.LinAlgError):  # for kort serie til å tilpasse en resesjonskurve
            g = {}
        a = area.get(st, np.nan)
        rows.append([g.get("sig_rec"), g.get("sig_rec_hi"), g.get("sig_flash"), g.get("sig_lq_range"), g.get("sig_rec_b"),
                     np.log(a), np.log(scales[st]["mean"] * 86.4 / a), scales[st]["sd"], features.regulation().get(st)])
    x = np.array(rows, dtype=float)
    x = (x - np.nanmean(x, axis=0)) / np.maximum(np.nanstd(x, axis=0), 1e-6)
    return np.clip(np.nan_to_num(x), -3, 3).astype("float32")


class History:
    """Alle stasjoner på samme kalender, klare til å plukke tilfeldige rader fra.

    Skalaene og de liknende arkivdøgnene bruker bare data til og med `until`. Rader etterpå er med, så de kan testes."""

    def __init__(self, stations: list[str], until: str | None = None, fc_model: str = "metno_seamless"):
        frames = {st: features.load_station(st) for st in stations}
        first = min(f.index[0] for f in frames.values())
        last = max(f.index[-1] for f in frames.values()) + pd.Timedelta(days=AHEAD + 1)
        self.stations, self.days = list(stations), pd.date_range(first, last, freq="D")
        self.end = len(self.days) if until is None else int(self.days.get_indexer([pd.Timestamp(until)])[0]) + 1
        self.arch = int(self.days.get_indexer([pd.Timestamp(openmeteo.ARCHIVE_START) - pd.Timedelta(days=1)])[0])
        S, N, A, J = len(stations), len(self.days), len(self.days) - self.arch, len(HOURS)
        zeros = lambda *shape: np.zeros(shape, "float32")
        self.enc, self.y, self.q = zeros(S, N, len(ENCODER)), zeros(S, N), np.full((S, N), np.nan)
        self.R, self.T, self.swe = zeros(S, N, AHEAD), zeros(S, N, AHEAD), zeros(S, N)
        self.now, self.base = zeros(S, N, J, len(NOW)), zeros(S, N, J, N_H)
        self.fR, self.fT, self.fH = zeros(S, A, J, AHEAD), zeros(S, A, J, AHEAD), zeros(S, A, J, N_H, 4)
        self.has_fc = np.zeros((S, A, J), bool)
        self.near = np.full((S, N, analogs.NEAREST), -1, "int32")  # liknende arkivdøgn, talt fra self.arch
        self.cal = calendar(self.days)
        cut = self.days[self.end - 1]
        ups = {st: p[0] for st, p in upstream.pairs().items()
               if st in frames and (DATA / "raw" / "hydapi" / f"{p[0]}.parquet").exists()}
        daily = {u: pd.read_parquet(DATA / "raw" / "hydapi" / f"{u}.parquet")["q"] for u in set(ups.values())}
        self.scales = {st: scale(q[q.index <= cut].dropna()) for st, q in
                       [(st, f["q"]) for st, f in frames.items()] + [(u, q) for u, q in daily.items() if u not in frames]}
        self.known = [st for st, f in frames.items() if f.loc[:cut, "q"].notna().sum() >= MIN_DAYS]
        self.upstream = ups
        self.traits = traits(frames, self.scales, until)
        for i, st in enumerate(stations):
            self._fill(i, st, frames[st].reindex(self.days), daily, until, fc_model)

    def _fill(self, i, st, df, daily, until, fc_model):
        s, u = self.scales[st], self.upstream.get(st)
        su = self.scales[u] if u else None
        self.enc[i] = encoder_inputs(df, s, (daily[u], su) if u else None)
        self.q[i] = df["q"]
        self.y[i] = to_y(df["q"], s)
        R, T = features.future_weather(df, AHEAD, None, mixed=False)
        swe0, R, T = features._filled(df["swe"], R, T)
        self.R[i], self.T[i], self.swe[i] = R, T, swe0
        hq, uq = features.load_hourly(st), features.load_hourly(u) if u else None
        yu = to_y(daily[u].reindex(self.days), su) if u else None
        for j, hour in enumerate(HOURS):
            self.now[i, :, j], self.base[i, :, j] = now_inputs(hq, self.days, hour, self.y[i], s, (uq, yu, su) if u else None)
            fc = features.issued_forecasts(st, fc_model, hour)
            if fc is None or "rr_h1_0" not in fc:
                continue
            f = fc.reindex(self.days[self.arch:])
            fR, fT = features.future_weather(df.iloc[self.arch:], AHEAD, f, mixed=False)
            fH = np.stack([f[[f"rr_h{h}_{k}" for k in range(4)]].to_numpy(float) for h in HORIZONS], axis=1)
            ok = ~np.isnan(fR).any(1) & ~np.isnan(fT).any(1) & ~np.isnan(fH).any((1, 2))
            self.fR[i, :, j], self.fT[i, :, j], self.fH[i, :, j] = map(np.nan_to_num, (fR, fT, fH))
            self.has_fc[i, :, j] = ok
        # arkivdøgn med prognose for alle klokkeslett og fasit innen `until`
        lib = np.flatnonzero(self.has_fc[i].all(1)) + self.arch
        lib = lib[lib + AHEAD < min(self.end, int(np.flatnonzero(df["rr"].notna().to_numpy())[-1]) + 1)]
        if len(lib) >= analogs.MIN_LIBRARY:
            self.near[i] = analogs.nearest(df, lib) - self.arch

    def rows(self, i: np.ndarray, t: np.ndarray, j: np.ndarray, use_fc: np.ndarray, near: np.ndarray | None = None):
        """Dekoderens inndata for radene (stasjon i, dag t, klokkeslett j).

        use_fc: bruk arkivprognosen der den finnes. near: for andre rader, arkivdøgnet (talt fra self.arch) som
        prognosefeilene hentes fra, eller -1 for fasitvær."""
        R, T = self.R[i, t].astype(float), self.T[i, t].astype(float)
        a = t - self.arch
        real = use_fc & (a >= 0) & self.has_fc[i, np.maximum(a, 0), j]
        rain_t = spread_rain(R)
        if near is not None:
            m = ~real & (near >= 0)
            im, tm, jm, nm = i[m], t[m], j[m], near[m]
            O = self.R[im, nm + self.arch]
            err = np.log1p(self.fR[im, nm, jm]) - np.log1p(O)
            made = np.expm1(np.maximum(np.log1p(R[m]) + err, 0))
            R[m] = np.minimum(made, analogs.CEILING * self.max_rain[im][:, None])
            T[m] += self.fT[im, nm, jm] - self.T[im, nm + self.arch]
            rain_t[m] = spread_rain(R[m])
        else:
            m = np.zeros(len(i), bool)
        R[real], T[real], rain_t[real] = self.fR[i[real], a[real], j[real]], self.fT[i[real], a[real], j[real]], \
            self.fH[i[real], a[real], j[real]]
        cal = self.cal[t[:, None] + np.arange(1, N_H + 1)]
        x = decoder_inputs(R, T, self.swe[i, t].astype(float), rain_t, cal, self.now[i, t, j], real | m)
        return x, self.base[i, t, j]

    @property
    def max_rain(self) -> np.ndarray:
        if not hasattr(self, "_max_rain"):
            self._max_rain = np.maximum(self.R[:, :self.end].max(axis=(1, 2)), self.fR.max(axis=(1, 2, 3)))
        return self._max_rain

    def predict(self, nets: list[dict], days: np.ndarray, chunk: int = 60) -> np.ndarray:
        """Skalerte kvantiler for alle stasjoner og klokkeslett, (stasjon, dag, klokkeslett, N_H, 3), med arkivprognoser.
        NaN der prognosearkivet mangler, så slike rader ikke testes på fasitvær."""
        S, J = len(self.stations), len(HOURS)
        out = np.zeros((S, len(days), J, N_H, 3), "float32")
        who = np.arange(S)
        for a in range(0, len(days), chunk):
            d = days[a:a + chunk]
            lo = max(d[0] - WARM + 1, 0)
            i, k, j = (v.ravel() for v in np.meshgrid(who, np.arange(len(d)), np.arange(J), indexing="ij"))
            x, base = self.rows(i, d[k], j, np.ones(len(i), bool))
            for p in nets:
                state = encode(p, who, self.enc[:, lo:d[-1] + 1])[:, d - lo]
                out[:, a:a + chunk] += decode(p, i, state[i, k], x, base).reshape(S, len(d), J, N_H, 3) / len(nets)
        out[:, days < self.arch] = np.nan
        out[~self.has_fc[:, np.maximum(days - self.arch, 0)]] = np.nan
        return out
