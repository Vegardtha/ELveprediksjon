"""Raske tester av det som er lett å få feil uten å merke det: døgngrenser, ledetider, og at nettet regnes likt i
trening og drift. Trenger ingen rådata.

    uv run --directory backend --with pytest pytest -q
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from elvepred import analogs, calendar_no, calibration, features, hourly, lstm
from elvepred.clients import openmeteo
from elvepred.model import predict

DAYS = pd.date_range("2024-06-01", periods=80, freq="D")


def station(rain: dict[str, float]) -> pd.DataFrame:
    """En elv i ro, uten snø, med regn (mm) bare på de oppgitte GTS-døgnene."""
    df = pd.DataFrame({"rr": 0.0, "tm": 10.0, "swe": 0.0, "qtt": 0.0, "gwb_q": 1.0, "gwb_sssrel": 70.0, "gwb_gwt": 50.0,
                       "q": 5.0}, index=DAYS)
    for day, mm in rain.items():
        df.loc[day, "rr"] = mm
    return df


@pytest.mark.parametrize("h", [1, 2, 5, 9])
def test_rain_on_the_target_day_reaches_the_model(h):
    """Regn kl. 06–06 UTC fra måldøgnet ligger i GTS-døgnet etter, og skal være med."""
    t = pd.Timestamp("2024-07-15")
    df = station({str((t + pd.Timedelta(days=h + 1)).date()): 20.0})
    without, with_next = features.build(df, h, "wx_perfect"), features.build(df, h, "wx_perfect", opts=("next",))
    assert without.loc[t, "rr_fsum"] == 0  # slik var det før: modellen så en tørr uke
    assert with_next.loc[t, "rr_next"] == 20 and with_next.loc[t, "liq_next"] == 20


@pytest.mark.parametrize("hour, day", [(10, 1), (3, 0), (20, 3)])
def test_forecast_hours_land_in_the_right_day(hour, day):
    """En time med regn på dato T hører til GTS-døgn T før kl. 06 UTC, ellers T+1, og til riktig del av måldøgnet."""
    T, h = pd.Timestamp("2024-06-20"), 4
    wx = pd.DataFrame(0.0, index=pd.date_range("2024-06-01", "2024-07-10 23:00", freq="h"),
                      columns=[f"{v}_l{n}" for v in ("rr", "tm") for n in range(8)])
    wx.loc[T + pd.Timedelta(hours=hour), [f"rr_l{n}" for n in range(8)]] = 1.0
    f = openmeteo.daily_forecasts(wx).loc[T - pd.Timedelta(days=h)]
    assert f[f"rr_fc{h}"] == (hour < 6) and f[f"rr_fc{h + 1}"] == (hour >= 6)
    assert [f[f"rr_h{h}_{j}"] for j in range(4)] == [float(j == day) for j in range(4)]


def test_lead_time_follows_the_issue_hour():
    """Prognosen for i morgen er 21–44 timer gammel når den lages kl. 03, og 3–26 timer kl. 21."""
    assert openmeteo._lead(1, None).tolist() == [1] * 24
    assert openmeteo._lead(1, 3).tolist() == [1] * 15 + [2] * 9
    assert openmeteo._lead(1, 21).tolist() == [0] * 9 + [1] * 15


def test_first_day_starts_from_what_is_measured():
    """Kl. 21 er nesten hele døgnet målt, så dag 1 skal ligge tett på snittet av målingene."""
    df = station({})
    hq = pd.Series(5.0, index=pd.date_range(DAYS[0], DAYS[-1], freq="h"))
    t = pd.Timestamp("2024-07-15")
    hq[(hq.index >= t + pd.Timedelta(days=1)) & (hq.index < t + pd.Timedelta(days=2))] = 15.0
    X = features.build(df, 1, "wx_perfect", hq=hq, hour=21, opts=("today",)).loc[t]
    assert np.expm1(X["lq0"] + X["base"]) == pytest.approx(15.0, rel=0.01)


def test_senorge_cache_only_fetches_what_can_change(monkeypatch, tmp_path):
    """Nettet trenger et år med seNorge. Det hentes én gang; dagen etter hentes bare de siste ukene, med samme svar."""
    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    whole = pd.DataFrame({"rr": np.arange(500.0)}, index=pd.date_range(today - pd.Timedelta(days=490), periods=500))
    asked = []

    def frame(st, start, end):
        asked.append((today - pd.Timestamp(start)).days)
        return whole.loc[start:end]

    monkeypatch.setattr(predict, "GTS_CACHE", tmp_path)
    monkeypatch.setattr(predict, "HISTORY_DAYS", 400)
    monkeypatch.setattr(predict.gts, "frame", frame)
    monkeypatch.setattr(predict.gts, "last_available", lambda st, t: t)
    assert len(predict.gts_state("x", today)[0]) == 401
    assert predict.gts_state("x", today)[1]  # samme dag: fra hurtiglageret
    whole.loc[today - pd.Timedelta(days=5), "rr"] = -1.0  # seNorge har rettet et døgn
    (tmp_path / "x.json").write_text(f'{{"fetched_at": "{today - pd.Timedelta(hours=10)}"}}')
    w, cached = predict.gts_state("x", today)
    assert not cached and asked[0] == 400 and asked[-1] == predict.GTS_REFETCH_DAYS
    assert w.equals(whole.loc[w.index]) and len(w) == 401
    monkeypatch.setattr(predict, "HISTORY_DAYS", 420)  # for kort hurtiglager
    n = len(asked)
    assert len(predict.gts_state("x", today, extend_until=0)[0]) == 401 and len(asked) == n  # tiden er ute: tas neste gang
    assert len(predict.gts_state("x", today)[0]) == 421 and asked[-1] == 420
    (tmp_path / "x.json").write_text(f'{{"fetched_at": "{today - pd.Timedelta(days=50)}"}}')  # gammelt: kan ha hull
    assert len(predict.gts_state("x", today)[0]) == 421 and asked[-1] == 420


def test_station_without_recent_readings_gets_no_forecast(monkeypatch):
    today = pd.Timestamp("2026-01-20")
    old = pd.Series(5.0, index=pd.date_range("2026-01-12", "2026-01-14 12:00", freq="h"))
    monkeypatch.setattr(predict.hydapi, "daily_discharge", lambda *a: pd.DataFrame({"q": []}))
    monkeypatch.setattr(predict.hydapi, "hourly_discharge", lambda *a: old)
    with pytest.raises(ValueError, match="ingen timesmålinger"):
        predict.current_inputs("x", today)


def test_day_mean_joins_measured_and_forecast_hours():
    """Døgnet går 23–22 UTC. Før siste måling brukes målingene, etter den timesprognosen."""
    T = pd.Timestamp("2026-01-20 09:00")
    q = pd.Series(2.0, index=pd.date_range("2026-01-18", T, freq="h"))
    path = np.full((1, hourly.MAX_K), 5.0)
    mean = lambda day, q=q: hourly.day_means(q, pd.DatetimeIndex([T]), path, pd.DatetimeIndex([day]))[0]
    assert mean("2026-01-20") == pytest.approx((11 * 2 + 13 * 5) / 24)  # 23..09 målt, 10..22 varslet
    assert mean("2026-01-21") == 5.0 and mean("2026-01-19") == 2.0
    assert np.isnan(mean("2026-01-22"))  # for langt fram for timesmodellen
    assert np.isnan(mean("2026-01-20", q[q.index > T - pd.Timedelta(hours=4)]))  # for mange hull i målingene


def test_weight_on_the_hourly_model_follows_the_clock():
    c = {3: {"w": 0.4, "low": 1.0, "high": 1.0}, 21: {"w": 1.0, "low": 0.2, "high": 0.4}}
    assert calibration.at(c, 0) == c[3] and calibration.at(c, 23) == c[21]
    assert calibration.at(c, 12)["w"] == pytest.approx(0.7)
    p = calibration.apply(calibration.shift([1.0, 2.0, 4.0], 3.0, 0.5), {"low": 1.0, "high": 0.5})
    assert p.tolist() == [1.5, 2.5, 3.5]


def test_similar_days_are_similar():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"rr": rng.gamma(0.4, 8, 900)}, index=pd.date_range("2022-01-01", periods=900, freq="D"))
    library = np.arange(600, 880)
    near = analogs.nearest(df, library)
    assert np.isin(near, library).all() and not (near == np.arange(900)[:, None]).any()
    ahead = sum(df["rr"].shift(-k) for k in analogs.LEADS).to_numpy()  # samlet regn de neste ni døgnene
    assert np.corrcoef(np.log1p(ahead[:600]), np.log1p(ahead[near[:600, 0]]))[0, 1] > 0.6


def test_band_covers_80_percent_after_calibration():
    rng = np.random.default_rng(0)
    width = rng.uniform(0.1, 1.0, 20000)  # usikkerheten varierer fra rad til rad
    y = rng.normal(0, width)
    p = np.stack([-0.5 * width, np.zeros_like(width), 0.5 * width], axis=1)  # riktig form, men for smalt
    c = calibration.fit(p[:10000], y[:10000])
    q = calibration.apply(p[10000:], c)
    inside = (y[10000:] >= q[:, 0]) & (y[10000:] <= q[:, 2])
    narrow, wide = width[10000:] < 0.4, width[10000:] > 0.7
    assert abs(inside.mean() - 0.8) < 0.02 and abs(inside[narrow].mean() - inside[wide].mean()) < 0.04


def test_norwegian_holidays():
    days = pd.DatetimeIndex(["2026-04-02", "2026-04-06", "2026-05-14", "2026-05-18", "2026-12-25", "2026-12-28"])
    assert calendar_no.free(days).tolist() == [True, True, True, False, True, False]  # skjærtorsdag, 2. påskedag, Kr. himmelf.


def test_numpy_gives_the_same_forecast_as_pytorch():
    torch = pytest.importorskip("torch")
    from elvepred.model import fit_lstm

    torch.manual_seed(0)
    net = fit_lstm.Net(np.random.default_rng(0).normal(size=(3, 9)).astype("float32")).eval()
    rng = np.random.default_rng(1)
    who = np.array([2, 0])
    enc = rng.normal(size=(2, 40, len(lstm.ENCODER))).astype("float32")
    x = rng.normal(size=(2, lstm.N_H, len(lstm.DECODER))).astype("float32")
    base = rng.normal(size=(2, lstm.N_H)).astype("float32")
    with torch.no_grad():
        a = net(*map(torch.as_tensor, (who, enc, np.array([[39], [39]]), x, base)))[:].numpy()
    p = net.export(net.state_dict())
    b = lstm.decode(p, who, lstm.encode(p, who, enc)[:, -1], x, base)
    assert np.allclose(a, b, atol=1e-5)
