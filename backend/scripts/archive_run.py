"""Lagrer prognosen fra siste kjøring per målestasjon, for etterprøving (scripts/verify_live.py).

Bruk: archive_run.py <arkivmappe> [modellversjon]
Skriver <arkivmappe>/ÅÅÅÅ/MM/ÅÅÅÅ-MM-DDTHHMM.parquet med én rad per stasjon og mål:
  kind=day   døgnprognose, horizon 1..9 (dato = issue_date + horizon)
  kind=hour  timesprognose, horizon = timer etter issue_time
p50_xgb, p50_net og p50_hour er XGBoost, nettet og timesmodellen (de første dagene) hver for seg, før de slås sammen og kalibreres.
Målinger lagres ikke; de hentes fra HydAPI ved etterprøving.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from elvepred.settings import DATA

P = DATA / "predictions"
root = Path(sys.argv[1])
version = sys.argv[2] if len(sys.argv) > 2 else ""
run = json.loads((P / "run.json").read_text())
run_at = pd.Timestamp(run["run_at"]).tz_convert("UTC").tz_localize(None)

lat = pd.read_parquet(P / "latest.parquet").drop_duplicates(["station", "horizon"])
day = pd.DataFrame({
    "station": lat["station"], "kind": "day", "issue": lat["issue_date"], "target": lat["date"],
    "horizon": lat["horizon"], "q_now": lat["q_now"], "q_now_time": lat["q_now_time"],
    "q_yesterday": lat["q_yesterday"], "p10": lat["p10"], "p50": lat["p50"], "p90": lat["p90"],
    "rr": lat["rr_forecast"], "tm": lat["tm_forecast"], "p50_xgb": lat["p50_xgb"], "p50_net": lat["p50_net"],
    "p50_hour": lat["p50_hour"],
})

hr = pd.read_parquet(P / "hourly.parquet")
river_station = lat.drop_duplicates("river").set_index("river")["station"]
hr = hr.assign(station=hr["river"].map(river_station)).dropna(subset=["station"])
hr = hr.drop_duplicates(["station", "time"])
now = lat.drop_duplicates("station").set_index("station")
hour = pd.DataFrame({
    "station": hr["station"], "kind": "hour", "issue": hr["issue_time"], "target": hr["time"],
    "horizon": hr["k"], "q_now": hr["station"].map(now["q_now"]), "q_now_time": hr["station"].map(now["q_now_time"]),
    "q_yesterday": float("nan"), "p10": hr["p10"], "p50": hr["p50"], "p90": hr["p90"], "rr": hr["rr"],
    "tm": float("nan"),
})

out = pd.concat([day, hour], ignore_index=True)
out["station"] = out["station"].astype("category")
out["kind"] = out["kind"].astype("category")
out["horizon"] = out["horizon"].astype("int16")

def significant(x: pd.Series, n: int = 3) -> pd.Series:
    """Tre gjeldende siffer (0,5 % presisjon) halverer filstørrelsen; godt nok for etterprøving."""
    v = x.to_numpy(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = 10.0 ** (n - 1 - np.floor(np.log10(np.abs(v))))
        r = np.where(np.isfinite(scale) & (v != 0), np.round(v * scale) / scale, v)
    return pd.Series(r, index=x.index).astype("float32")


for c in ["q_now", "q_yesterday", "p10", "p50", "p90", "p50_xgb", "p50_net", "p50_hour"]:
    out[c] = significant(out[c])
for c in ["rr", "tm"]:
    out[c] = out[c].round(1).astype("float32")
out["run_at"] = run_at
out["version"] = version

f = root / f"{run_at:%Y}" / f"{run_at:%m}" / f"{run_at:%Y-%m-%dT%H%M}.parquet"
f.parent.mkdir(parents=True, exist_ok=True)
out.to_parquet(f, compression="zstd", compression_level=19, index=False)
print(f"{f.relative_to(root)}: {out['station'].nunique()} stasjoner, {len(out)} rader, {f.stat().st_size / 1024:.0f} kB")
