"""Etterprøver arkiverte live-prognoser (grenen «arkiv», se scripts/archive_run.py) mot NVE-målinger.

Bruk: verify_live.py [--from 2026-12-01] [--to 2026-12-31] [--by version|month]
Henter grenen til data/arkiv (egen git-worktree), henter målinger fra HydAPI og skriver
data/eval/live/verify_<i dag>.json (ikke i git). Sammenligningsgrunnlag er «ingen endring»
(siste måling ved utstedelse holdes konstant).
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from elvepred import classify
from elvepred.clients import hydapi
from elvepred.settings import DATA, load_rivers

ARKIV = DATA / "arkiv"
EPS = 0.01  # m³/s, så tørre elver ikke gir uendelig logfeil
PADDLE = {"min-opt", "opt-max"}

p = argparse.ArgumentParser()
p.add_argument("--from", dest="start", help="første utstedelsesdato (UTC)")
p.add_argument("--to", dest="end", help="siste utstedelsesdato (UTC)")
p.add_argument("--by", choices=["version", "month"], help="del tabellene opp etter modellversjon eller måned")
p.add_argument("--no-fetch", action="store_true", help="ikke oppdater arkivgrenen")
args = p.parse_args()


def git(*a, cwd=DATA.parent):
    subprocess.run(["git", *a], cwd=cwd, check=True)


if not args.no_fetch:
    git("fetch", "-q", "origin", "arkiv:refs/remotes/origin/arkiv")
    if (ARKIV / ".git").exists():
        git("checkout", "-q", "--detach", "origin/arkiv", cwd=ARKIV)
    else:
        git("worktree", "add", "-q", "--detach", str(ARKIV), "origin/arkiv")

files = sorted(ARKIV.glob("*/*/*.parquet"))
fc = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
fc["station"] = fc["station"].astype(str)
fc["kind"] = fc["kind"].astype(str)
if args.start:
    fc = fc[fc["run_at"] >= args.start]
if args.end:
    fc = fc[fc["run_at"] < pd.Timestamp(args.end) + pd.Timedelta(days=1)]
now = pd.Timestamp.now(tz="UTC").tz_localize(None)
fc = fc[fc["target"] < now.normalize()]  # bare mål som er fullt observert
print(f"{len(files)} arkiverte kjøringer, {fc['run_at'].nunique()} i utvalget, {fc['station'].nunique()} stasjoner")
if fc.empty:
    sys.exit("ingenting å etterprøve ennå")


def fetch(st):
    g = fc[fc["station"] == st]
    t0, t1 = g["target"].min(), g["target"].max()
    try:
        d = hydapi.daily_discharge(st, f"{t0:%Y-%m-%d}", f"{t1 + pd.Timedelta(days=1):%Y-%m-%d}")["q"]
        h = hydapi.hourly_discharge(st, f"{t0:%Y-%m-%d}", f"{t1:%Y-%m-%d}")
    except Exception as e:
        print(f"{st}: målinger feilet ({type(e).__name__}: {e})")
        return []
    return [pd.DataFrame({"station": st, "kind": "day", "target": d.index, "q": d.values.astype(float)}),
            pd.DataFrame({"station": st, "kind": "hour", "target": h.index, "q": h.values.astype(float)})]


with ThreadPoolExecutor(6) as ex:
    obs = pd.concat([x for xs in ex.map(fetch, sorted(fc["station"].unique())) for x in xs], ignore_index=True)
d = fc.merge(obs, on=["station", "kind", "target"], how="inner")
d = d[d["q"].notna() & (d["q"] >= 0) & d["q_now"].notna()]


def logerr(a, b):
    return np.abs(np.log((a + EPS) / (b + EPS)))


d["e_mod"] = logerr(d["p50"], d["q"])
d["e_per"] = logerr(d["q_now"], d["q"])
d["chg"] = np.log((d["q"] + EPS) / (d["q_now"] + EPS))
d["pchg"] = np.log((d["p50"] + EPS) / (d["q_now"] + EPS))
d["big"] = np.abs(d["chg"]) > np.log(1.2)
d["month"] = d["run_at"].dt.strftime("%Y-%m")
d["version"] = d["version"].str[:7]
d["lead"] = np.where(d["kind"] == "day", "dag " + d["horizon"].astype(str),
                     pd.cut(d["horizon"], [0, 6, 12, 24, 36, 48], labels=["1-6 t", "7-12 t", "13-24 t", "25-36 t", "37-48 t"]).astype(str))


def flow_scores(g: pd.DataFrame) -> pd.Series:
    b = g[g["big"]]
    return pd.Series({
        "n": len(g), "kjøringer": g["run_at"].nunique(),
        "feil_modell_%": np.expm1(g["e_mod"].median()) * 100,
        "feil_ingen_endring_%": np.expm1(g["e_per"].median()) * 100,
        "skill": 1 - g["e_mod"].mean() / g["e_per"].mean(),
        "innen_20%_modell": (g["e_mod"] < np.log(1.2)).mean() * 100,
        "innen_20%_ingen_endring": (g["e_per"] < np.log(1.2)).mean() * 100,
        "i_p10_p90_%": ((g["q"] >= g["p10"]) & (g["q"] <= g["p90"])).mean() * 100,
        "under_p10_%": (g["q"] < g["p10"]).mean() * 100,
        "over_p90_%": (g["q"] > g["p90"]).mean() * 100,
        "retning_ved_>20%_%": (np.sign(b["chg"]) == np.sign(b["pchg"])).mean() * 100 if len(b) else np.nan,
        "skjevhet_%": np.expm1(np.median(np.log((g["p50"] + EPS) / (g["q"] + EPS)))) * 100,
    })


def order(idx):
    return sorted(idx, key=lambda s: (s.startswith("dag"), int(s.split()[1]) if s.startswith("dag") else int(s.split("-")[0])))


keys = ["lead"] + ([args.by] if args.by else [])
flow = d.groupby(keys).apply(flow_scores)
flow = flow.reindex(order(flow.index.get_level_values(0).unique()), level=0) if args.by else flow.loc[order(flow.index)]
pd.set_option("display.width", 250)
print("\nVannføring per ledetid\n", flow.round(1).to_string())

if "p50_net" in d and d["p50_net"].notna().any():  # kjøringer etter at nettet kom med
    b = d[(d["kind"] == "day") & d["p50_net"].notna()]
    parts = pd.DataFrame({n: np.expm1(logerr(b[c], b["q"]).groupby(b["horizon"]).mean()) * 100
                          for n, c in (("XGBoost", "p50_xgb"), ("nettet", "p50_net"), ("timesmodellen", "p50_hour"),
                                       ("sammen", "p50"), ("ingen endring", "q_now"))})
    print("\nSnittfeil i % per dag, hver modell for seg\n", parts.round(1).to_string())

# status og «padlbar»-sannsynlighet per seksjon, regnet fra stasjonsprognosen og dagens terskler
secs = [r for r in load_rivers() if r.get("forecast") is not False and r.get("thresholds")]
day = d[d["kind"] == "day"]
rows = []
for r in secs:
    g = day[day["station"] == r["station"]]
    if g.empty:
        continue
    t = r["thresholds"]
    if t.get("minimum") is None or t.get("maximum") is None:
        continue
    lab = lambda q: classify.LABELS[i] if (i := classify.interval(q, t)) >= 0 else None
    rows.append(pd.DataFrame({
        "horizon": g["horizon"].values, "run_at": g["run_at"].values,
        "obs": [lab(q) for q in g["q"]], "mod": [lab(q) for q in g["p50"]], "per": [lab(q) for q in g["q_now"]],
        "prob": [classify.prob_between(t["minimum"], t["maximum"], *v) for v in g[["p10", "p50", "p90"]].to_numpy()],
    }))
s = pd.concat(rows, ignore_index=True)
s["padlbar"] = s["obs"].isin(PADDLE).astype(float)
status = s.groupby("horizon").apply(lambda g: pd.Series({
    "n": len(g), "treff_modell_%": (g["mod"] == g["obs"]).mean() * 100,
    "treff_ingen_endring_%": (g["per"] == g["obs"]).mean() * 100,
    "padlbar_målt_%": g["padlbar"].mean() * 100,
    "brier": np.mean((g["prob"] - g["padlbar"]) ** 2),
}))
print("\nPadlestatus per seksjon (døgn)\n", status.round(3).to_string())
s["bin"] = pd.cut(s["prob"], [-0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
rel = s.groupby("bin", observed=True).agg(n=("padlbar", "size"), varslet=("prob", "mean"), målt=("padlbar", "mean"))
print("\nPålitelighet for «padlbar»-sannsynlighet\n", rel.round(2).to_string())

st = day[day["horizon"].between(2, 5)].groupby("station").agg(n=("q", "size"), e_mod=("e_mod", "mean"), e_per=("e_per", "mean"))
st["skill"] = 1 - st["e_mod"] / st["e_per"]
st["feil_%"] = np.expm1(st["e_mod"]) * 100
print(f"\nStasjoner der modellen slår «ingen endring» (dag 2-5): {(st['skill'] > 0).mean() * 100:.0f} %")
print("Svakeste stasjoner (dag 2-5)\n", st.sort_values("e_mod").tail(15).round(2).to_string())

out = DATA / "eval" / "live" / f"verify_{now:%Y-%m-%d}.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({
    "runs": int(d["run_at"].nunique()), "period": [str(d["run_at"].min()), str(d["run_at"].max())],
    "flow": flow.round(4).reset_index().to_dict("records"),
    "status": status.round(4).reset_index().to_dict("records"),
    "reliability": rel.round(4).reset_index().astype({"bin": str}).to_dict("records"),
    "stations": st.round(4).reset_index().to_dict("records"),
}, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
print(f"\nskrev {out.relative_to(DATA.parent)}")
