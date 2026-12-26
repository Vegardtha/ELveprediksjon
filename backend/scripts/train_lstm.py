"""Trener nettet (elvepred/lstm.py) på all historikk og lagrer det i data/models/lstm.npz (~1,5 MB).

    uv run --directory backend python scripts/train_lstm.py

Trenger PyTorch, som installeres én gang (velger CUDA-utgaven når maskinen har GPU):

    uv pip install --directory backend torch --torch-backend=auto

Uten GPU tar det noen timer. Bruker de samme rådataene som train.py, og de samme stasjonene som modellene som ligger
der nå.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib

from elvepred import lstm
from elvepred.model import fit_lstm
from elvepred.model.train import MODELS

p = argparse.ArgumentParser()
p.add_argument("--seeds", type=int, default=fit_lstm.SEEDS, help="antall nett som trenes hver for seg og snittes")
p.add_argument("--updates", type=int, default=fit_lstm.UPDATES)
p.add_argument("--device", help="cuda eller cpu; ellers velges GPU når den finnes")
args = p.parse_args()

t0 = time.perf_counter()
hist = lstm.History(joblib.load(MODELS / "h1_p50.joblib")["stations"])
print(f"{len(hist.stations)} stasjoner klare ({time.perf_counter() - t0:.0f}s)", flush=True)
fit_lstm.fit(hist, args.seeds, args.updates, args.device).save()
print(f"lagret {lstm.FILE} ({lstm.FILE.stat().st_size / 1e6:.1f} MB, {time.perf_counter() - t0:.0f}s)")
