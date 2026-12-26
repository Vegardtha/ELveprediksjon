"""Trener nettet i elvepred/lstm.py med PyTorch, på GPU hvis den finnes.

Hvert steg trekker tilfeldige stasjoner og perioder på WARM + SPAN døgn. Enkoderen leser hele perioden én gang, og fra
ISSUES tilfeldige dager i de siste SPAN døgnene lages en ni døgns prognose fra et tilfeldig klokkeslett.

Været framover er tre slag: ekte arkivprognoser (P_ARCHIVE av periodene), historisk vær med prognosefeil fra liknende
arkivdøgn (`analogs`), og litt fasitvær (P_TRUTH). Uten prognosefeilene lærer nettet at værmeldingen alltid stemmer.
"""
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import torch
except ImportError as e:
    raise ImportError("PyTorch mangler. Installer det én gang: "
                      "uv pip install --directory backend torch --torch-backend=auto") from e
from torch import nn
from torch.nn import functional as F

from elvepred import analogs
from elvepred.features import HOURS
from elvepred.lstm import CAL, DECODER, ENCODER, N_H, WARM, Bundle, History

# 64 celler og 0.4 dropout er også det NVE endte på for 200 norske felt (HESS 30, 6207, 2026)
HIDDEN, HIDDEN_DEC, EMBED, CONTEXT, DROPOUT = 64, 64, 16, 32, 0.4
SEEDS, UPDATES, BATCH, SPAN, ISSUES, LR = 5, 12000, 64, 120, 20, 2e-3
P_ARCHIVE, P_TRUTH = 0.3, 0.1
W_EVENT = 2.0
W_LEAD = 1.0  # dag h veies med h^-W_LEAD: feilene vokser med h, og uten dette bestemmer dag 7–9 nesten alt
TAU = (0.1, 0.5, 0.9)
EMA = 0.998  # glidende snitt av vektene; jevner ut støyen fra de siste stegene


class Net(nn.Module):
    """Samme navn og rekkefølge på vektene som `lstm.encode` og `lstm.decode` regner med."""

    def __init__(self, traits: np.ndarray):
        super().__init__()
        self.emb = nn.Embedding(len(traits), EMBED)  # det nettet selv finner ut om hver stasjon
        nn.init.normal_(self.emb.weight, 0, 0.3)
        self.register_buffer("traits", torch.as_tensor(traits))
        known = EMBED + traits.shape[1]
        self.enc = nn.LSTM(len(ENCODER) + known, HIDDEN, batch_first=True)
        self.dec = nn.LSTM(len(DECODER) + known + CONTEXT, HIDDEN_DEC, batch_first=True)
        self.h0, self.c0, self.ctx = (nn.Linear(HIDDEN, n) for n in (HIDDEN_DEC, HIDDEN_DEC, CONTEXT))
        self.head = nn.Linear(HIDDEN_DEC, 3)
        self.head.weight.data *= 0.1
        self.head.bias.data.zero_()
        for m in (self.enc, self.dec):  # glemmeporten starter åpen, så nettet husker lenge fra begynnelsen
            m.bias_ih_l0.data[m.hidden_size:2 * m.hidden_size] = 2.0

    def forward(self, who, enc, pos, x, base):
        """who (B,), enc (B, døgn, ENCODER), pos (B, K) utstedelsesdager, x (B·K, N_H, DECODER), base (B·K, N_H)."""
        e = torch.cat([F.dropout(self.emb(who), DROPOUT, self.training), self.traits[who]], -1)
        out, _ = self.enc(torch.cat([enc, e[:, None].expand(-1, enc.shape[1], -1)], -1))
        s = out.gather(1, pos[..., None].expand(-1, -1, HIDDEN)).flatten(0, 1)
        s = F.dropout(s, DROPOUT, self.training)
        side = torch.cat([e.repeat_interleave(pos.shape[1], 0), torch.tanh(self.ctx(s))], -1)
        y, _ = self.dec(torch.cat([x, side[:, None].expand(-1, N_H, -1)], -1),
                        (torch.tanh(self.h0(s))[None].contiguous(), self.c0(s)[None].contiguous()))
        z = self.head(F.dropout(y, DROPOUT, self.training))
        mid = base + z[..., 0]
        return torch.stack([mid - F.softplus(z[..., 1] - 1), mid, mid + F.softplus(z[..., 2] - 1)], -1)

    @staticmethod
    def export(state: dict) -> dict[str, np.ndarray]:
        """Vektene slik lstm.py vil ha dem: de faste trekkene ligger etter det lærte i `emb.weight`."""
        p = {k: v.cpu().numpy() for k, v in state.items()}
        p["emb.weight"] = np.concatenate([p["emb.weight"], p.pop("traits")], axis=1)
        return p


class Sampler:
    def __init__(self, hist: History, seed: int):
        self.h, self.rng = hist, np.random.default_rng(seed)
        t = np.arange(len(hist.days))
        known = ~np.isnan(hist.q) & (t >= WARM) & (t < hist.end - 1)  # målet dagen etter må være innen `until`
        self.issue = [np.flatnonzero(k) for k in known]
        self.recent = [d[d >= hist.arch + 30] for d in self.issue]
        self.who = np.array([i for i, d in enumerate(self.issue) if len(d)])

    def __call__(self):
        h, rng, L = self.h, self.rng, WARM + SPAN
        who = rng.choice(self.who, BATCH)
        fresh = rng.random(BATCH) < P_ARCHIVE
        end = np.array([rng.choice(self.recent[i] if f and len(self.recent[i]) else self.issue[i])
                        for i, f in zip(who, fresh)])
        end = np.maximum(end, L - 1)
        start = end - L + 1
        pos = rng.integers(WARM - 1, L, (BATCH, ISSUES))
        i, t = np.repeat(who, ISSUES), (start[:, None] + pos).ravel()
        j = rng.integers(0, len(HOURS), len(i))
        near = np.where(rng.random(len(i)) < P_TRUTH, -1, h.near[i, t, rng.integers(0, analogs.NEAREST, len(i))])
        x, base = h.rows(i, t, j, np.repeat(fresh, ISSUES), near)
        T = t[:, None] + np.arange(1, N_H + 1)
        y = h.y[i[:, None], T]
        ok = ~np.isnan(y) & (T < h.end) & ~np.isnan(h.q[i, t])[:, None]
        enc = h.enc[who[:, None], start[:, None] + np.arange(L)]
        return who, enc, pos, x, base, np.nan_to_num(y).astype("float32"), ok.astype("float32")


def event(x: torch.Tensor) -> torch.Tensor:
    """Dager der elva er i bevegelse eller det er meldt mye regn, bestemt av inndata og ikke av fasit."""
    rain = (3 * x[..., DECODER.index("rr")]) ** 2
    moving = x[..., DECODER.index("d24")].abs() > 0.3
    return (rain.cumsum(1) + (3 * x[..., DECODER.index("rr_next")]) ** 2 >= 15) | moving


def fit(hist: History, seeds: int = SEEDS, updates: int = UPDATES, device: str | None = None, log=print) -> Bundle:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    hist.max_rain  # regnes ut før trådene starter
    nets = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        net = Net(hist.traits).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=updates, pct_start=0.1, final_div_factor=30)
        mean = {k: v.detach().clone() for k, v in net.state_dict().items()}
        tau = torch.tensor(TAU, device=device)
        lead = torch.arange(1, N_H + 1, device=device) ** -W_LEAD
        sampler, t0, losses = Sampler(hist, seed), time.perf_counter(), []
        with ThreadPoolExecutor(1) as pool:  # neste bunke lages mens GPU-en regner
            queue = deque(pool.submit(sampler) for _ in range(3))
            for step in range(updates):
                who, enc, pos, x, base, y, ok = (torch.as_tensor(v).to(device) for v in queue.popleft().result())
                queue.append(pool.submit(sampler))
                d = y[..., None] - net(who, enc, pos, x, base)
                loss = torch.maximum(tau * d, (tau - 1) * d).sum(-1)
                w = ok * lead * ((1 + (W_EVENT - 1) * event(x)) if W_EVENT != 1 else 1)
                loss = (loss * w).sum() / w.sum()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                plan.step()
                k = min(EMA, (step + 1) / (step + 10))
                for name, v in net.state_dict().items():
                    mean[name].lerp_(v, 1 - k)
                losses.append(loss.detach())
                if (step + 1) % max(updates // 5, 1) == 0:
                    log(f"  frø {seed}: steg {step + 1}/{updates}, tap {torch.stack(losses[-500:]).mean():.4f} "
                        f"({time.perf_counter() - t0:.0f}s, {device})", flush=True)
        nets.append(Net.export(mean))
    return Bundle(nets, {"stations": hist.stations, "known": hist.known, "scales": hist.scales, "upstream": hist.upstream,
                         "updates": updates, "trained_to": str(hist.days[hist.end - 1].date()),
                         "library": f"torch {torch.__version__}", "device": device})
