"""Pilot for proposal P3: does a tiny channel-independent prior, pretrained on many generated worlds
and frozen, help where the router is weak (early in a run, the re-lock, the shifting channels)?

    uv run --no-sync python experiments/2026-12-16-pretrained-prior.py corpus <out> <kind> <worlds>
    uv run --no-sync python experiments/2026-12-16-pretrained-prior.py train  <out> <name> <corpus> [aux]
    uv run --no-sync python experiments/2026-12-16-pretrained-prior.py test   <out> <ref dir> <seeds..>

corpus  univariate series (every channel of every world) and the generator's hidden phase per row.
        kind "same":   the shift world's own config, seeds 10,000 and up (the prior knows the rules)
        kind "varied": every rule drawn at random per world, with the sequence period never 5 and
                       the motif patterns never the test world's (the prior must learn a procedure)
train   one GRU (1 -> H) shared by every channel, stateful truncated BPTT over 256 parallel series.
        Loss: MSE of the next value; a variance head on the detached squared error; with `aux`, an
        anchor head reads the generator's phase from the hidden state (Phys-JEPA's static loss).
test    on seeds 500+, standard shift world, frozen; and with a per-channel online RLS head on the
        frozen hidden state (prior mean = the pretrained head). Scored by excess error per group in
        windows, against the router and the online LSTM saved by 2026-12-16-prior-reference.py.

Seeds: pretraining worlds 10,000+ (never a tuning or test seed); nothing was tuned on 500+.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from basic_units import eval as ev
from basic_units.world import shift as shift_mod
from basic_units.world.extra import CONTEXT, LINEAR
from basic_units.world.generator import generate

HERE = Path(__file__).parent
H = 96
WINDOWS = {"early": (2000, 8000), "middle": (8000, 25000), "late": (25000, 49999)}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


uir = _load("2026-12-14-units-in-router")


def shift_world() -> dict:
    return uir.config("config=configs/units.yaml", "shift")["world"]


# ---------------------------------------------------------------- corpus


def _anchor(stream) -> np.ndarray:
    """Per channel and row t: the generator's phase of step t + 1 where a channel has one (1 = the
    sequence leads / regime follows echo), else -1."""
    out = np.full(stream.obs.shape, -1.0, dtype=np.float32)
    for name in shift_mod.SHIFTING:
        out[:, stream.groups[name].start] = stream.needed[name] == LINEAR
    if "regime" in stream.groups:
        out[:, stream.groups["regime"].start] = stream.needed["regime"] == CONTEXT
    return out


def _binary(rng, n) -> list[float]:
    while True:
        p = rng.integers(0, 2, n).astype(float).tolist()
        if p[0] == 1 and sum(p) >= 2:
            return p


def varied_world(rng: np.random.Generator, steps: int) -> tuple[dict, int]:
    """The shift world with every rule drawn at random; returns the config and the period."""
    w = json.loads(json.dumps(shift_world()))
    w["steps"] = steps
    test_blink = [list(map(float, p)) for p in w["motifs"]["blink"]["patterns"]]
    while True:
        pats = [_binary(rng, int(rng.integers(3, 6))) for _ in range(2)]
        differ = any(a != b for a, b in zip(*pats, strict=False))
        if differ and not any(p in test_blink for p in pats):
            break
    w["motifs"]["blink"]["patterns"] = pats
    w["motifs"]["blink"]["mean_gap"] = int(rng.integers(20, 120))
    ramp = int(rng.integers(2, 6))
    base = np.round(np.linspace(1 / (ramp + 1), ramp / (ramp + 1), ramp), 2).tolist()
    w["motifs"]["pulse"]["patterns"] = [base + [0.0], base + [float(rng.choice([0.5, 1.0])), 0.0]]
    w["motifs"]["pulse"]["mean_gap"] = int(rng.integers(150, 1200))
    w["motifs"]["kick"]["mean_gap"] = int(rng.integers(60, 400))
    w["context_hold"] = int(rng.integers(50, 800))
    x = w["extra"]
    x["steady"] = int(rng.integers(300, 5000))
    x["drift"] = float(rng.uniform(0.0005, 0.01))
    x["regime"] = int(rng.integers(500, 8000))
    low, high = float(rng.uniform(0.0, 0.3)), float(rng.uniform(0.7, 0.99))
    x["shift"] = {
        "hold": int(rng.integers(80, 2000)),
        "shares": [low, high],
        "lag": int(rng.integers(10, 300)),
        "lag_spread": float(rng.uniform(0.05, 0.5)),
    }
    period = int(rng.choice([3, 4, 6, 7, 8]))
    return w, period


def corpus(out: Path, kind: str, worlds: int, steps: int = 20000) -> None:
    rng = np.random.default_rng(12345 if kind == "varied" else 54321)
    xs, anchors = [], []
    for i in range(worlds):
        seed = 10_000 + i
        if kind == "same":
            w = json.loads(json.dumps(shift_world()))
            w["steps"], period = steps, 5
        else:
            w, period = varied_world(rng, steps)
        shift_mod.PERIOD = period
        try:
            s = generate(w, seed)
        finally:
            shift_mod.PERIOD = 5
        xs.append(s.obs.T.astype(np.float32))
        anchors.append(_anchor(s).T)
    x, a = np.concatenate(xs), np.concatenate(anchors)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"corpus-{kind}.npz", x=x, a=a)
    print(kind, x.shape, "anchored series", int((a[:, 0] >= 0).sum()))


# ---------------------------------------------------------------- model


class Prior(nn.Module):
    def __init__(self, hidden: int = H):
        super().__init__()
        self.gru = nn.GRU(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)
        self.logvar = nn.Linear(hidden, 1)
        self.anchor = nn.Linear(hidden, 1)

    def forward(self, x, h=None):
        z, h = self.gru(x.unsqueeze(-1), h)
        return z, h

    def outputs(self, z):
        return self.head(z).squeeze(-1), self.logvar(z.detach()).squeeze(-1), self.anchor(z).squeeze(-1)


def train(out: Path, name: str, corpus_path: str, aux: float, updates: int = 1500) -> None:
    torch.manual_seed(0)
    torch.set_num_threads(2)
    d = np.load(corpus_path)
    x, a = torch.from_numpy(d["x"]), torch.from_numpy(d["a"])
    n, steps = x.shape
    held = torch.arange(n) >= int(0.9 * n)  # last 10% of series: held-out worlds for the loss
    train_ids = torch.nonzero(~held).squeeze(1)
    model = Prior()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates)
    B, L = 256, 200
    gen = torch.Generator().manual_seed(0)
    done, log, began = 0, [], time.perf_counter()
    while done < updates:
        ids = train_ids[torch.randint(len(train_ids), (B,), generator=gen)]
        gain = torch.exp(torch.empty(B, 1).uniform_(-0.35, 0.35, generator=gen))
        shift = torch.empty(B, 1).normal_(0, 0.3, generator=gen)
        xs, an = x[ids] * gain + shift, a[ids]
        h = None
        for s in range(0, steps - 1 - L, L):
            inp, tgt, anc = xs[:, s : s + L], xs[:, s + 1 : s + L + 1], an[:, s : s + L]
            z, h = model(inp, h)
            h = h.detach()
            mean, logvar, logit = model.outputs(z)
            sq = (mean - tgt) ** 2
            mse = (sq / gain**2).mean()
            nll = 0.5 * (logvar + sq.detach() / logvar.exp()).mean()
            mask = anc >= 0
            anchor = (
                nn.functional.binary_cross_entropy_with_logits(logit[mask], anc[mask])
                if mask.any()
                else torch.zeros(())
            )
            loss = mse + 0.1 * nll + aux * anchor
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            done += 1
            if done % 100 == 0:
                log.append({"update": done, "mse": mse.item(), "anchor": anchor.item()})
                print(done, round(mse.item(), 4), round(anchor.item(), 4),
                      round(time.perf_counter() - began), flush=True)
            if done >= updates:
                break
    with torch.no_grad():  # held-out worlds, first 5,000 steps, in batches
        xh, vals = x[held][:, :5001], []
        for i in range(0, len(xh), 64):
            z, _ = model(xh[i : i + 64, :-1])
            mean, _, _ = model.outputs(z)
            vals.append(((mean - xh[i : i + 64, 1:]) ** 2).mean(1))
        val = float(torch.cat(vals).mean())
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / f"{name}.pt")
    meta = {"name": name, "corpus": corpus_path, "aux": aux, "updates": updates, "H": H,
            "held_out_mse": val, "seconds": time.perf_counter() - began, "log": log}
    (out / f"{name}.json").write_text(json.dumps(meta, indent=1))
    print("held-out mse", val)


# ---------------------------------------------------------------- test


def frozen(model: Prior, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Row t predicts obs[t + 1]; one pass over every channel at once (the backbone is frozen, so
    the hidden states do not depend on anything learned online)."""
    with torch.no_grad():
        z, _ = model(torch.from_numpy(obs.T.astype(np.float32)))
        mean, logvar, logit = model.outputs(z)
    return z.numpy(), mean.numpy().T, logvar.exp().numpy().T, logit.numpy().T


def rls_head(z: np.ndarray, obs: np.ndarray, w0: np.ndarray, b0: float,
             prior_var: float = 0.01, forget: float = 0.9995) -> np.ndarray:
    """Per channel, Bayesian linear regression of the next value on [z, 1], started at the
    pretrained head (prior mean) and updated by RLS after each target arrives. Prequential."""
    C, T, D = z.shape
    feats = np.concatenate([z, np.ones((C, T, 1), np.float32)], axis=2).astype(np.float64)
    w = np.tile(np.append(w0, b0), (C, 1))
    P = np.tile(np.eye(D + 1) * prior_var, (C, 1, 1))
    pred = np.zeros((T, C))
    for t in range(T):
        f = feats[:, t]
        pred[t] = np.einsum("cd,cd->c", w, f)
        if t + 1 < T:
            err = obs[t + 1] - pred[t]
            Pf = np.einsum("cij,cj->ci", P, f)
            k = Pf / (forget + np.einsum("ci,ci->c", f, Pf))[:, None]
            w += k * err[:, None]
            P = (P - np.einsum("ci,cj->cij", k, Pf)) / forget
    return pred


def stack(a: np.ndarray, b: np.ndarray, obs: np.ndarray, forget: float = 0.999) -> np.ndarray:
    """Per channel, RLS on [a, b] (no bias), started at (0.5, 0.5): the prior as a second opinion
    next to the router, as a cheap stand-in for a router tool. Prequential."""
    T, C = obs.shape
    w = np.full((C, 2), 0.5)
    P = np.tile(np.eye(2) * 1.0, (C, 1, 1))
    pred = np.zeros((T, C))
    for t in range(T):
        f = np.stack([a[t], b[t]], axis=1)
        pred[t] = (w * f).sum(1)
        if t + 1 < T:
            err = obs[t + 1] - pred[t]
            Pf = np.einsum("cij,cj->ci", P, f)
            k = Pf / (forget + np.einsum("ci,ci->c", f, Pf))[:, None]
            w += k * err[:, None]
            P = (P - np.einsum("ci,cj->cij", k, Pf)) / forget
    return pred


def window_scores(pred: np.ndarray, stream) -> dict[str, float]:
    out = {}
    for label, (start, stop) in WINDOWS.items():
        mine, best = (
            ev.group_means(ev.errors(p, stream, start, stop)) for p in (pred, stream.oracle)
        )
        ex = {}
        for g in mine:
            spread = np.mean(stream.obs[start + 1 : stop + 1, stream.groups[g]].var(0))
            ex[g] = (mine[g] - best[g]) / spread
            out[f"{label}/{g}"] = float(ex[g])
        out[f"{label}/mean"] = float(np.mean(list(ex.values())))
        out[f"{label}/shifting"] = float(np.mean([ex[g] for g in shift_mod.SHIFTING]))
    return out


def relock(pred: np.ndarray, stream, start: int = 25000) -> dict[str, float]:
    """Error above the oracle's (1 = variance) after a return to the sequence, by steps since it,
    mean over the three shifting channels; as combined.after_changes but from `start`."""
    spans = ((0, 1), (1, 3), (3, 6), (6, 12), (12, 25))
    rows = {s: [] for s in spans}
    n = len(stream.obs)
    for name in shift_mod.SHIFTING:
        c, needed = stream.groups[name].start, stream.needed[name]
        above = np.zeros(n)
        above[1:] = (pred[:-1, c] - stream.oracle[:-1, c]) ** 2
        starts = np.flatnonzero(np.diff(needed)) + 2
        for t in starts:
            if needed[t - 1] == LINEAR and start < t < n - 150:
                for lo, hi in spans:
                    rows[(lo, hi)].append(above[t + lo : t + hi].mean())
    return {f"relock/{lo}..{hi}": float(np.mean(v)) for (lo, hi), v in rows.items()}


def probe(z_fit, a_fit, z_test, a_test) -> dict[str, float]:
    """Linear read-out of the phase from the hidden state: fit by least squares on one seed,
    scored as accuracy on another, per anchored channel."""
    out = {}
    for c in range(a_fit.shape[1]):
        if a_fit[0, c] < 0:
            continue
        X = np.c_[z_fit[c], np.ones(len(z_fit[c]))]
        w = np.linalg.lstsq(X, a_fit[:, c] - 0.5, rcond=None)[0]
        got = (np.c_[z_test[c], np.ones(len(z_test[c]))] @ w) > 0
        out[c] = float((got == (a_test[:, c] > 0.5)).mean())
    return out


def test(out: Path, ref: Path, seeds: list[int], names: list[str]) -> None:
    torch.set_num_threads(2)
    combined = uir.combined
    cfgw = shift_world()
    rows, probes = [], {}
    for seed in seeds:
        stream = generate(cfgw, seed)
        obs = stream.obs
        preds = {"oracle": stream.oracle, "persistence": obs}
        preds["ideal (Bayes, knows rules)"] = combined.ideal(stream, {"world": cfgw})
        for system in ("router", "lstm"):
            path = ref / f"{system}-s{seed}.npy"
            if path.exists():
                preds[system] = np.load(path)
        zs = {}
        for name in names:
            model = Prior()
            model.load_state_dict(torch.load(out / f"{name}.pt"))
            z, mean, var, _ = frozen(model, obs)
            zs[name] = z
            preds[f"{name}: frozen"] = mean
            w0 = model.head.weight.detach().numpy()[0]
            b0 = float(model.head.bias.detach().numpy()[0])
            t0 = time.perf_counter()
            preds[f"{name}: + online head"] = rls_head(z, obs, w0, b0)
            print(seed, name, "head s", round(time.perf_counter() - t0, 1), flush=True)
        if "router" in preds:
            for name in names:
                preds[f"router + {name}"] = stack(preds["router"], preds[f"{name}: + online head"], obs)
        for system, p in preds.items():
            rows.append({"system": system, "seed": seed} | window_scores(p, stream) | relock(p, stream))
        probes[seed] = (zs, _anchor(stream))
    # phase probe: fit on the first seed, score on the second
    probe_out = {}
    if len(seeds) > 1:
        (z0, a0), (z1, a1) = probes[seeds[0]], probes[seeds[1]]
        for name in names:
            probe_out[name] = probe(z0[name], a0, z1[name], a1)
    out.mkdir(parents=True, exist_ok=True)
    (out / "test.json").write_text(json.dumps({"rows": rows, "probe": probe_out}, indent=1))
    show(rows)
    print("phase probe accuracy (fit seed", seeds[0], ", test seed", seeds[1] if len(seeds) > 1 else "", "):")
    print(json.dumps(probe_out, indent=1))


def show(rows: list[dict]) -> None:
    systems = list(dict.fromkeys(r["system"] for r in rows))
    keys = [k for k in rows[0] if k not in ("system", "seed")]
    print(f"{'':22}", " ".join(f"{s[:16]:>16}" for s in systems))
    for k in keys:
        cells = []
        for s in systems:
            v = [r[k] for r in rows if r["system"] == s]
            cells.append(f"{np.mean(v):16.4f}")
        print(f"{k[:22]:22}", " ".join(cells))


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2])
    if mode == "corpus":
        corpus(out, sys.argv[3], int(sys.argv[4]))
    elif mode == "train":
        aux = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
        updates = int(sys.argv[6]) if len(sys.argv) > 6 else 1500
        train(out, sys.argv[3], sys.argv[4], aux, updates)
    elif mode == "test":
        names = sys.argv[4].split(",")
        test(out, Path(sys.argv[3]), [int(s) for s in sys.argv[5:]], names)
