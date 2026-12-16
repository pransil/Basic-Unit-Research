"""P3 mechanism pilot on a minimal Genesis scene (one sliding box, unknown friction and mass, a pusher,
an occluder). Question: can a small encoder, pretrained on many simulated worlds with the true
simulator state and parameters as anchors (Phys-JEPA's static loss, with real physical variables),
infer friction, mass and the occluded state from a short noisy history well enough that rolling the
simulator forward from its belief (hard-constrained prediction) beats (a) the simulator with nominal
parameters from the same state belief and (b) a black-box GRU that predicts positions directly?

    python pilot.py <out dir>
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn
sys.path.insert(0, str(Path(__file__).parent))
import world

H = 30
HS = (1, 10, 30)
torch.manual_seed(0)
torch.set_num_threads(4)


def features(d):
    vis = d["visible"][..., None].astype(np.float32)
    return np.concatenate([d["obs"] * 2, vis, d["push"] / world.FMAX], -1).astype(np.float32)


def targets(d):
    """Anchors: state (pos, vel) and log parameters, normalised."""
    st = np.concatenate([d["pos"] * 2, d["vel"]], -1)
    pr = np.stack([np.log(d["mu"]), np.log(d["mass"])], -1)
    return st.astype(np.float32), pr.astype(np.float32)


def future(d):
    """Displacement of position over the next H steps, from t: (B, T, H, 2); NaN past the end."""
    B, T, _ = d["pos"].shape
    out = np.full((B, T, H, 2), np.nan, np.float32)
    for h in range(1, H + 1):
        out[:, : T - h, h - 1] = d["pos"][:, h:] - d["pos"][:, : T - h]
    return out


class Enc(nn.Module):
    def __init__(self, hid=128, direct=False):
        super().__init__()
        self.gru = nn.GRU(5, hid, num_layers=2, batch_first=True)
        self.state, self.par = nn.Linear(hid, 4), nn.Linear(hid, 2)
        self.direct = nn.Sequential(nn.Linear(hid + 2, 128), nn.ReLU(), nn.Linear(128, H * 2)) if direct else None

    def forward(self, x):
        z, _ = self.gru(x)
        return z


def train(model, d, kind, updates=1500, L=150, B=64):
    x = torch.from_numpy(features(d)); st, pr = map(torch.from_numpy, targets(d))
    fut = torch.from_numpy(future(d)) * 2
    push_next = torch.from_numpy((np.roll(d["push"], -1, axis=1) / world.FMAX).astype(np.float32))
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates)
    n, T = x.shape[:2]
    g = torch.Generator().manual_seed(1)
    for u in range(updates):
        i = torch.randint(n, (B,), generator=g)
        z = model(x[i, :L + 0])  # whole prefix from the start, so beliefs are formed from t = 0
        # random end lengths would be better; the GRU sees prefixes of every length anyway
        if kind == "anchor":
            loss = ((model.state(z) - st[i, :L]) ** 2).mean() + ((model.par(z) - pr[i, None, :].expand(-1, L, -1)) ** 2).mean()
        else:
            pred = model.direct(torch.cat([z, push_next[i, :L]], -1)).view(B, L, H, 2)
            f = fut[i, :L]; m = ~torch.isnan(f)
            loss = ((pred - torch.nan_to_num(f))[m] ** 2).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        if u % 250 == 0:
            print(kind, u, round(loss.item(), 5), flush=True)
    return model


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    T = 300
    began = time.time()
    NB = int(os.environ.get('NB', 512)); NK = int(os.environ.get('NK', 4)); UP = int(os.environ.get('UP', 1500))
    tr = [world.gen(NB, T, 1000 + k) for k in range(NK)]  # 2,048 training worlds
    d = {k: np.concatenate([t[k] for t in tr]) for k in tr[0]}
    te = world.gen(256, T, 7)  # test worlds, another seed
    print("data s", round(time.time() - began), flush=True)
    enc = train(Enc(), d, "anchor", updates=UP, L=T)
    blk = train(Enc(direct=True), d, "direct", updates=UP, L=T)
    torch.save(enc.state_dict(), out / "enc.pt"); torch.save(blk.state_dict(), out / "direct.pt")
    print("train s", round(time.time() - began), flush=True)

    # test windows: one start per world at a random t >= 40, quiet (no push in t+1..t+H-1);
    # the push at t (seen as it acts) is applied by every predictor
    rng = np.random.default_rng(3)
    rows = []
    with torch.no_grad():
        x = torch.from_numpy(features(te))
        z = enc(x); zb = blk(x)
        st = enc.state(z).numpy(); pr = enc.par(z).numpy()
    res = {}
    for trial in range(4):
        starts = []
        for b in range(256):
            for _ in range(200):
                t = int(rng.integers(40, T - H - 1))
                if trial % 2 == 1 and not np.abs(te["push"][b, t]).sum():
                    # odd trials: windows that open with a push (mass matters)
                    cand = np.flatnonzero(np.abs(te["push"][b, 40:T - H - 1]).sum(-1) > 0) + 40
                    if len(cand) == 0:
                        break
                    t = int(rng.choice(cand))
                if np.abs(te["push"][b, t + 1:t + H]).sum() == 0:
                    starts.append((b, t)); break
        bs = np.array([s[0] for s in starts]); ts = np.array([s[1] for s in starts])
        N = len(bs)
        roll = world.Rollout(N)
        true_pos, true_vel = te["pos"][bs, ts], te["vel"][bs, ts]
        bel_pos, bel_vel = st[bs, ts, :2] / 2, st[bs, ts, 2:]
        mu_hat, m_hat = np.exp(pr[bs, ts, 0]), np.exp(pr[bs, ts, 1])
        nom_mu, nom_m = np.full(N, np.sqrt(world.MU[0] * world.MU[1])), np.full(N, np.sqrt(world.MASS[0] * world.MASS[1]))
        push = te["push"][bs, ts]
        truth = np.stack([te["pos"][bs, ts + h] for h in range(1, H + 1)], 1)
        sysm = {
            "oracle (true state, true params)": (true_pos, true_vel, te["mu"][bs], te["mass"][bs]),
            "true state, nominal params": (true_pos, true_vel, nom_mu, nom_m),
            "true state, inferred params": (true_pos, true_vel, mu_hat, m_hat),
            "belief state, nominal params": (bel_pos, bel_vel, nom_mu, nom_m),
            "belief state, inferred params (P3)": (bel_pos, bel_vel, mu_hat, m_hat),
        }
        preds = {k: roll.run(*v, push, H) for k, v in sysm.items()}
        with torch.no_grad():
            pn = torch.from_numpy((push / world.FMAX).astype(np.float32))
            # direct model: its push input is the push applied from t (the same information)
            dd = blk.direct(torch.cat([zb[bs, ts], pn], -1)).view(N, H, 2).numpy() / 2
        # trained on displacement from the true position at t; it starts from the same belief as P3
        preds["black-box GRU (direct)"] = bel_pos[:, None] + dd
        preds["hold last belief"] = np.repeat(bel_pos[:, None], H, 1)
        occ = ~te["visible"][bs, ts]
        label = "push" if trial % 2 else "quiet"
        for k, p in preds.items():
            e = np.linalg.norm(p - truth, axis=-1)
            for h in HS:
                res.setdefault((label, k, "all", h), []).append(e[:, h - 1])
                res.setdefault((label, k, "occluded", h), []).append(e[occ, h - 1])
        pe = {"mu_rel_err": np.abs(mu_hat / te["mu"][bs] - 1), "mass_rel_err": np.abs(m_hat / te["mass"][bs] - 1),
              "state_pos_err": np.linalg.norm(bel_pos - true_pos, axis=-1), "occluded": occ}
        for k, v in pe.items():
            res.setdefault((label, "inference", k, 0), []).append(np.asarray(v, float))
    table = {}
    for key, v in res.items():
        v = np.concatenate(v)
        table[" | ".join(map(str, key))] = {"mean": float(np.mean(v)) if len(v) else None,
                                             "se": float(np.std(v) / np.sqrt(len(v))) if len(v) else None, "n": int(len(v))}
    # parameter error when the mass has been revealed by an earlier push, vs not
    (out / "results.json").write_text(json.dumps(table, indent=1))
    for k, v in table.items():
        if v["mean"] is not None:
            print(f"{k:75} {v['mean']:.4f} ± {v['se']:.4f} (n={v['n']})")
    print("total s", round(time.time() - began))


if __name__ == "__main__":
    main(sys.argv[1])
