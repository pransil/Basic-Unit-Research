"""P3 v2 decisive experiment (C3's design) on shared world v1, seeds 500-504, whole stream.

theta rows (same Genesis rollout, same start state = each box's observation at the push step, true state if hidden):
  nominal | closed-form (causal: mass = median J/|dv| over jumps of a resting box; friction = mean deceleration
  while sliding / (k g), k fitted on tuning seeds 0-3) | encoder (pretrained, exp2.Enc on world-v1 tables) | oracle
Windows: every push p with no other push in (p, p+30]: position error at p+10, p+30 of the pushed box, split by the
box's push count (1st, 2nd, 3rd+). Mass: velocity-jump error at p from obs[p-1] given the push and its direction.
Occluder: crossings (seen, hidden..., seen), whole stream.
Actor: push-time NLL (bits/step, any box pushed at t+1) of (a) an online herald-delay histogram from observed jumps,
(b) a pretrained hazard GRU on lamps and pusher position, (c) base rate only.
"""
import glob, json, os, sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn
sys.path.insert(0, str(Path(__file__).parent))
import exp2
from exp2 import Enc, box_inputs, p3_params, Table, NOM_M, NOM_F, G, DT

HERE = Path(__file__).parent
STREAMS = Path("/mnt/project-files/architecture-reviews/world/streams")
J = 0.15
torch.manual_seed(0)


def push_steps_obs(w):
    """Steps t at which some seen box's speed rose by > 0.3 m/s between t-1 and t (observed pushes)."""
    obs = w["obs"]; T = len(obs); ev = np.zeros(T, bool)
    for b in range(3):
        v = obs[:, 4 * b + 2:4 * b + 4]; s = np.linalg.norm(v, axis=1)
        d = np.linalg.norm(v[1:] - v[:-1], axis=1)
        ev[1:] |= np.nan_to_num((s[1:] - s[:-1] > 0.3) | ((d > 0.3) & (s[:-1] < 0.05)), nan=False)
    return ev


def closed_form(w, k):
    obs = w["obs"]; T = len(obs)
    m = np.full((T, 3), NOM_M); f = np.full((T, 3), NOM_F)
    for b in range(3):
        v = obs[:, 4 * b + 2:4 * b + 4]
        s0, s1 = np.linalg.norm(v[:-1], axis=1), np.linalg.norm(v[1:], axis=1)
        jmp = np.linalg.norm(v[1:] - v[:-1], axis=1)
        ok = ~np.isnan(s0) & ~np.isnan(s1)
        pm = ok & (np.nan_to_num(s0, nan=9) < 0.05) & (np.nan_to_num(jmp) > 0.3)
        sl = ok & (np.nan_to_num(s0) > 0.1) & (np.nan_to_num(s1) > 0.1) & (np.nan_to_num(s0) < 2) & (np.nan_to_num(jmp, nan=9) < 0.15)
        dec = np.where(sl, np.nan_to_num(s0 - s1) / DT, 0.0)
        ns, ss = np.cumsum(sl), np.cumsum(dec)
        vals = []
        for t in range(1, T):
            if pm[t - 1]:
                vals.append(J / jmp[t - 1])
            if vals:
                m[t, b] = np.median(vals)
            if ns[t - 1] >= 5:
                f[t, b] = np.clip(ss[t - 1] / ns[t - 1] / (k * G), 0.01, 1.0)
    return m, f


def fit_k():
    r = []
    for s in range(4):
        w = np.load(STREAMS / f"s{s}.npz"); _, f = closed_form(w, 1.0)
        r += list(f[-1] / w["friction"])
    return float(np.mean(r))


# ---------------------------------------------------------------- actor
def actor_inputs(w):
    obs = w["obs"]; pus = obs[:, 12:14]; seen = ~np.isnan(pus[:, :1])
    return np.concatenate([obs[:, 14:17], np.nan_to_num(pus) * 2, seen], 1).astype(np.float32)


def actor_labels(w):
    T = len(w["obs"]); y = np.zeros(T, np.float32)
    pt = w["push_t"]; y[pt[pt >= 1] - 1] = 1  # row t: a push acts on step t+1
    return y


class Hazard(nn.Module):
    def __init__(self):
        super().__init__(); self.gru = nn.GRU(6, 32, batch_first=True); self.out = nn.Linear(32, 1)

    def forward(self, x):
        z, _ = self.gru(x); return self.out(z).squeeze(-1)


def train_hazard(updates=400):
    files = sorted(glob.glob(str(HERE / "pre" / "*.npz")))
    X = torch.from_numpy(np.stack([actor_inputs(np.load(f))[:3000] for f in files]))
    Y = torch.from_numpy(np.stack([actor_labels(np.load(f))[:3000] for f in files]))
    m = Hazard(); opt = torch.optim.Adam(m.parameters(), lr=3e-3); g = torch.Generator().manual_seed(0)
    for u in range(updates):
        i = torch.randint(len(X), (16,), generator=g)
        loss = nn.functional.binary_cross_entropy_with_logits(m(X[i]), Y[i])
        opt.zero_grad(); loss.backward(); opt.step()
        if u % 100 == 0:
            print("hazard", u, round(loss.item(), 4), flush=True)
    torch.save(m.state_dict(), HERE / "hazard-v1.pt")


def histogram_hazard(w, maxd=60):
    """Online: p(push at t+1) from observed jumps and herald flashes seen so far."""
    T = len(w["obs"]); herald = w["obs"][:, 16] > 0.5; ev = push_steps_obs(w)
    delays, n_her, n_fol, n_free, p = [], 0, 0, 0, np.zeros(T)
    open_h = []  # heralds not yet followed
    for t in range(T):
        # learn from step t (observed now)
        if herald[t]:
            n_her += 1; open_h.append(t)
        if ev[t]:
            cand = [h for h in open_h if 0 < t - h <= maxd]
            if cand:
                h = cand[0]; delays.append(t - h); open_h.remove(h); n_fol += 1
            else:
                n_free += 1
        open_h = [h for h in open_h if t - h < maxd]
        # predict t+1
        u = (n_free + 1) / (t + 500)
        fol = (n_fol + 1) / (n_her + 2)
        ks = np.arange(1, maxd + 1)
        if delays:
            dd = np.array(delays); pmf = np.exp(-0.5 * ((ks[:, None] - dd[None]) / 2.0) ** 2).sum(1)
            pmf = pmf / pmf.sum(); a = 1 / (len(delays) + 1); pmf = (1 - a) * pmf + a / maxd
        else:
            pmf = np.full(maxd, 1 / maxd)
        q = u + sum(fol * pmf[t + 1 - h - 1] for h in open_h if 1 <= t + 1 - h <= maxd)
        p[t] = np.clip(q, 1e-4, 0.99)
    return p


def bits(p, y):
    return -(y * np.log2(p) + (1 - y) * np.log2(1 - p))


# ---------------------------------------------------------------- main
def main():
    torch.set_num_threads(4)
    k = fit_k(); print("k (tuning seeds 0-3)", round(k, 3), flush=True)
    enc = Enc(); enc.load_state_dict(torch.load(HERE / "enc-v1.pt"))
    haz = Hazard(); haz.load_state_dict(torch.load(HERE / "hazard-v1.pt"))
    windows, actor, mass_rows, par_err = [], {}, [], {}
    for seed in range(500, 505):
        w = np.load(STREAMS / f"s{seed}.npz"); obs, tb = w["obs"], w["true_box"]; T = len(obs)
        start = np.where(np.isnan(obs[:, :12].reshape(T, 3, 4)), tb, obs[:, :12].reshape(T, 3, 4))
        pm, pf, lv = p3_params(w, enc)
        th = {"nominal": (np.full((T, 3), NOM_M), np.full((T, 3), NOM_F)), "closed-form": closed_form(w, k),
              "encoder": (pm, pf), "oracle": (np.tile(w["mass"], (T, 1)), np.tile(w["friction"], (T, 1)))}
        pt, pb = w["push_t"], w["push_box"]; pushed = np.zeros(T + 40, bool); pushed[pt] = True
        count = np.zeros(3, int)
        for j, (p, b) in enumerate(zip(pt, pb)):
            count[b] += 1; nth = min(count[b], 3)
            # mass: jump error from obs[p-1], given the push and its direction
            if p >= 1 and not np.isnan(obs[p - 1, 4 * b + 2]):
                d = w["push_dv"][j] / np.linalg.norm(w["push_dv"][j])
                for r, (mm, _) in th.items():
                    pred = obs[p - 1, 4 * b + 2:4 * b + 4] + J / mm[p - 1, b] * d
                    mass_rows.append(dict(seed=seed, nth=int(nth), row=r, err=float(np.linalg.norm(pred - tb[p, b, 2:]))))
            if p + 31 < T and not pushed[p + 1:p + 31].any():
                windows.append(dict(seed=seed, kind="push", nth=int(nth), box=int(b), H=30, start=start[p],
                                    hidden=bool(np.isnan(obs[p, 4 * b])),
                                    th={r: (v[0][p], v[1][p]) for r, v in th.items()},
                                    tgt={10: tb[p + 10, b, :2], 30: tb[p + 30, b, :2]}))
        for b in range(3):
            hid = np.isnan(obs[:, 4 * b]); a = 1
            while a < T - 1:
                if hid[a] and not hid[a - 1]:
                    e = a
                    while e < T and hid[e]:
                        e += 1
                    if e < T and e - a + 1 <= 100 and not pushed[a:e + 1].any() and np.linalg.norm(start[a - 1, b, 2:]) > 0.05:
                        windows.append(dict(seed=seed, kind="occluder", nth=0, box=b, H=e - a + 1, start=start[a - 1],
                                            hidden=False, th={r: (v[0][a - 1], v[1][a - 1]) for r, v in th.items()},
                                            tgt={"exit": tb[e, b, :2]}, persist=obs[a - 1, 4 * b:4 * b + 2]))
                    a = e
                a += 1
        # actor
        y = actor_labels(w)
        with torch.no_grad():
            ph = torch.sigmoid(haz(torch.from_numpy(actor_inputs(w))[None]))[0].numpy().clip(1e-4, 0.99)
        hh = histogram_hazard(w)
        base = np.clip(np.cumsum(np.r_[0, push_steps_obs(w)[:-1]]) / (np.arange(T) + 500) + 1 / (np.arange(T) + 500), 1e-4, 0.99)
        actor[seed] = {n: {"bits_per_step": float(bits(p_, y)[200:].mean()), "bits_at_push": float(bits(p_, y)[200:][y[200:] > 0].mean()),
                           "bits_first_2000": float(bits(p_, y)[200:2000].mean())}
                       for n, p_ in (("base rate", base), ("online herald histogram", hh), ("pretrained hazard GRU", ph))}
        actor[seed]["n_pushes"] = int(y[200:].sum())
        par_err[seed] = {r: {"mass_abs_rel_first2000": float(np.mean(np.abs(v[0][:2000] / w["mass"] - 1))),
                             "mass_abs_rel_all": float(np.mean(np.abs(v[0] / w["mass"] - 1))),
                             "fric_abs_rel_first2000": float(np.mean(np.abs(v[1][:2000] / w["friction"] - 1))),
                             "fric_abs_rel_all": float(np.mean(np.abs(v[1] / w["friction"] - 1)))} for r, v in th.items()}
        print("seed", seed, "windows so far", len(windows), flush=True)
    n = len(windows); Hm = max(x["H"] for x in windows); tab = Table(n)
    state = np.stack([x["start"] for x in windows]); res = {}
    for r in ("nominal", "closed-form", "encoder", "oracle"):
        t1 = time.time()
        res[r] = tab.run(state, np.stack([x["th"][r][0] for x in windows]), np.stack([x["th"][r][1] for x in windows]), Hm)
        print(r, "rollout s", round(time.time() - t1), flush=True)
    rows = []
    for i, x in enumerate(windows):
        for r in ("nominal", "closed-form", "encoder", "oracle", "persistence"):
            for lab, tgt in x["tgt"].items():
                h = x["H"] if lab == "exit" else lab
                if r == "persistence":
                    got = x.get("persist", x["start"][x["box"], :2])
                else:
                    got = res[r][i, h - 1, x["box"]]
                rows.append(dict(seed=x["seed"], kind=x["kind"], nth=x["nth"], h=str(lab), row=r, hidden=x["hidden"],
                                 err=float(np.linalg.norm(got - tgt))))
    out = dict(k=k, rows=rows, mass_rows=mass_rows, actor=actor, par_err=par_err)
    (HERE / "exp3-v1.json").write_text(json.dumps(out))
    report(out)


def rmse(e):
    return float(np.sqrt(np.mean(np.square(e))) * 1000) if len(e) else float("nan")


def report(out):
    R = ("nominal", "closed-form", "encoder", "oracle", "persistence")
    rows = out["rows"]; seeds = range(500, 505)
    print("k =", out["k"])
    for kind, nth, h in (("push", 1, "10"), ("push", 1, "30"), ("push", 2, "30"), ("push", 3, "30"), ("push", None, "30"), ("occluder", 0, "exit")):
        print(f"\n{kind} nth={nth} H={h}: RMSE mm per seed | pooled (n per seed)")
        for r in R:
            sel = lambda s: [x["err"] for x in rows if x["seed"] == s and x["kind"] == kind and x["h"] == h and x["row"] == r and (nth is None or x["nth"] == nth)]
            cells = [rmse(sel(s)) for s in seeds]; pooled = rmse(sum((sel(s) for s in seeds), []))
            print(f"  {r:12}", " ".join(f"{c:6.1f}" for c in cells), f"| {pooled:6.1f}  n={[len(sel(s)) for s in seeds]}")
    print("\nvelocity jump at a push (mass), RMSE mm/s per seed | pooled, by push count of the box")
    for nth in (1, 2, 3):
        for r in ("nominal", "closed-form", "encoder", "oracle"):
            sel = lambda s: [x["err"] for x in out["mass_rows"] if x["seed"] == s and x["row"] == r and x["nth"] == nth]
            print(f"  nth={nth} {r:12}", " ".join(f"{rmse(sel(s)):6.0f}" for s in seeds), f"| {rmse(sum((sel(s) for s in seeds), [])):6.0f} n={[len(sel(s)) for s in seeds]}")
    print("\nactor: bits per step (after step 200) | at push steps | first 2000 steps")
    for n in ("base rate", "online herald histogram", "pretrained hazard GRU"):
        a = [out["actor"][s][n] for s in out["actor"]]
        print(f"  {n:26}", " ".join(f"{x['bits_per_step']:.4f}" for x in a), "|", " ".join(f"{x['bits_at_push']:.2f}" for x in a), "|", " ".join(f"{x['bits_first_2000']:.4f}" for x in a))
    print("  pushes", [out["actor"][s]["n_pushes"] for s in out["actor"]])
    print("\nparameter |rel err| mean over boxes: mass first2000 / all, friction first2000 / all")
    for r in ("nominal", "closed-form", "encoder"):
        a = [out["par_err"][s][r] for s in out["par_err"]]
        print(f"  {r:12}", " ".join(f"{x['mass_abs_rel_first2000']:.3f}/{x['mass_abs_rel_all']:.3f} {x['fric_abs_rel_first2000']:.3f}/{x['fric_abs_rel_all']:.3f} |" for x in a))


if __name__ == "__main__":
    if sys.argv[1] == "hazard":
        train_hazard()
    elif sys.argv[1] == "run":
        main()
    else:
        report(json.loads((HERE / "exp3-v1.json").read_text()))
