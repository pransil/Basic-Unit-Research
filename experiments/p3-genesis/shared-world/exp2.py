"""P3 experiment 2 on the shared table world (v0 world, score v2 conventions in mm).

Rows: Genesis rolled from the same start state with (oracle) true theta, (nominal) the middle of the ranges,
(simple) friction from measured deceleration while sliding + mass from push velocity jumps, running per box,
(P3) the pretrained object encoder's theta; plus persistence (last seen position).
Windows (second half, t0 >= 10,000, seeds 500-504):
  push      start at a push step p (the jump is in obs[p]); targets true position at p+10, p+30;
            no other push in (p, p+30]; pushed box seen at p
  jump      predict the velocity jump of a push from obs[p-1], given that box b is struck (mass only)
  occluder  (t0 >= 1,000: crossings are rare) box seen at a-1, hidden a..e-1, seen at e (e - a + 1 <= 150), no push in between: position at e
Start state of every box: its observation at t0 if seen, else its true state (same for every row).

    python exp2.py train   # encoder on pre/*.npz
    python exp2.py eval    # windows on streams 500-504
"""
import glob, json, sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn

HERE = Path(__file__).parent
import os
STREAMS = Path(os.environ.get("STREAMS", "/mnt/project-files/architecture-reviews/world/streams"))
SUBSTEPS = int(os.environ.get("SUBSTEPS", 10))
OCC_FROM = int(os.environ.get("OCC_FROM", 10000))
TAG = os.environ.get("TAG", "v1")
G, DT, IMP = 9.81, 0.01, 0.15
NOM_M, NOM_F = float(np.sqrt(0.12 * 0.3)), float(np.sqrt(0.05 * 0.3))
LM, LF = (np.log(0.12) + np.log(0.3)) / 2, (np.log(0.05) + np.log(0.3)) / 2  # target centring
SM, SF = (np.log(0.3) - np.log(0.12)) / 3.46, (np.log(0.3) - np.log(0.05)) / 3.46
torch.manual_seed(0)


def box_inputs(w):
    """(B, T, 10) per box: pos*2, vel, seen, pusher-rel*2, pusher seen, lamps(3)."""
    obs = w["obs"]; T = len(obs); nb = len(w["mass"])
    out = np.zeros((nb, T, 11), np.float32)
    pus = obs[:, 12:14]; pseen = ~np.isnan(pus[:, 0])
    for b in range(nb):
        o = obs[:, 4 * b:4 * b + 4]; seen = ~np.isnan(o[:, 0])
        o = np.nan_to_num(o)
        out[b, :, 0:2] = o[:, :2] * 2; out[b, :, 2:4] = o[:, 2:]; out[b, :, 4] = seen
        rel = np.nan_to_num(pus) - o[:, :2]
        both = seen & pseen
        out[b, :, 5:7] = np.where(both[:, None], rel * 2, 0); out[b, :, 7] = both
        out[b, :, 8:11] = obs[:, 14:17]
    return out


class Enc(nn.Module):
    def __init__(self, hid=64):
        super().__init__()
        self.gru = nn.GRU(11, hid, batch_first=True)
        self.head = nn.Linear(hid, 4)  # mean and log-variance of (z_m, z_f)

    def forward(self, x):
        z, _ = self.gru(x)
        o = self.head(z)
        return o[..., :2], o[..., 2:].clamp(-6, 3)


def train(updates=800):
    torch.set_num_threads(4)
    files = sorted(glob.glob(str(HERE / os.environ.get("PRE", "pre") / "*.npz")))
    X, Y = [], []
    for f in files:
        w = np.load(f)
        X.append(box_inputs(w))
        Y.append(np.stack([(np.log(w["mass"]) - LM) / SM, (np.log(w["friction"]) - LF) / SF], 1))
    T = min(x.shape[1] for x in X)
    X = torch.from_numpy(np.concatenate([x[:, :T] for x in X])); Y = torch.from_numpy(np.concatenate(Y).astype(np.float32))
    print("boxes", X.shape, flush=True)
    model = Enc(); opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, updates)
    g = torch.Generator().manual_seed(0); t0 = time.time()
    for u in range(updates):
        i = torch.randint(len(X), (32,), generator=g)
        L = int(torch.randint(500, T + 1, (1,), generator=g))
        mu, lv = model(X[i, :L])
        y = Y[i, None, :].expand(-1, L, -1)
        loss = (0.5 * (lv + (mu - y) ** 2 / lv.exp())).mean()  # Gaussian NLL: anchored belief with variance
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step()
        if u % 100 == 0:
            print(u, round(loss.item(), 4), round(time.time() - t0), flush=True)
    torch.save(model.state_dict(), HERE / f"enc-{TAG}.pt")
    print("train s", round(time.time() - t0))


# ---------------------------------------------------------------- the simple alternative
def simple_params(w):
    """Running per-box estimates (T, B) from observations only: friction = mean deceleration / g over
    sliding steps; mass = IMP / mean speed jump over detected pushes (speed rises by > 0.3 m/s)."""
    obs = w["obs"]; T = len(obs); nb = len(w["mass"])
    m = np.full((T, nb), NOM_M); f = np.full((T, nb), NOM_F)
    for b in range(nb):
        o = obs[:, 4 * b:4 * b + 4]
        sp = np.linalg.norm(o[:, 2:], axis=1)
        prev, cur = sp[:-1], sp[1:]
        ok = ~np.isnan(prev) & ~np.isnan(cur)
        inner = np.nan_to_num(np.abs(o[1:, :2]).max(1), nan=1) < 0.4
        jump = ok & (cur - prev > 0.3)
        slide = ok & (prev > 0.15) & (cur > 0.05) & ~jump & inner
        dec = np.where(slide, (prev - cur) / DT, 0.0)
        n_s, s_s = np.cumsum(slide), np.cumsum(dec)
        dv = np.where(jump, np.linalg.norm(np.nan_to_num(o[1:, 2:] - o[:-1, 2:]), axis=1), 0.0)
        n_j, s_j = np.cumsum(jump), np.cumsum(dv)
        # value known after step t+1 is used from t+1 on
        fe = np.where(n_s >= 20, np.clip(s_s / np.maximum(n_s, 1) / G, 0.01, 1.0), NOM_F)
        me = np.where(n_j >= 1, np.clip(IMP / np.maximum(s_j / np.maximum(n_j, 1), 1e-3), 0.05, 1.0), NOM_M)
        f[1:, b], m[1:, b] = fe, me
    return m, f


def p3_params(w, model):
    with torch.no_grad():
        mu, lv = model(torch.from_numpy(box_inputs(w)))
    mu = mu.numpy()
    m = np.exp(mu[..., 0] * SM + LM).T; f = np.exp(mu[..., 1] * SF + LF).T
    return m, f, lv.numpy()


# ---------------------------------------------------------------- rollouts
class Table:
    def __init__(self, n):
        import genesis as gs
        gs.init(backend=gs.cpu, logging_level="error")
        self.scene = gs.Scene(sim_options=gs.options.SimOptions(dt=DT, substeps=SUBSTEPS),
                              rigid_options=gs.options.RigidOptions(batch_links_info=True, batch_dofs_info=True),
                              show_viewer=False)
        plane = self.scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=0.01))
        H = 0.5
        for x, y, sx, sy in [(H, 0, 0.02, H), (-H, 0, 0.02, H), (0, H, H, 0.02), (0, -H, H, 0.02)]:
            self.scene.add_entity(gs.morphs.Box(pos=(x, y, 0.05), size=(2 * sx, 2 * sy, 0.1), fixed=True))
        self.boxes = [self.scene.add_entity(gs.morphs.Box(pos=(0.0, -0.3 + 0.3 * i, 0.03), size=(0.06,) * 3),
                                            material=gs.materials.Rigid(friction=1.0)) for i in range(3)]
        self.scene.build(n_envs=n); self.n = n

    def run(self, state, mass, fric, H):
        """state (n, 3, 4), mass/fric (n, 3) -> positions (n, H, 3, 2)"""
        n = self.n; self.scene.reset()
        out = np.zeros((n, H, 3, 2))
        for i, b in enumerate(self.boxes):
            b.set_friction_ratio(torch.tensor(fric[:, i], dtype=torch.float32)[:, None], links_idx_local=[0])
            b.set_links_mass(torch.tensor(mass[:, i], dtype=torch.float32)[:, None], links_idx_local=[0])
            p = torch.zeros(n, 3); p[:, :2] = torch.tensor(state[:, i, :2], dtype=torch.float32); p[:, 2] = 0.03
            b.set_pos(p); q = torch.zeros(n, 4); q[:, 0] = 1; b.set_quat(q)
            v = torch.zeros(n, 6); v[:, :2] = torch.tensor(state[:, i, 2:], dtype=torch.float32)
            b.set_dofs_velocity(v)
        for h in range(H):
            self.scene.step()
            for i, b in enumerate(self.boxes):
                out[:, h, i] = b.get_pos().numpy()[:, :2]
        return out


def evaluate():
    torch.set_num_threads(4)
    model = Enc(); model.load_state_dict(torch.load(HERE / f"enc-{TAG}.pt"))
    windows, perseed = [], {}
    for seed in range(500, 505):
        w = np.load(STREAMS / f"s{seed}.npz")
        T = len(w["obs"]); tb = w["true_box"]; obs = w["obs"]
        start = np.where(np.isnan(obs[:, :12].reshape(T, 3, 4)), tb, obs[:, :12].reshape(T, 3, 4))
        params = {"oracle": (np.tile(w["mass"], (T, 1)), np.tile(w["friction"], (T, 1))),
                  "nominal": (np.full((T, 3), NOM_M), np.full((T, 3), NOM_F)),
                  "simple": simple_params(w)}
        pm, pf, lv = p3_params(w, model); params["P3"] = (pm, pf)
        perseed[seed] = {"param_err": {k: [float(np.mean(np.abs(np.log(v[0][10000:] / w["mass"])))),
                                           float(np.mean(np.abs(np.log(v[1][10000:] / w["friction"]))))]
                                       for k, v in params.items()},
                         "mass": w["mass"].tolist(), "friction": w["friction"].tolist()}
        zt = np.stack([(np.log(w["mass"]) - LM) / SM, (np.log(w["friction"]) - LF) / SF], 1)  # (3, 2)
        zm = np.stack([(np.log(pm) - LM) / SM, (np.log(pf) - LF) / SF], -1).transpose(1, 0, 2)  # (3, T, 2)
        zs = np.abs(zm - zt[:, None]) / np.exp(lv / 2)
        perseed[seed]["p3_within_1sd"] = [float((zs[:, 10000:, j] < 1).mean()) for j in range(2)]
        perseed[seed]["p3_sd_logm_logf"] = [float(np.mean(np.exp(lv[:, 10000:, 0] / 2)) * SM), float(np.mean(np.exp(lv[:, 10000:, 1] / 2)) * SF)]
        pt, pb = w["push_t"], w["push_box"]
        pushed = np.zeros(T + 40, bool); pushed[pt] = True
        last_seen = np.full((T, 3, 2), np.nan)
        for b in range(3):
            o = obs[:, 4 * b:4 * b + 2]; idx = np.where(~np.isnan(o[:, 0]), np.arange(T), 0)
            idx = np.maximum.accumulate(idx); last_seen[:, b] = o[idx]
        jump = {k: [] for k in params}
        for p, b in zip(pt, pb):
            if p < 10000 or p + 31 >= T:
                continue
            if np.isnan(obs[p, 4 * b]) or pushed[p + 1:p + 31].any():
                continue
            windows.append(dict(seed=seed, kind="push", t0=int(p), box=int(b), H=30, start=start[p],
                                params={k: (v[0][p], v[1][p]) for k, v in params.items()},
                                target={10: tb[p + 10, b, :2], 30: tb[p + 30, b, :2]},
                                persist=last_seen[p, b]))
            if not np.isnan(obs[p - 1, 4 * b + 2]):
                d = w["push_dv"][list(pt).index(p)]; d = d / np.linalg.norm(d)
                for k, v in params.items():
                    pred = obs[p - 1, 4 * b + 2:4 * b + 4] + IMP / v[0][p - 1, b] * d
                    jump[k].append(float(np.linalg.norm(pred - tb[p, b, 2:])))
        perseed[seed]["jump_mm_s"] = {k: float(np.sqrt(np.mean(np.square(v))) * 1000) for k, v in jump.items()}
        perseed[seed]["jump_n"] = len(jump["oracle"])
        for b in range(3):
            hid = np.isnan(obs[:, 4 * b])
            a = OCC_FROM
            while a < T - 1:
                if hid[a] and not hid[a - 1]:
                    e = a
                    while e < T and hid[e]:
                        e += 1
                    if e < T and e - a + 1 <= 150 and not pushed[a:e + 1].any():
                        windows.append(dict(seed=seed, kind="occluder", t0=a - 1, box=b, H=e - a + 1,
                                            start=start[a - 1],
                                            params={k: (v[0][a - 1], v[1][a - 1]) for k, v in params.items()},
                                            target={"exit": tb[e, b, :2]}, persist=last_seen[a - 1, b],
                                            moving=bool(np.linalg.norm(start[a - 1, b, 2:]) > 0.05)))
                    a = e
                a += 1
    print("windows", len(windows), flush=True)
    n = len(windows); Hm = max(x["H"] for x in windows)
    table = Table(n)
    state = np.stack([x["start"] for x in windows])
    res = {}
    for k in ("oracle", "nominal", "simple", "P3"):
        mass = np.stack([x["params"][k][0] for x in windows]); fric = np.stack([x["params"][k][1] for x in windows])
        t1 = time.time(); traj = table.run(state, mass, fric, Hm); print(k, "rollout s", round(time.time() - t1), flush=True)
        res[k] = traj
    rows = []
    for i, x in enumerate(windows):
        for k in ("oracle", "nominal", "simple", "P3", "persistence"):
            for lab, tgt in x["target"].items():
                h = lab if lab != "exit" else x["H"]
                got = x["persist"] if k == "persistence" else res[k][i, h - 1, x["box"]]
                rows.append(dict(seed=x["seed"], kind=x["kind"], h=str(lab), row=k, moving=x.get("moving", True),
                                 err=float(np.linalg.norm(got - tgt))))
    out = {"perseed": perseed, "rows": rows}
    (HERE / f"exp2-{TAG}.json").write_text(json.dumps(out))
    summarize(out)


def summarize(out):
    rows = out["rows"]
    for kind, h, mov in (("push", "10", None), ("push", "30", None), ("occluder", "exit", None), ("occluder", "exit", True)):
        print(f"\n{kind} H={h}{' moving' if mov else ''}: RMSE mm per seed (n), mean of seeds")
        for k in ("oracle", "nominal", "simple", "P3", "persistence"):
            cells, ns = [], []
            for s in range(500, 505):
                e = [r["err"] for r in rows if r["seed"] == s and r["kind"] == kind and r["h"] == h and r["row"] == k
                     and (mov is None or r["moving"] == mov)]
                cells.append(np.sqrt(np.mean(np.square(e))) * 1000 if e else np.nan); ns.append(len(e))
            print(f"  {k:12}", " ".join(f"{c:7.1f}" for c in cells), f"| mean {np.nanmean(cells):7.1f}  n={ns}")
    print("\nvelocity jump at a push, RMSE mm/s per seed (n):")
    for k in ("oracle", "nominal", "simple", "P3"):
        print(f"  {k:12}", " ".join(f"{out['perseed'][s]['jump_mm_s'][k]:7.1f}" for s in sorted(out["perseed"], key=int)),
              [out["perseed"][s]["jump_n"] for s in sorted(out["perseed"], key=int)])
    print("\nP3 share within 1 sd (mass, friction); mean sd of log m, log f:", [out["perseed"][s].get("p3_within_1sd") for s in sorted(out["perseed"], key=int)], [out["perseed"][s].get("p3_sd_logm_logf") for s in sorted(out["perseed"], key=int)])
    print("\nmean |log error| of (mass, friction), second half:")
    for k in ("nominal", "simple", "P3"):
        print(f"  {k:12}", [[round(v, 3) for v in out["perseed"][s]["param_err"][k]] for s in sorted(out["perseed"], key=int)])


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 800)
    elif sys.argv[1] == "eval":
        evaluate()
    else:
        summarize(json.loads((HERE / f"exp2-{TAG}.json").read_text()))
