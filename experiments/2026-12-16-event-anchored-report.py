"""Tables for experiments/2026-12-16-event-anchored.py: per seed, row, window kind and horizon, RMSE (mm), mean
NLL (nats) and mean z^2; and paired differences with standard errors on the same origins.

    python experiments/2026-12-16-event-anchored-report.py 500 501 502
"""

import json
import sys

import numpy as np

ROWS = ("kf", "nominal", "closed", "actor", "true")


def kinds(key, v):
    kind = key.split("|")[0]
    if kind == "herald":
        return "herald+push" if v["push_in_window"] else "herald, none"
    return kind


def load(seed):
    out = {}
    for r in ROWS:
        try:
            out[r] = json.load(open(f"out/event-s{seed}-{r}.json"))
        except FileNotFoundError:
            pass
    return out


def table(seeds):
    for h in ("10", "30"):
        print(f"\n## H = {h}: RMSE mm / NLL nats / z2, per seed")
        for seed in seeds:
            d = load(seed)
            groups = {}
            for r, run in d.items():
                for key, v in run["origins"].items():
                    groups.setdefault(kinds(key, v[h]), {}).setdefault(r, []).append(v[h])
            for k in ("push", "herald+push", "herald, none", "entry", "rest"):
                if k not in groups:
                    continue
                cells = []
                for r in ROWS:
                    vs = groups[k].get(r)
                    if not vs:
                        cells.append(f"{r}: -")
                        continue
                    rm = np.sqrt(np.mean([x["err_mm"] ** 2 for x in vs]))
                    cells.append(
                        f"{r}: {rm:.1f} / {np.mean([x['nll'] for x in vs]):.2f} / {np.mean([x['z2'] for x in vs]):.2f}"
                    )
                n = len(next(iter(groups[k].values())))
                print(f"{seed} {k:13s} n={n:3d} | " + " | ".join(cells))


def paired(seeds, a, b, kind, h, metric):
    """mean of (a - b) over shared origins of `kind`, and its standard error, per seed."""
    res = []
    for seed in seeds:
        d = load(seed)
        if a not in d or b not in d:
            continue
        diffs = []
        for key, v in d[a]["origins"].items():
            if kinds(key, v[h]) != kind or key not in d[b]["origins"]:
                continue
            x, y = v[h][metric], d[b]["origins"][key][h][metric]
            if metric == "err_mm":
                x, y = x**2, y**2  # compare squared errors
            diffs.append(x - y)
        diffs = np.array(diffs)
        if len(diffs) > 1:
            res.append((seed, len(diffs), diffs.mean(), diffs.std(ddof=1) / np.sqrt(len(diffs))))
    return res


if __name__ == "__main__":
    seeds = [int(s) for s in sys.argv[1:]]
    table(seeds)
    print("\n## paired differences (a - b), mean and standard error; negative favours a")
    tests = [
        ("closed", "kf", "push", "30", "err_mm"),
        ("nominal", "kf", "push", "30", "err_mm"),
        ("true", "nominal", "push", "30", "err_mm"),
        ("closed", "nominal", "push", "30", "err_mm"),
        ("true", "nominal", "push", "10", "err_mm"),
        ("actor", "closed", "herald+push", "30", "nll"),
        ("actor", "closed", "herald, none", "30", "nll"),
        ("actor", "closed", "herald+push", "30", "err_mm"),
        ("actor", "closed", "rest", "30", "err_mm"),
        ("closed", "kf", "entry", "30", "err_mm"),
        ("closed", "kf", "push", "30", "nll"),
    ]
    for a, b, kind, h, m in tests:
        rows = paired(seeds, a, b, kind, h, m)
        txt = "; ".join(f"{s} n={n}: {mu:+.4g} ± {se:.2g}" for s, n, mu, se in rows)
        print(f"{a} - {b}, {kind}, H={h}, {'sq err (mm^2)' if m == 'err_mm' else m}: {txt}")
