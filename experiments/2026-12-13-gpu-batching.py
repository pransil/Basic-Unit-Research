"""Does batching suit this kind of sequence learning, and when does the GPU pay?

    uv run python experiments/2026-12-13-gpu-batching.py speed     (on a quiet machine)
    uv run python experiments/2026-12-13-gpu-batching.py learning

A batch here is B worlds lived through at the same time. All share one set of slow weights, and each
keeps its own state. Time itself stays in order, so nothing looks ahead. Results and conclusions:
experiments/2026-12-13-gpu-batching.md.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import torch

from basic_units import eval as ev
from basic_units.units.precision import Precision
from basic_units.units.slow import LeakyCell
from basic_units.utils.config import load_config
from basic_units.utils.repro import seed_everything
from basic_units.utils.runs import new_run_dir
from basic_units.world.generator import generate

CFG = load_config("configs/plus_p.yaml")
N_OBS = 27


class BatchedSlow:
    """The slow unit of plus_p for B streams: same cell, loss, window and optimiser. One update per
    step, on the mean over the streams."""

    def __init__(self, batch: int, hidden: int, lr: float, device: str = "cpu", learns=True):
        s, p = CFG["slow"], CFG["precision"]
        self.cell = LeakyCell(N_OBS, hidden, s["dt"], s["tau_init"], s["learn_tau"]).to(device)
        self.readout = torch.nn.Linear(hidden, N_OBS).to(device)
        self.params = [*self.cell.parameters(), *self.readout.parameters()]
        self.adam = torch.optim.Adam(self.params, lr=lr)
        self.precision = Precision(N_OBS, p["lr"], p["prior"], p["power"])
        self.precision.log_var = torch.zeros(N_OBS, requires_grad=True, device=device)
        self.precision._optimiser = torch.optim.Adam([self.precision.log_var], lr=p["lr"])
        self.x = torch.zeros(batch, hidden, device=device)
        self.mean, self.var = torch.zeros(N_OBS, device=device), torch.ones(N_OBS, device=device)
        self.window, self.past, self.learns = s["window"], [], learns

    def advance(self, x, o):
        c = self.cell
        return x + c.dt / c.tau() * (-x + torch.tanh(x) @ c.W.T + o @ c.U.T + c.b)

    def step(self, obs: torch.Tensor) -> torch.Tensor:
        if self.learns and self.past:
            x = self.past[0][0]
            for _, seen in self.past:
                x = self.advance(x, seen)
            error = self.readout(torch.tanh(x)) - obs
            loss = (self.precision.weights() * error**2).mean()
            self.adam.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            self.adam.step()
            self.precision.learn(error)
        with torch.no_grad():
            if self.learns:  # as Whitener, averaged over the streams
                away = obs - self.mean
                self.var += 0.002 * ((away**2).mean(0) - self.var)
                self.mean += 0.002 * away.mean(0)
            seen = obs / (self.var.sqrt() + 0.05)
            self.past = [*self.past, (self.x, seen)][-self.window :]
            self.x = self.advance(self.x, seen)
            return self.readout(torch.tanh(self.x))


# ---------------------------------------------------------------- speed


def speed() -> list[dict]:
    rows = []
    for device, threads in (("cpu", 1), ("cpu", 8), ("mps", 1)):
        torch.set_num_threads(threads)
        for hidden in (128, 512, 2048, 4096):
            for batch in (1, 32, 256):
                seed_everything(0)
                model = BatchedSlow(batch, hidden, 1e-4, device)
                obs = torch.randn(batch, N_OBS, device=device)
                for _ in range(12):  # fill the window and warm up
                    model.step(obs)
                wait = torch.mps.synchronize if device == "mps" else (lambda: None)
                wait()
                began, steps = time.perf_counter(), 0
                while time.perf_counter() - began < 3 or steps < 5:
                    model.step(obs)
                    steps += 1
                    if steps % 5 == 0:
                        wait()
                wait()
                ms = 1000 * (time.perf_counter() - began) / steps
                rows.append(
                    {"device": device, "threads": threads, "hidden": hidden, "batch": batch}
                    | {"ms_per_update": ms, "stream_steps_per_s": 1000 * batch / ms}
                )
                print(rows[-1], flush=True)
    return rows


# ---------------------------------------------------------------- learning


def lived(job: tuple[int, int, float, int]) -> dict:
    """Train on `batch` worlds for `updates` steps each, then score the frozen unit on a new world."""
    batch, updates, lr, seed = job
    torch.set_num_threads(1)
    world = CFG["world"] | {"steps": updates}
    streams = [generate(world, 1000 * (seed + 1) + i).obs for i in range(batch)]
    obs = torch.tensor(np.stack(streams, axis=1))
    seed_everything(seed)
    model = BatchedSlow(batch, CFG["slow"]["hidden"], lr)
    for o in obs:
        model.step(o)
    test = generate(CFG["world"] | {"steps": 20000}, 500 + seed)
    model.learns, model.past, model.x = False, [], torch.zeros(1, model.x.shape[1])
    out = np.stack([model.step(o[None])[0].numpy() for o in torch.tensor(test.obs)])
    scores = ev.summary(out, test)
    keep = ["skill/retina", "skill/lamps", "motif/blink", "motif/kick", "motif/pulse"]
    return {"batch": batch, "updates": updates, "lr": lr, "seed": seed} | {
        k: scores[k] for k in keep
    }


def learning() -> list[dict]:
    same_experience = [
        (b, 48000 // b, lr, s)
        for b in (1, 8, 64)
        for lr in (0.0005, 0.0015, 0.005)
        for s in range(3)
    ]
    same_updates = [(b, 48000, 0.0005, s) for b in (8, 64) for s in range(3)]
    with ProcessPoolExecutor(10, mp_context=get_context("spawn")) as pool:
        return list(pool.map(lived, [*same_updates, *same_experience]))


if __name__ == "__main__":
    what = sys.argv[1]
    rows = {"speed": speed, "learning": learning}[what]()
    out = new_run_dir(f"batching-{what}", 0)
    (out / "results.json").write_text(json.dumps(rows, indent=1) + "\n")
    if what == "learning":
        groups: dict = {}
        for r in rows:
            groups.setdefault((r["batch"], r["updates"], r["lr"]), []).append(r)
        for key, rs in groups.items():
            names = [k for k in rs[0] if "/" in k]
            print(key, {k: round(float(np.mean([r[k] for r in rs])), 3) for k in names})
    print(out)
