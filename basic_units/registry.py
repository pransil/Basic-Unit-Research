"""The record of kinds of channel, sensors and units: what each is good for, what was decided and
why, and when to look again.

    uv run python -m basic_units.registry review              # what is due for a look
    uv run python -m basic_units.registry evolve <gen> <results.json> ...

The record is YAML under `registry/` (one file per entry, so a diff shows what a generation changed):

- `units/<unit>.yaml`: what the unit is, its strengths and weaknesses with the evidence for them, and
  `retest_when`: `{code_changed: <path>, sha256: ...}` (due when the file changes) or `{note: ...}`
  (a condition a person or a planning session must judge; always listed by `review`).
- `kinds/<kind>.yaml`: a kind of channel (flash, level, continuous, "... array"), what its groups
  `inherit` at birth (`selection.Selector(start=...)`), and one entry per generation: how often each
  unit was placed on groups of that kind, and why the inheritance was set as it was.
- `sensors/<group>.yaml`: a group of channels, the kind the selector found and what was placed on it.

Evolution is a rule, not a hand choice. A sensor inherits a unit (with its variant) when the selector
placed it on that sensor in more than half of the generation's runs: the sensor and its unit evolve
as a pair. A kind inherits a unit when it was placed on more than half of that kind's groups over the
runs; that is the start for a sensor the record has never seen. A sensor's own line comes first.
Inheritance is only a start: every trial still tests what is placed, and drops it when it no longer
pays.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import yaml

PARTS = ("units", "kinds", "sensors")
ROOT = Path(__file__).parents[1] / "registry"


def digest(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(root: str | Path = ROOT) -> dict[str, dict[str, dict]]:
    """{units, kinds, sensors}: name -> entry, from `<root>/<part>/<name>.yaml`."""
    root = Path(root)
    out = {}
    for part in PARTS:
        files = sorted((root / part).glob("*.yaml")) if (root / part).is_dir() else []
        out[part] = {f.stem: yaml.safe_load(f.read_text()) or {} for f in files}
    return out


def _write(root: Path, part: str, name: str, entry: dict) -> None:
    (root / part).mkdir(parents=True, exist_ok=True)
    (root / part / f"{_file(name)}.yaml").write_text(
        yaml.safe_dump(entry, sort_keys=False, allow_unicode=True)
    )


def _file(name: str) -> str:
    return name.replace(" ", "_").replace("/", "_")


def start(root: str | Path = ROOT) -> dict[str, list[str]]:
    """Sensor or kind -> the "unit/variant"s it is born with: `Selector(start=...)`. A sensor with a
    line of its own inherits that; a sensor the record has no line for inherits by its kind."""
    rec = load(root)
    out = {
        e.get("name", k): list(e["inherit"]) for k, e in rec["kinds"].items() if e.get("inherit")
    }
    for k, e in rec["sensors"].items():
        if e.get("inherit"):
            out[e.get("name", k)] = list(e["inherit"])
    return out


def _rows(paths: list[str | Path]) -> list[dict]:
    rows = []
    for p in paths:
        data = json.loads(Path(p).read_text())
        rows += [r for r in data["rows"] if r.get("selection")]
    return rows


def evolve(root: str | Path, runs: list[str | Path], generation: int, date: str) -> dict:
    """Count what each run's selector placed, per kind of group; set what each kind inherits (more
    than half of its groups); record the sensors. Returns {kind: inherit}."""
    root = Path(root)
    groups: dict[str, int] = defaultdict(int)  # kind -> groups seen over all runs
    placed: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    sensors: dict[str, dict] = {}
    for row in _rows(runs):
        sel = row["selection"]
        for g, kind in sel["kinds"].items():
            groups[kind] += 1
            sensors.setdefault(g, {"name": g, "kind": kind, "placed": defaultdict(int), "runs": 0})
            sensors[g]["runs"] += 1
        for unit, on in sel["placed"].items():
            for g, variant in on.items():
                kind = sel["kinds"].get(g)
                if kind is None:
                    continue
                placed[kind][f"{unit}/{variant}"] += 1
                sensors[g]["placed"][f"{unit}/{variant}"] += 1
    n_runs = len(_rows(runs))
    old = load(root)["kinds"]
    result = {}
    for kind, n in sorted(groups.items()):
        counts = placed.get(kind, {})
        inherit = sorted(u for u, c in counts.items() if c > n / 2)
        entry = old.get(_file(kind), {"name": kind, "inherit": [], "generations": []})
        entry["name"] = kind
        entry["inherit"] = list(inherit)
        entry.setdefault("generations", []).append(
            {
                "generation": generation,
                "date": date,
                "runs": n_runs,
                "from": [Path(r).parent.name for r in runs],
                "groups": n,
                "placed": {u: [c, n] for u, c in sorted(counts.items(), key=lambda x: -x[1])},
                "inherit": inherit,
                "why": (
                    f"inherit what the selector placed on more than half of the {n} groups of kind "
                    f"'{kind}' over {n_runs} runs: "
                    + (", ".join(f"{u} ({counts[u]} of {n})" for u in inherit) or "nothing did")
                    + ". Inheritance is a start only: every trial still tests and may drop it."
                ),
            }
        )
        _write(root, "kinds", kind, entry)
        result[kind] = inherit
    for g, s in sensors.items():
        entry = load(root)["sensors"].get(_file(g), {"name": g, "generations": []})
        n = s["runs"]
        inherit = sorted(u for u, c in s["placed"].items() if c > n / 2)
        entry["name"], entry["kind"], entry["inherit"] = g, s["kind"], list(inherit)
        entry.setdefault("generations", []).append(
            {
                "generation": generation,
                "date": date,
                "runs": n,
                "placed": {u: [c, n] for u, c in sorted(s["placed"].items())},
                "inherit": inherit,
                "why": (
                    f"inherit what the selector placed on this sensor in more than half of the {n} "
                    "runs: "
                    + (", ".join(f"{u} ({s['placed'][u]} of {n})" for u in inherit) or "nothing")
                    + ". A sensor's own line comes before its kind's."
                ),
            }
        )
        _write(root, "sensors", g, entry)
    return result


def due(root: str | Path = ROOT) -> list[str]:
    """What the record says to look at again: units whose watched code changed since their entry was
    written, and every note on when to retest (a person judges those). Paths are relative to the
    repo (the parent of `root`) unless absolute."""
    root = Path(root)
    out = []
    for kind, entries in load(root).items():
        for name, entry in entries.items():
            for cond in entry.get("retest_when") or []:
                if "code_changed" in cond:
                    path = Path(cond["code_changed"])
                    path = path if path.is_absolute() else root.parent / path
                    if not path.exists():
                        out.append(f"{kind}/{name}: changed: {cond['code_changed']} is gone")
                    elif digest(path) != cond.get("sha256"):
                        out.append(f"{kind}/{name}: changed: {cond['code_changed']}")
                elif "note" in cond:
                    out.append(f"{kind}/{name}: note: {cond['note']}")
    return out


def stamp(root: str | Path = ROOT) -> None:
    """Record the current sha256 of every watched file: after the retest it asked for is done."""
    root = Path(root)
    for name, entry in load(root)["units"].items():
        for cond in entry.get("retest_when") or []:
            if "code_changed" in cond:
                path = Path(cond["code_changed"])
                cond["sha256"] = digest(path if path.is_absolute() else root.parent / path)
        _write(root, "units", name, entry)


def main(argv: list[str]) -> None:
    if not argv or argv[0] not in ("review", "evolve", "stamp"):
        sys.exit(__doc__)
    if argv[0] == "review":
        rec = load()
        for kind, entry in sorted(rec["kinds"].items()):
            last = (entry.get("generations") or [{}])[-1]
            print(f"kind {entry.get('name', kind)}: inherit {entry.get('inherit')}")
            print(f"  why (generation {last.get('generation')}): {last.get('why')}")
        for name, entry in sorted(rec["sensors"].items()):
            print(
                f"sensor {entry.get('name', name)} ({entry.get('kind')}): inherit {entry.get('inherit')}"
            )
        print("due:")
        for line in due():
            print(f"  {line}")
    elif argv[0] == "evolve":
        from datetime import date

        print(evolve(ROOT, argv[2:], int(argv[1]), date.today().isoformat()))
    else:
        stamp()


if __name__ == "__main__":
    main(sys.argv[1:])
