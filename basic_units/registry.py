"""The record of kinds of channel, sensors and units: what each is good for, what was decided and
why, and when to look again.

    uv run python -m basic_units.registry review              # everything, at the start of planning
    uv run python -m basic_units.registry due                 # what is due for a look
    uv run python -m basic_units.registry kind <kind>         # e.g. flash: what it and its sensors get
    uv run python -m basic_units.registry history <sensor>    # every generation of one sensor
    uv run python -m basic_units.registry find <text>         # units whose notes mention it
    uv run python -m basic_units.registry since <gen>         # inheritance gained or lost since
    uv run python -m basic_units.registry evolve <gen> <results.json> ...
    uv run python -m basic_units.registry stamp               # after a due retest is done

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


def kind(root: str | Path, name: str) -> dict:
    """A kind of channel: what it inherits, what its sensors inherit, and the last generation's counts."""
    rec = load(root)
    entry = rec["kinds"].get(_file(name), {})
    last = (entry.get("generations") or [{}])[-1]
    sensors = {
        e.get("name", k): list(e.get("inherit") or [])
        for k, e in sorted(rec["sensors"].items())
        if e.get("kind") == name
    }
    return {"inherit": list(entry.get("inherit") or []), "sensors": sensors,
            "placed": last.get("placed", {}), "why": last.get("why")}  # fmt: skip


def history(root: str | Path, sensor: str) -> list[dict]:
    """A sensor's generations, oldest first: what was placed on it, what it inherited, and why."""
    entry = load(root)["sensors"].get(_file(sensor), {})
    return sorted(entry.get("generations") or [], key=lambda g: g["generation"])


def _texts(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [t for v in value.values() for t in _texts(v)]
    if isinstance(value, list):
        return [t for v in value for t in _texts(v)]
    return []


def find(root: str | Path, text: str) -> list[tuple[str, str, str]]:
    """(unit, field, line) for every line of a unit's what, suits, strengths, weaknesses or
    retest_when notes that contains `text`, case ignored."""
    out = []
    for name, entry in sorted(load(root)["units"].items()):
        for field in ("what", "suits", "strengths", "weaknesses", "retest_when"):
            for line in _texts(entry.get(field)):
                if text.lower() in line.lower() and not line.startswith(("basic_units/", "/")):
                    out.append((name, field, line))
    return out


def since(root: str | Path, generation: int) -> list[str]:
    """What kinds and sensors gained or lost in their inheritance after `generation`."""
    rec = load(root)
    out = []
    for part, label in (("kinds", "kind"), ("sensors", "sensor")):
        for key, entry in sorted(rec[part].items()):
            then = [g for g in entry.get("generations") or [] if g["generation"] == generation]
            before = set(then[-1].get("inherit") or []) if then else set()
            now = set(entry.get("inherit") or [])
            name = entry.get("name", key)
            out += [f"{label} {name}: gained {u}" for u in sorted(now - before)]
            out += [f"{label} {name}: lost {u}" for u in sorted(before - now)]
    return out


def main(argv: list[str], root: str | Path = ROOT) -> None:
    commands = ("review", "evolve", "stamp", "due", "kind", "history", "find", "since")
    if not argv or argv[0] not in commands:
        sys.exit(__doc__)
    cmd, args = argv[0], argv[1:]
    if cmd == "review":
        rec = load(root)
        for name, entry in sorted(rec["kinds"].items()):
            last = (entry.get("generations") or [{}])[-1]
            print(f"kind {entry.get('name', name)}: inherit {entry.get('inherit')}")
            print(f"  why (generation {last.get('generation')}): {last.get('why')}")
        for name, entry in sorted(rec["sensors"].items()):
            print(
                f"sensor {entry.get('name', name)} ({entry.get('kind')}): inherit {entry.get('inherit')}"
            )
        print("due:")
        for line in due(root):
            print(f"  {line}")
    elif cmd == "due":
        print("\n".join(due(root)))
    elif cmd == "kind":
        out = kind(root, " ".join(args))
        print(f"inherit {out['inherit']}  ({out['why']})")
        for sensor, inherit in out["sensors"].items():
            print(f"  sensor {sensor}: inherit {inherit}")
        for unit, (count, total) in out["placed"].items():
            print(f"  placed {unit}: {count} of {total} groups")
    elif cmd == "history":
        for g in history(root, args[0]):
            print(f"generation {g['generation']} ({g['date']}): placed {g['placed']}")
            print(f"  inherit {g.get('inherit')}: {g.get('why')}")
    elif cmd == "find":
        for unit, field, line in find(root, " ".join(args)):
            print(f"{unit} {field}: {line}")
    elif cmd == "since":
        print("\n".join(since(root, int(args[0]))) or "no change")
    elif cmd == "evolve":
        from datetime import date

        print(evolve(root, args[1:], int(args[0]), date.today().isoformat()))
    else:
        stamp(root)


if __name__ == "__main__":
    main(sys.argv[1:])
