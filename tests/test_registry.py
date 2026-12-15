"""The record of kinds of channel, sensors and units: what each is good for, what was decided, and
when to look again (registry.py)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from basic_units import registry

ROOT = Path(__file__).parents[1]


def a_run(tmp_path, name, placed, kinds, gains=None):
    """A results.json as experiments/2026-12-14-select-by-utility.py writes it, one seed."""
    row = {
        "design": "gen0",
        "seed": 0,
        "selection": {
            "kinds": kinds,
            "placed": placed,
            "history": [{"step": 8000, "gains": gains or {}, "losses": {}, "decisions": []}],
        },
    }
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"world": "events", "rows": [row]}))
    return path


@pytest.fixture
def root(tmp_path):
    (tmp_path / "units").mkdir()
    (tmp_path / "kinds").mkdir()
    (tmp_path / "sensors").mkdir()
    watched = tmp_path / "lookup.py"
    watched.write_text("x = 1\n")
    unit = {
        "name": "lookup",
        "what": "a table",
        "strengths": ["exact on the ball"],
        "weaknesses": ["noisy lamps"],
        "retest_when": [
            {"code_changed": str(watched), "sha256": registry.digest(watched)},
            {"note": "a better symbolizer"},
        ],
    }
    (tmp_path / "units" / "lookup.yaml").write_text(yaml.safe_dump(unit))
    return tmp_path


def test_the_record_reads_back_what_was_written(root):
    rec = registry.load(root)
    assert rec["units"]["lookup"]["strengths"] == ["exact on the ball"]
    assert rec["kinds"] == {} and rec["sensors"] == {}


def test_nothing_is_inherited_before_the_first_generation(root):
    assert registry.start(root) == {}


def test_a_generation_passes_on_what_was_placed_on_most_groups_of_a_kind(root, tmp_path):
    kinds = {"cue_0": "flash", "cue_1": "flash", "effect_0": "flash", "jumps": "continuous"}
    runs = [
        a_run(
            tmp_path,
            "a",
            {"pairer": {"cue_0": "only", "cue_1": "only"}, "change": {"jumps": "only"}},
            kinds,
        ),
        a_run(
            tmp_path,
            "b",
            {"pairer": {"cue_0": "only", "effect_0": "only"}, "lookup": {"cue_1": "levels"}},
            kinds,
        ),
    ]
    registry.evolve(root, runs, generation=0, date="2026-12-14")
    rec = registry.load(root)
    flash = rec["kinds"]["flash"]
    assert flash["inherit"] == ["pairer/only"]  # 4 of 6 groups; lookup 1 of 6
    entry = flash["generations"][-1]
    assert entry["generation"] == 0 and entry["placed"]["pairer/only"] == [4, 6]
    assert "half" in entry["why"]
    assert (
        rec["kinds"]["continuous"]["inherit"] == []
    )  # change on jumps in 1 of 2 runs: not more than half
    # a sensor inherits what was placed on it in more than half of the runs (cue_0: 2 of 2)
    assert rec["sensors"]["cue_0"]["inherit"] == ["pairer/only"]
    assert rec["sensors"]["effect_0"]["inherit"] == []  # 1 of 2
    assert registry.start(root) == {"flash": ["pairer/only"], "cue_0": ["pairer/only"]}
    assert set(rec["sensors"]) == {"cue_0", "cue_1", "effect_0", "jumps"}
    assert rec["sensors"]["cue_0"]["kind"] == "flash"


def test_a_change_of_a_units_code_makes_it_due_for_a_retest(root):
    assert not [d for d in registry.due(root) if "changed" in d]
    (root / "lookup.py").write_text("x = 2\n")
    assert any("lookup" in d and "changed" in d for d in registry.due(root))


def test_notes_on_when_to_look_again_are_always_listed_for_review(root):
    assert any("a better symbolizer" in d for d in registry.due(root))


def test_the_repos_own_record_reads_and_names_every_unit():
    rec = registry.load(ROOT / "registry")
    assert {"lookup", "counts", "bank", "change", "pairer", "hazard"} <= set(rec["units"])
    for unit in rec["units"].values():
        assert unit["strengths"] and unit["weaknesses"] and unit["retest_when"]


# ---------------------------------------------------------------- queries


@pytest.fixture
def evolved(root, tmp_path):
    kinds = {"cue_0": "flash", "lamps": "flash", "jumps": "continuous"}
    first = [
        a_run(tmp_path, "a", {"pairer": {"cue_0": "only"}, "counts": {"lamps": "levels"}}, kinds),
        a_run(tmp_path, "b", {"pairer": {"cue_0": "only"}}, kinds),
    ]
    registry.evolve(root, first, generation=0, date="2026-12-14")
    second = [
        a_run(tmp_path, "c", {"counts": {"lamps": "levels"}, "change": {"jumps": "only"}}, kinds),
        a_run(tmp_path, "d", {"counts": {"lamps": "levels"}, "change": {"jumps": "only"}}, kinds),
    ]
    registry.evolve(root, second, generation=1, date="2026-12-15")
    return root


def test_a_kind_query_names_what_it_and_its_sensors_inherit(evolved):
    out = registry.kind(evolved, "flash")
    assert out["inherit"] == []  # counts on lamps: 2 of 4 groups, not more than half
    assert out["sensors"] == {"cue_0": [], "lamps": ["counts/levels"]}
    assert out["placed"]["counts/levels"] == [2, 4]  # the last generation's counts


def test_a_sensors_history_lists_every_generation_in_order(evolved):
    gens = registry.history(evolved, "cue_0")
    assert [g["generation"] for g in gens] == [0, 1]
    assert gens[0]["inherit"] == ["pairer/only"] and gens[1]["inherit"] == []


def test_find_searches_strengths_weaknesses_and_notes_case_blind(evolved):
    hits = registry.find(evolved, "NOISY")
    assert hits == [("lookup", "weaknesses", "noisy lamps")]
    assert ("lookup", "retest_when", "a better symbolizer") in registry.find(evolved, "symbolizer")


def test_changes_since_a_generation_name_what_was_gained_and_lost(evolved):
    changes = registry.since(evolved, 0)
    assert "sensor cue_0: lost pairer/only" in changes
    assert "sensor lamps: gained counts/levels" in changes
    assert "sensor jumps: gained change/only" in changes
    assert "kind continuous: gained change/only" in changes  # jumps is its only group: 2 of 2
    assert not [
        c for c in changes if c.startswith("kind flash")
    ]  # counts: 2 of 4, not more than half


def test_queries_answer_from_the_command_line(evolved, capsys):
    registry.main(["kind", "flash"], root=evolved)
    assert "lamps" in capsys.readouterr().out
    registry.main(["find", "noisy"], root=evolved)
    assert "lookup" in capsys.readouterr().out
    registry.main(["since", "0"], root=evolved)
    assert "lost pairer/only" in capsys.readouterr().out
