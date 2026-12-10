from pathlib import Path
from typing import Any

import pytest
import yaml

from alibi.scenarios.loader import (
    ScenarioError,
    check_scenario,
    discoverable_clues,
    library_fingerprint,
    load_library,
    load_scenario,
)
from alibi.scenarios.schema import Scenario

FIXTURE = Path(__file__).parent / "fixtures" / "scenario_minimal.yaml"


def problems(data: dict[str, Any]) -> list[str]:
    return check_scenario(Scenario.model_validate(data))


def write(directory: Path, name: str, data: dict[str, Any]) -> Path:
    path = directory / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_fixture_is_playable(scenario: Scenario) -> None:
    assert check_scenario(scenario) == []
    assert discoverable_clues(scenario) == {"clue_body", "clue_receipt", "clue_glass"}
    assert load_scenario(FIXTURE).id == "test-case"


@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        (lambda d: d["truth"].update(culprit="zoe"), "culprit zoe is not a suspect"),
        (lambda d: d["timeline"][0].update(known_by=["zoe"]), "unknown id zoe"),
        (lambda d: d["confession"].update(culprit_requires=["clue_x"]), "unknown id clue_x"),
        (lambda d: d["suspects"][0]["lies"][0].update(breaks_on=["clue_x"]), "unknown id clue_x"),
        (lambda d: d["suspects"][0]["secrets"][0].update(reveal_if=["clue_x"]), "clue_x"),
        (lambda d: d["suspects"][1]["canonical_answers"][0].update(unlock=["clue_x"]), "clue_x"),
        (lambda d: d["suspects"][1].update(id="anna"), "duplicate suspect id: anna"),
        (lambda d: d["clues"][2].update(id="clue_receipt"), "duplicate clue id: clue_receipt"),
    ],
)
def test_broken_references_are_reported(
    scenario_data: dict[str, Any], edit: Any, expected: str
) -> None:
    edit(scenario_data)
    assert any(expected in p for p in problems(scenario_data))


def test_undiscoverable_clue_and_unbreakable_lie(scenario_data: dict[str, Any]) -> None:
    # Ben no longer reveals the receipt: it can never be found, so Anna's lie stands.
    scenario_data["suspects"][1]["canonical_answers"][0]["reveals"] = []
    found = problems(scenario_data)
    assert "clue clue_receipt can never be discovered" in found
    assert "anna lie whereabouts_2140 can never be broken" in found


def test_discovery_follows_unlock_chains(scenario_data: dict[str, Any]) -> None:
    # The glass is now revealed only once the receipt is held: still discoverable.
    scenario_data["suspects"][1]["canonical_answers"][1]["unlock"] = ["clue_receipt"]
    assert problems(scenario_data) == []
    # A clue that unlocks itself is a dead end.
    scenario_data["suspects"][1]["canonical_answers"][0]["unlock"] = ["clue_receipt"]
    assert "clue clue_receipt can never be discovered" in problems(scenario_data)


def test_scenario_without_initial_clue(scenario_data: dict[str, Any]) -> None:
    scenario_data["clues"][0]["initial"] = False
    assert any("no initial clue" in p for p in problems(scenario_data))


def test_load_errors_name_the_file(tmp_path: Path, scenario_data: dict[str, Any]) -> None:
    scenario_data["truth"]["culprit"] = "zoe"
    path = write(tmp_path, "broken.yaml", scenario_data)
    with pytest.raises(ScenarioError, match="broken.yaml"):
        load_scenario(path)
    (tmp_path / "bad.yaml").write_text("title: [unclosed", encoding="utf-8")
    with pytest.raises(ScenarioError, match="bad.yaml"):
        load_scenario(tmp_path / "bad.yaml")


def test_library_is_sorted_and_rejects_duplicate_ids(
    tmp_path: Path, scenario_data: dict[str, Any]
) -> None:
    write(tmp_path, "b.yaml", scenario_data)
    write(tmp_path, "a.yaml", {**scenario_data, "id": "another-case"})
    assert [s.id for s in load_library(tmp_path)] == ["another-case", "test-case"]

    write(tmp_path, "c.yaml", scenario_data)
    with pytest.raises(ScenarioError, match="duplicate scenario ids"):
        load_library(tmp_path)


def test_empty_library(tmp_path: Path) -> None:
    assert load_library(tmp_path) == []


def test_library_fingerprint_follows_edits_and_new_files(tmp_path: Path) -> None:
    data = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
    first = write(tmp_path, "a.yaml", data)
    before = library_fingerprint(tmp_path)
    assert library_fingerprint(tmp_path) == before

    first.write_text(first.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    edited = library_fingerprint(tmp_path)
    assert edited != before

    write(tmp_path, "b.yaml", {**data, "id": "other"})
    assert library_fingerprint(tmp_path) != edited
