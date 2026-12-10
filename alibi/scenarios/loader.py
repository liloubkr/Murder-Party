"""Load scenario files and check what the per-field schema cannot: references between parts.

A scenario is playable only if every id it mentions exists, the culprit is one of the
suspects, every clue can actually be found, every lie can be broken by a clue that can be
found, and the clues required for the confession can all be found. Discovery is computed
as a fixed point: initial clues, then the clues revealed by canonical answers whose
`unlock` clues are already discoverable, and so on.
"""

from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import yaml
from pydantic import ValidationError

from alibi.fingerprint import fingerprint
from alibi.scenarios.schema import Scenario

SCENARIOS_DIR = Path("scenarios")


class ScenarioError(ValueError):
    """A scenario file is invalid; the message lists every problem found."""


def load_scenario(path: Path) -> Scenario:
    """Read, validate and cross-check one scenario YAML file.

    Raises:
        ScenarioError: If the file does not parse, breaks the schema or fails a
            cross-reference check.
    """
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        scenario = Scenario.model_validate(data)
    except (yaml.YAMLError, ValidationError) as error:
        raise ScenarioError(f"{path}: {error}") from error
    problems = check_scenario(scenario)
    if problems:
        raise ScenarioError(f"{path}:\n- " + "\n- ".join(problems))
    return scenario


def load_library(directory: Path = SCENARIOS_DIR) -> list[Scenario]:
    """Load every `*.yaml` scenario of `directory`, sorted by file name.

    Raises:
        ScenarioError: If a file is invalid or two scenarios share an id.
    """
    scenarios = [load_scenario(path) for path in sorted(directory.glob("*.yaml"))]
    duplicates = _duplicates(s.id for s in scenarios)
    if duplicates:
        raise ScenarioError(f"duplicate scenario ids in {directory}: {duplicates}")
    return scenarios


def library_fingerprint(directory: Path = SCENARIOS_DIR) -> str:
    """Return the fingerprint of the scenario files `load_library` would read."""
    return fingerprint(directory.glob("*.yaml"))


def check_scenario(scenario: Scenario) -> list[str]:
    """Return the cross-reference problems of a schema-valid scenario (empty if playable)."""
    suspects = {s.id for s in scenario.suspects}
    clues = {c.id for c in scenario.clues}
    problems = [
        *(f"duplicate suspect id: {i}" for i in _duplicates(s.id for s in scenario.suspects)),
        *(f"duplicate clue id: {i}" for i in _duplicates(c.id for c in scenario.clues)),
    ]
    if scenario.truth.culprit not in suspects:
        problems.append(f"culprit {scenario.truth.culprit} is not a suspect")
    for event in scenario.timeline:
        problems += _unknown(event.known_by, suspects, f"timeline event at {event.time}")
    problems += _unknown(scenario.confession.culprit_requires, clues, "confession")
    for suspect in scenario.suspects:
        for secret in suspect.secrets:
            problems += _unknown(secret.reveal_if, clues, f"{suspect.id} secret")
        for lie in suspect.lies:
            problems += _unknown(lie.breaks_on, clues, f"{suspect.id} lie {lie.about}")
        for answer in suspect.canonical_answers:
            where = f"{suspect.id} {answer.intent} answer"
            problems += _unknown(answer.unlock, clues, where)
            problems += _unknown(answer.reveals, clues, where)
    if problems:
        # Discovery is meaningless while references are broken.
        return problems

    found = discoverable_clues(scenario)
    if not any(c.initial for c in scenario.clues):
        problems.append("no initial clue: the player starts with nothing to show")
    problems += [f"clue {c} can never be discovered" for c in sorted(clues - found)]
    for suspect in scenario.suspects:
        for lie in suspect.lies:
            if not set(lie.breaks_on) & found:
                problems.append(f"{suspect.id} lie {lie.about} can never be broken")
    return problems


def discoverable_clues(scenario: Scenario) -> set[str]:
    """Return the ids of the clues a player can obtain, starting from the initial ones."""
    found = {c.id for c in scenario.clues if c.initial}
    answers = [a for s in scenario.suspects for a in s.canonical_answers]
    changed = True
    while changed:
        changed = False
        for answer in answers:
            if set(answer.unlock) <= found and not set(answer.reveals) <= found:
                found |= set(answer.reveals)
                changed = True
    return found


def _unknown(ids: list[str], known: set[str], where: str) -> list[str]:
    return [f"{where} references unknown id {i}" for i in ids if i not in known]


def _duplicates(ids: Iterable[str]) -> list[str]:
    return sorted(i for i, n in Counter(ids).items() if n > 1)
