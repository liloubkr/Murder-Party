from alibi.engine.state import Notebook, NotebookEntry
from alibi.scenarios.loader import load_library
from alibi.scenarios.schema import Scenario
from alibi.ui.hints import FALLBACK_HINT, READY_HINT, next_hint


def test_hints_walk_towards_the_confession(scenario: Scenario) -> None:
    notebook = Notebook()
    notebook.add_clue("clue_body", "The body")
    first = next_hint(scenario, notebook)
    assert first.startswith("Ben Test may know more") and "noticed or found" in first

    notebook.add_clue("clue_receipt", "Chemist receipt", suspect_id="ben")
    assert "Ben Test" in next_hint(scenario, notebook) and "where they were" in next_hint(
        scenario, notebook
    )

    notebook.add_clue("clue_glass", "Champagne glass", suspect_id="ben")
    lie = next_hint(scenario, notebook)
    assert lie == "Your Chemist receipt does not fit what Anna Test told you. Show it to them."

    notebook.add_entry(
        NotebookEntry(kind="contradiction", text='Anna Test claimed "I was in the garden" ...')
    )
    assert next_hint(scenario, notebook) == READY_HINT


def test_hints_never_name_the_culprit_as_such() -> None:
    for scenario in load_library():
        notebook = Notebook()
        for clue in scenario.clues:
            if clue.initial:
                notebook.add_clue(clue.id, clue.name)
        for _ in range(len(scenario.clues) + 1):
            hint = next_hint(scenario, notebook)
            assert hint and "culprit" not in hint.lower() and "killer" not in hint.lower()
            missing = [c for c in scenario.clues if not notebook.has_clue(c.id)]
            if not missing:
                break
            notebook.add_clue(missing[0].id, missing[0].name)
        assert next_hint(scenario, notebook) in {READY_HINT, FALLBACK_HINT} or "Show it" in (
            next_hint(scenario, notebook)
        )
