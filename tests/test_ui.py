from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from alibi.config import get_settings
from alibi.engine.state import Notebook, NotebookEntry
from alibi.recsys.recommender import Recommendation
from alibi.scenarios.schema import Scenario
from alibi.storage.db import Database, ScenarioStats
from alibi.ui.view import (
    difficulty_label,
    filter_cards,
    game_summary,
    library_cards,
    notebook_sections,
)

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def rec(sid: str, played: bool = False) -> Recommendation:
    return Recommendation(
        scenario_id=sid,
        score=0.5,
        played=played,
        solve_probability=0.5,
        criteria={},
        reasons=[f"why {sid}"],
    )


def test_difficulty_labels() -> None:
    assert [difficulty_label(p) for p in (0.1, 0.39, 0.4, 0.69, 0.7, 1.0)] == [
        "Easy",
        "Easy",
        "Medium",
        "Medium",
        "Hard",
        "Hard",
    ]


def test_library_cards_follow_the_recommendation_and_filter(scenario: Scenario) -> None:
    easy = scenario.model_copy(update={"id": "easy", "difficulty_prior": 0.2, "themes": ["manor"]})
    hard = scenario.model_copy(update={"id": "hard", "difficulty_prior": 0.9, "themes": ["train"]})
    stats = {
        "hard": ScenarioStats(
            scenario_id="hard", plays=4, solve_rate=0.25, mean_stars=None, mean_questions=None
        )
    }
    cards = library_cards([easy, hard], [rec("hard"), rec("easy", played=True)], stats)
    assert [c.scenario_id for c in cards] == ["hard", "easy"]
    assert cards[0].recommended and not cards[1].recommended
    assert cards[0].plays == 4 and cards[1].plays == 0
    assert cards[1].difficulty == "Easy" and cards[1].played

    assert [c.scenario_id for c in filter_cards(cards, themes=["manor"])] == ["easy"]
    assert [c.scenario_id for c in filter_cards(cards, difficulties=["Hard"])] == ["hard"]
    assert [c.scenario_id for c in filter_cards(cards, hide_played=True)] == ["hard"]
    assert len(filter_cards(cards)) == 2


def test_notebook_sections_and_summary(scenario: Scenario) -> None:
    notebook = Notebook()
    notebook.add_clue("clue_body", "The body")
    notebook.add_entry(NotebookEntry(kind="statement", text="Ben: I cleared the glasses."))
    notebook.add_entry(NotebookEntry(kind="contradiction", text="Anna lied."))
    sections = notebook_sections(notebook)
    assert list(sections) == ["contradiction", "clue", "statement"]
    assert [len(v) for v in sections.values()] == [1, 1, 1]
    summary = game_summary(notebook, scenario, {"anna": 3, "ben": 0})
    assert summary.questions == 3 and summary.suspects_questioned == 1
    assert summary.clues_found == 1 and summary.clues_total == 3 and summary.lies_broken == 1


@pytest.fixture
def offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    db_path = tmp_path / "alibi.db"
    monkeypatch.setenv("OFFLINE", "on")
    monkeypatch.setenv("NLI_ENABLED", "off")
    monkeypatch.setenv("DB_PATH", str(db_path))
    monkeypatch.setenv("INTENT_MODEL_PATH", str(tmp_path / "missing.joblib"))
    get_settings.cache_clear()
    yield db_path
    get_settings.cache_clear()


def ask(app: AppTest, suspect: str, question: str) -> None:
    app.sidebar.radio[0].set_value(suspect).run()
    app.chat_input[0].set_value(question).run()


def test_full_game_offline(offline: Path) -> None:
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert app.info  # asks for a name first

    app.text_input[0].input("Alice").run()
    folders = [m.value for m in app.markdown if m.value.startswith('<div class="alibi-folder')]
    assert len(folders) == 3
    assert "RECOMMENDED" in folders[0] and "RECOMMENDED" not in folders[1]

    app.button(key="play-blackwood-inheritance").click().run()
    assert app.title[0].value == "The Blackwood Inheritance"
    app.button[0].click().run()  # start the interrogation

    # Keyword routing serves the canonical answers that reveal both required clues.
    ask(app, "agnes", "Where were you this evening?")
    ask(app, "tom", "Where were you at half past ten?")
    assert not app.exception
    notebook = " ".join(m.value for m in app.sidebar.markdown)
    assert "Locked music room" in notebook and "Cut foxgloves" in notebook
    assert app.chat_message[-1].markdown[0].value.startswith("I was locking the greenhouse")

    app.sidebar.button[0].click().run()  # make an accusation
    assert app.title[0].value == "Accusation"
    app.selectbox[0].set_value("clara")
    app.multiselect[0].set_value(["clue_piano", "clue_foxglove"])
    app.button[0].click().run()  # submit the form
    assert not app.exception
    assert any("CASE CLOSED" in m.value for m in app.markdown)
    assert app.subheader[0].value.startswith("Case closed")

    db = Database(offline)
    player = db.player("Alice")
    [game] = db.history(player.id)
    assert game.outcome == "solved" and game.questions == 2 and game.clues_found == 4
    assert player.rating is not None and player.rating > 1000

    app.feedback[0].set_value(4).run()
    next(b for b in app.button if b.label == "Save rating").click().run()
    assert db.game(game.id).stars == 5
    assert "Next case" in [s.value for s in app.subheader]


def test_html_fragments_escape_text_and_pick_initials() -> None:
    from alibi.ui import html as ui
    from alibi.ui.view import LibraryCard

    card = LibraryCard(
        scenario_id="x",
        title="<b>Bold</b> & Co",
        themes=["manor"],
        difficulty="Easy",
        minutes=20,
        played=False,
        plays=0,
        solve_rate=None,
        recommended=True,
        reasons=["Matches <your> level"],
    )
    folder = ui.case_folder(card)
    assert "&lt;b&gt;Bold&lt;/b&gt; &amp; Co" in folder and "<b>" not in folder
    assert "RECOMMENDED" in folder and "Matches &lt;your&gt; level" in folder
    assert ui.initials("Agnes Hale") == "AH"
    assert ui.initials("Sir Edmund Blackwood") == "EB"
    assert ui.initials("Mr. Dahl") == "D"
    assert "CASE CLOSED" in ui.verdict_stamp("solved")
    assert "cold" in ui.verdict_stamp("wrong_suspect")
    assert "contradiction" in ui.note("Lie:", "x", contradiction=True)
