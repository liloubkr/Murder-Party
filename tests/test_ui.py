import os
import re
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from alibi.config import get_settings
from alibi.engine.state import Notebook, NotebookEntry
from alibi.recsys.recommender import Recommendation
from alibi.scenarios.schema import Scenario
from alibi.storage.db import Database, ScenarioStats
from alibi.ui.view import (
    STARTERS,
    chip_label,
    detective_rank,
    difficulty_label,
    filter_cards,
    game_summary,
    library_cards,
    notebook_sections,
    suggested_questions,
)

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def plain(fragment: str) -> str:
    """Text of an HTML fragment, words joined by single spaces (typed replies are split)."""
    return " ".join(re.sub(r"<[^>]+>", " ", fragment).split())


def rec(sid: str, played: bool = False) -> Recommendation:
    return Recommendation(
        scenario_id=sid,
        score=0.5,
        played=played,
        solve_probability=0.5,
        criteria={},
        reasons=[f"why {sid}"],
    )


def test_chip_label_shows_the_players_mark() -> None:
    assert chip_label("Clara", None) == "Clara"
    assert chip_label("Clara", "Suspicious") == "Clara · suspicious"
    assert chip_label("Clara", "nonsense") == "Clara"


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


def test_suggested_questions_skip_those_already_asked(scenario: Scenario) -> None:
    first = suggested_questions(scenario.case, [])
    assert list(first) == ["whereabouts", "victim", "motive"]
    assert scenario.case.victim in first["victim"]
    later = suggested_questions(scenario.case, ["  where were you this evening? "])
    assert list(later) == ["victim", "motive", "others"]
    assert suggested_questions(scenario.case, [], limit=10).keys() == STARTERS.keys()


def test_detective_rank_follows_the_rating() -> None:
    start = detective_rank(1000)
    assert start.title == "Constable" and start.next_title == "Detective"
    assert start.points_to_next == 50 and start.progress == pytest.approx(0.5)
    assert detective_rank(400).title == "Rookie" and detective_rank(400).progress == 0.0
    assert detective_rank(1050).title == "Detective"
    top = detective_rank(1400)
    assert top.title == "Chief Inspector" and top.next_title is None and top.progress == 1.0

    from alibi.ui import html as ui

    badge = ui.rank_badge("<Al>", start, 1000, closed=2, promoted=True)
    assert "Constable &lt;Al&gt;" in badge and "50 points to Detective" in badge
    assert "PROMOTED" in badge and "2 case(s) closed" in badge
    assert "Highest rank reached" in ui.rank_badge("Al", top, 1400)


def test_evidence_board_links_and_escaping() -> None:
    from alibi.ui.board import Link, Pin, board_links, board_svg

    notebook = Notebook()
    notebook.add_clue("clue_body", "The body")  # initial clue: no suspect, no string
    notebook.add_clue("clue_key", "Key", suspect_id="ben")
    notebook.add_entry(
        NotebookEntry(kind="contradiction", text="lied", suspect_id="anna", clue_id="clue_key")
    )
    notebook.add_entry(NotebookEntry(kind="statement", text="Ben: hi", suspect_id="ben"))
    assert board_links(notebook) == [
        Link(clue_id="clue_key", suspect_id="ben", kind="source"),
        Link(clue_id="clue_key", suspect_id="anna", kind="lie"),
    ]

    suspects = [Pin(id="anna", label="Anna <A>", picture="data:x"), Pin(id="ben", label="Ben")]
    clues = [Pin(id="clue_body", label="A very long clue name that needs wrapping, really")]
    svg = board_svg(suspects, clues, [Link(clue_id="clue_body", suspect_id="ben", kind="lie")])
    assert svg.startswith('<svg class="alibi-board"') and "Anna &lt;A&gt;" in svg
    assert svg.count('class="string lie"') == 1 and 'href="data:x"' in svg
    assert "<tspan" in svg and "…" not in svg
    assert "No evidence pinned yet." in board_svg(suspects, [], [])
    # A link to something not on the board is ignored rather than crashing.
    assert "string" not in board_svg(
        suspects, [], [Link(clue_id="x", suspect_id="ben", kind="lie")]
    )


def test_case_file_explains_lies_and_missed_clues(scenario: Scenario) -> None:
    from alibi.ui import html as ui
    from alibi.ui.casefile import case_file

    notebook = Notebook()
    notebook.add_clue("clue_body", "The body")
    untouched = case_file(scenario, notebook)
    assert untouched.culprit == "Anna Test"
    assert untouched.required == ["Chemist receipt", "Champagne glass"]
    assert [e.time for e in untouched.timeline] == ["21:40"]
    [lie] = untouched.lies
    assert lie.suspect == "Anna Test" and lie.broken_by == ["Chemist receipt"] and not lie.caught
    assert [(m.name, m.holders) for m in untouched.missed] == [
        ("Chemist receipt", ["Ben Test"]),
        ("Champagne glass", ["Ben Test"]),
    ]

    notebook.add_clue("clue_receipt", "Chemist receipt", suspect_id="ben")
    notebook.add_entry(
        NotebookEntry(
            kind="contradiction",
            text='Anna Test claimed "I was in the garden" but now admits "..."',
            suspect_id="anna",
        )
    )
    solved = case_file(scenario, notebook)
    assert solved.lies[0].caught and [m.name for m in solved.missed] == ["Champagne glass"]
    assert "You caught it" in ui.lie_report(solved.lies[0])
    assert "Who knew: Ben Test" in ui.missed_clue(solved.missed[0])
    assert 'class="time">21:40' in ui.timeline(solved.timeline)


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
    app.button(key=f"talk-{suspect}").click().run()
    app.chat_input[0].set_value(question).run()


def test_full_game_offline(offline: Path) -> None:
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert any("Sign the register" in c.value for c in app.caption)  # asks for a name first

    app.text_input[0].input("Alice").run()
    folders = [m.value for m in app.markdown if m.value.startswith('<div class="alibi-folder')]
    assert len(folders) == 4
    assert "RECOMMENDED" in folders[0] and "RECOMMENDED" not in folders[1]

    # A case opened by mistake can be left without leaving a game behind.
    app.button(key="play-night-train").click().run()
    assert app.title[0].value == "Night Train to Vienna"
    next(b for b in app.button if b.label == "Back to the library").click().run()
    assert any(m.value.startswith('<div class="alibi-folder') for m in app.markdown)
    assert Database(offline).history(Database(offline).player("Alice").id) == []

    app.button(key="play-blackwood-inheritance").click().run()
    assert app.title[0].value == "The Blackwood Inheritance"
    next(b for b in app.button if b.label == "Start the interrogation").click().run()

    # Keyword routing serves the canonical answers that reveal both required clues.
    app.button(key="talk-agnes").click().run()
    app.button(key="suggest-whereabouts").click().run()  # "Where were you this evening?"
    assert "suggest-whereabouts" not in [b.key for b in app.button]
    ask(app, "tom", "Where were you at half past ten?")
    assert not app.exception
    clue_ids = app.session_state["game"].notebook().clue_ids
    assert "clue_piano" in clue_ids and "clue_foxglove" in clue_ids
    bubbles = [m.value for m in app.markdown if 'class="alibi-row' in m.value]
    assert "alibi-row left" in bubbles[-1] and "I was locking the greenhouse" in plain(bubbles[-1])
    assert "New evidence: Cut foxgloves" in bubbles[-1]
    assert "alibi-row right" in bubbles[-2]
    assert "Evidence collected: 4/6" in app.sidebar.get("progress")[0].proto.text

    # Showing the music-room clue breaks Clara's piano alibi.
    app.button(key="talk-clara").click().run()
    app.button(key="show-clue_piano").click().run()
    assert not app.exception
    bubbles = [m.value for m in app.markdown if 'class="alibi-row' in m.value]
    assert "Shows: Locked music room" in bubbles[-2] and "Can you explain this?" in bubbles[-2]
    assert "CONTRADICTION" in bubbles[-1] and "I was not playing" in plain(bubbles[-1])
    assert any("Temper: Irritated" in m.value for m in app.markdown)  # 1 lie broken + 1 shown

    # Confronting Clara with what Agnes said: the bubble quotes the testimony.
    quote = next(b for b in app.button if b.key == "confront-0")
    quote.click().run()
    assert not app.exception
    bubbles = [m.value for m in app.markdown if 'class="alibi-row' in m.value]
    assert "Quotes: Agnes Hale:" in bubbles[-2]

    next(b for b in app.sidebar.button if b.label.startswith("My notebook")).click().run()
    assert not app.exception
    opened = " ".join(m.value for m in app.markdown)
    assert "Locked music room" in opened and "Cut foxgloves" in opened
    assert "alibi-suspect-notes" in opened and "Caught lying" in opened
    board = next(m.value for m in app.markdown if 'class="alibi-board"' in m.value)
    assert 'class="string lie"' in board and "Clara Blackwood" in board
    app.text_area(key="notes-input").input("Clara lied about the piano.").run()
    assert app.session_state["player_notes"] == "Clara lied about the piano."

    next(b for b in app.sidebar.button if b.label == "Ask your sergeant").click().run()
    assert len(app.session_state["hints"]) == 1
    assert any("Sergeant:" in m.value for m in app.sidebar.markdown)

    next(b for b in app.sidebar.button if b.label == "Make an accusation").click().run()
    assert app.title[0].value == "Accusation"
    assert app.button(key="accuse").disabled  # nobody pointed at yet
    app.button(key="pick-clara").click().run()
    assert any("ACCUSED" in m.value and "Clara" in m.value for m in app.markdown)
    app.checkbox(key="cite-clue_piano").check()
    app.checkbox(key="cite-clue_foxglove").check()
    app.button(key="accuse").click().run()
    assert not app.exception
    assert any("CASE CLOSED" in m.value for m in app.markdown)
    assert app.subheader[0].value.startswith("Case closed")
    assert any('class="alibi-confession"' in m.value for m in app.markdown)
    assert any('class="alibi-rank"' in m.value for m in app.markdown)
    assert any('class="alibi-timeline"' in m.value for m in app.markdown)
    assert any("You caught it" in m.value and "Clara" in m.value for m in app.markdown)

    db = Database(offline)
    player = db.player("Alice")
    [game] = db.history(player.id)
    assert game.outcome == "solved" and game.questions == 4 and game.clues_found == 4
    assert game.score == 1000 + 4 * 30 + 100 - 100 and game.hints == 1  # one sergeant hint
    assert any("alibi-leaderboard" in m.value and "Alice" in m.value for m in app.markdown)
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


def test_portraits_and_bubbles(tmp_path: Path) -> None:
    import base64

    from alibi.ui import html as ui

    drawn = ui.portrait("clara", tmp_path / "missing.png", expression="lying")
    assert drawn.startswith('<img class="alibi-portrait lying" src="data:image/svg+xml;base64,')
    image = tmp_path / "clara.png"
    image.write_bytes(b"\x89PNG fake")
    photo = ui.portrait("clara", image)
    assert base64.b64encode(b"\x89PNG fake").decode() in photo and "image/png" in photo

    left = ui.bubble("I <was> there", "Clara", drawn, mine=False)
    assert "alibi-row left" in left and "I &lt;was&gt; there" in left
    assert "alibi-row right" in ui.bubble("Where?", "You", drawn, mine=True)
    plain = ui.bubble("No.", "Clara", drawn, mine=False)
    assert "CONTRADICTION" not in plain and "alibi-tag" not in plain
    caught = ui.bubble("I lied.", "Clara", drawn, False, caught=True, new_clues=["<Key>"])
    assert "alibi-bubble caught" in caught and "CONTRADICTION" in caught
    assert "New evidence: &lt;Key&gt;" in caught
    assert "Shows: Glove" in ui.bubble("Yours?", "You", drawn, True, exhibit="Glove")
    assert "EXHIBIT" in ui.exhibit("<Glove>", "Found") and "&lt;Glove&gt;" in ui.exhibit(
        "<Glove>", ""
    )
    revealed = ui.reveal("I <did> it", pace=0.5)
    assert revealed.count("<span style") == 3 and "animation-delay:1.00s" in revealed
    assert "&lt;did&gt;" in revealed
    assert "ACCUSED" in ui.lineup_card("Clara", "Niece", drawn, chosen=True)
    assert "ACCUSED" not in ui.lineup_card("Clara", "Niece", drawn, chosen=False)
    style = ui.chip_style("talk-clara", "data:image/svg+xml;base64,AA==", "#9b2c1f")
    assert ".st-key-talk-clara button" in style and "#9b2c1f" in style
    with pytest.raises(ValueError):
        ui.chip_style("talk-x", "javascript:alert(1)", "#000")
    waiting = ui.thinking("<Clara>", drawn)
    assert "&lt;Clara&gt; is thinking" in waiting and 'class="dots"' in waiting


def test_game_score_rewards_work_and_charges_help(scenario: Scenario) -> None:
    from alibi.ui.view import GameSummary, game_score

    def summary(questions: int, clues: int, lies: int) -> GameSummary:
        return GameSummary(
            questions=questions,
            clues_found=clues,
            clues_total=6,
            lies_broken=lies,
            suspects_questioned=3,
        )

    assert game_score("solved", summary(10, 4, 1), hints=0) == 1000 + 120 + 100
    assert game_score("solved", summary(20, 4, 1), hints=2) == 1220 - 50 - 200
    assert game_score("insufficient_evidence", summary(5, 2, 0), hints=0) == 460
    assert game_score("wrong_suspect", summary(60, 0, 0), hints=5) == 0


def test_statements_are_grouped_by_suspect(scenario: Scenario) -> None:
    from alibi.ui import html as ui
    from alibi.ui.view import statements_by_suspect

    notebook = Notebook()
    notebook.add_clue("clue_body", "The body")
    notebook.add_entry(
        NotebookEntry(kind="statement", text="Ben Test: I cleared the glasses.", suspect_id="ben")
    )
    notebook.add_entry(
        NotebookEntry(kind="contradiction", text="Anna Test lied <a lot>.", suspect_id="anna")
    )
    notebook.add_entry(
        NotebookEntry(kind="statement", text="Anna Test: I was upstairs.", suspect_id="anna")
    )
    groups = statements_by_suspect(notebook, scenario)
    assert [g.suspect_id for g in groups] == ["anna", "ben"]
    assert groups[0].statements == ["I was upstairs."]
    assert groups[0].contradictions == ["Anna Test lied <a lot>."]
    assert groups[1].statements == ["I cleared the glasses."]
    card = ui.suspect_notes(groups[0], "<img>")
    assert card.index("Caught lying") < card.index("I was upstairs.")
    assert "&lt;a lot&gt;" in card


def test_bubble_shows_a_tell_in_italics() -> None:
    from alibi.ui import html as ui

    bubble = ui.bubble("I was <home>.", "Anna", "", False, tell="Anna <blinks>.")
    assert '<div class="alibi-tell">Anna &lt;blinks&gt;.</div>' in bubble
    assert "alibi-tell" not in ui.bubble("Hello.", "Anna", "", False)


def test_latest_reply_is_typed_word_by_word() -> None:
    from alibi.ui import html as ui

    typed = ui.bubble("I was <home> all evening.", "Anna", "", False, typed=True)
    assert 'class="alibi-reveal"' in typed and "&lt;home&gt;" in typed
    assert "alibi-reveal" not in ui.bubble("I was home.", "Anna", "", False)


def test_case_banners_follow_the_setting() -> None:
    from alibi.ui.scenes import scene_banner

    manor = scene_banner("a", ["family", "manor"])
    theatre = scene_banner("b", ["theatre"])
    other = scene_banner("c", ["space"])
    assert manor != theatre != other
    assert 'id="sky-a"' in manor and "url(#sky-a)" in manor  # unique ids per card
    assert "#e2a848" in other  # unknown settings still get a lit scene


def test_briefing_report_and_mugshots_escape_text() -> None:
    from alibi.ui import html as ui

    report = ui.case_report([("Victim", "<Sir> Ed")], ["Found & dead"])
    assert "CONFIDENTIAL" in report and "&lt;Sir&gt; Ed" in report and "Found &amp; dead" in report
    shot = ui.mugshot("A <b>", "Maid", "<img>")
    assert "A &lt;b&gt;" in shot and "<img>" in shot  # the picture is trusted markup


def test_suspect_badge_carries_the_mood() -> None:
    from alibi.ui import html as ui

    angry = ui.suspect_badge("Clara <x>", "Niece", "<img>", mood="angry")
    assert 'class="alibi-badge mood-angry"' in angry and "Clara &lt;x&gt;" in angry
    assert 'class="alibi-badge"' in ui.suspect_badge("Clara", "Niece", "<img>")


def test_welcome_steps_and_teasers_escape_text() -> None:
    from alibi.ui import html as ui

    steps = ui.how_to_play([("Ask <b>", "One & two"), ("Accuse", "Cite")])
    assert steps.count('class="step"') == 2
    assert "Ask &lt;b&gt;" in steps and "One &amp; two" in steps
    assert '<div class="number">2</div>' in steps
    teaser = ui.case_teaser("manor-case", "The <Will>", ["manor"], "Easy")
    assert "The &lt;Will&gt;" in teaser and "alibi-level easy" in teaser
    assert "sky-manor-case" in teaser  # gradient id unique per case


def test_faces_keep_the_character_and_change_with_the_mood() -> None:
    from alibi.scenarios.schema import Look
    from alibi.ui.faces import EXPRESSIONS, default_look, face_svg

    assert face_svg("clara") == face_svg("clara")
    assert face_svg("clara") != face_svg("agnes")  # a different look derived from the id
    assert default_look("clara") == default_look("clara")
    look = Look(hair="bun", hair_colour="grey", glasses=True, hat="cap", older=True)
    faces = {expression: face_svg("agnes", look, expression) for expression in EXPRESSIONS}
    assert len(set(faces.values())) == len(EXPRESSIONS)
    assert all(face.startswith("<svg") and face.endswith("</svg>") for face in faces.values())
    assert "animateTransform" in faces["lying"]  # eyes dart, sweat runs
    assert "#9fd0ea" in faces["caught"] and "#9fd0ea" not in faces["calm"]


def test_face_expression_puts_what_the_reply_gave_away_first() -> None:
    from alibi.ui.view import face_expression

    assert face_expression("Calm", False) == "calm"
    assert face_expression("Irritated", False) == "irritated"
    assert face_expression("Angry", False) == "angry"
    assert face_expression("Refuses to talk", True) == "silent"
    assert face_expression("Angry", True, lying=True) == "lying"
    assert face_expression("Calm", False, caught=True, lying=True) == "caught"


def test_scenario_looks_reject_unknown_values() -> None:
    from pydantic import ValidationError

    from alibi.scenarios.schema import Look

    with pytest.raises(ValidationError):
        Look(hair="mohawk")


def test_clue_reveal_plays_the_art_of_each_kind() -> None:
    from typing import get_args

    from alibi.scenarios.schema import ClueKind
    from alibi.ui import html as ui
    from alibi.ui.evidence import ART, clue_art

    assert set(ART) == set(get_args(ClueKind))  # every kind has its animation
    arts = {kind: clue_art(kind) for kind in ART}
    assert len(set(arts.values())) == len(ART)
    assert all(art.startswith("<svg") and "<animate" in art for art in arts.values())
    overlay = ui.clue_reveal([("Key <ring>", "Found & kept", "lock")])
    assert 'class="alibi-reveal-overlay"' in overlay and "kind-lock" in overlay
    assert "Key &lt;ring&gt;" in overlay and "Found &amp; kept" in overlay


def test_clue_kind_defaults_to_object() -> None:
    from pydantic import ValidationError

    from alibi.scenarios.schema import Clue

    assert Clue(id="clue_x", name="X", description="d").kind == "object"
    with pytest.raises(ValidationError):
        Clue(id="clue_x", name="X", description="d", kind="spaceship")


def test_only_statements_naming_the_suspect_can_be_quoted_to_them(scenario: Scenario) -> None:
    from alibi.ui.view import testimonies_about

    notebook = Notebook()
    lines = [
        ("ben", "Ben Test: I saw Anna near the cellar at nine."),
        ("ben", "Ben Test: Lord Test looked tired."),  # the shared surname names nobody
        ("ben", "Ben Test: I cleared the glasses."),
        ("anna", "Anna Test: Anna is my name, I was in the garden."),  # her own statement
    ]
    for suspect_id, text in lines:
        notebook.add_entry(NotebookEntry(kind="statement", text=text, suspect_id=suspect_id))
    quoted = testimonies_about(notebook, scenario, "anna")
    assert [e.text for e in quoted] == ["Ben Test: I saw Anna near the cellar at nine."]
    assert testimonies_about(notebook, scenario, "ben") == []


def test_a_deploy_reimports_the_package(offline: Path) -> None:
    source = Path(__file__).resolve().parents[1] / "alibi" / "engine" / "temper.py"
    original = {m: mod for m, mod in sys.modules.items() if m.startswith("alibi")}
    times = source.stat()
    app = AppTest.from_file(APP, default_timeout=60).run()
    before = sys.modules["alibi.engine.temper"]
    try:
        os.utime(source, ns=(times.st_atime_ns, times.st_mtime_ns + 1_000_000_000))
        app.run()
        assert not app.exception
        assert sys.modules["alibi.engine.temper"] is not before  # the new sources are loaded
    finally:
        # Put the process back as the other tests know it: same sources, same module objects.
        os.utime(source, ns=(times.st_atime_ns, times.st_mtime_ns))
        app.run()
        sys.modules.update(original)
