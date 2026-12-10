"""Alibi, the Streamlit front-end: library, briefing, interrogation, accusation, debrief.

Run from the repository root:
    streamlit run app/streamlit_app.py

Screens are plain functions selected by `st.session_state.screen`. Game logic stays in the
engine, persistence in `alibi.storage`, ranking in `alibi.recsys`; display rules live in
`alibi.ui.view` so that they can be tested without Streamlit.
"""

import hashlib
import sys
from pathlib import Path

# Streamlit (and Hugging Face Spaces) run this file directly, with app/ on sys.path only.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

PACKAGE_DIR = Path(__file__).resolve().parents[1] / "alibi"


def _package_stamp() -> str:
    """Hash of the package's source files (path, modification time, size); cheap per rerun."""
    digest = hashlib.sha256()
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        info = path.stat()
        digest.update(
            f"{path.relative_to(PACKAGE_DIR)}:{info.st_mtime_ns}:{info.st_size};".encode()
        )
    return digest.hexdigest()


@st.cache_resource
def _loaded() -> dict[str, str]:
    """Stamp of the package code this process imported (shared by every session)."""
    return {}


def _reload_package_if_changed() -> str:
    """Drop the imported `alibi` modules when their sources changed; return the stamp.

    Streamlit re-reads this script on every rerun but keeps imported modules, so after a
    deploy the new page would run against the old engine (#193). Cached resources hold
    objects of the old classes and are cleared too.
    """
    stamp = _package_stamp()
    loaded = _loaded()
    if loaded.get("stamp") not in (None, stamp):
        for name in [m for m in sys.modules if m == "alibi" or m.startswith("alibi.")]:
            del sys.modules[name]
        st.cache_resource.clear()
        loaded = _loaded()
    loaded["stamp"] = stamp
    return stamp


CODE_STAMP = _reload_package_if_changed()

from alibi.config import Settings, get_settings  # noqa: E402
from alibi.engine.api import Accusation, ClueCard  # noqa: E402
from alibi.engine.factory import create_game, load_intent_classifier  # noqa: E402
from alibi.engine.game import GameEngine  # noqa: E402
from alibi.engine.state import Notebook  # noqa: E402
from alibi.nlu.base import ContradictionDetector, IntentClassifier  # noqa: E402
from alibi.recsys.elo import PLAYER_START  # noqa: E402
from alibi.recsys.service import recommend_for, record_result  # noqa: E402
from alibi.scenarios.loader import library_fingerprint, load_library  # noqa: E402
from alibi.scenarios.schema import Look, Scenario  # noqa: E402
from alibi.storage.db import Database, Player, Rating  # noqa: E402
from alibi.ui import html as ui  # noqa: E402
from alibi.ui.board import Pin, board_links, board_svg  # noqa: E402
from alibi.ui.casefile import case_file  # noqa: E402
from alibi.ui.faces import Expression  # noqa: E402
from alibi.ui.hints import next_hint  # noqa: E402
from alibi.ui.view import (  # noqa: E402
    DIFFICULTIES,
    MARKS,
    OUTCOME_HEADLINES,
    chip_label,
    detective_rank,
    difficulty_label,
    face_expression,
    filter_cards,
    game_score,
    game_summary,
    library_cards,
    statements_by_suspect,
    suggested_questions,
    testimonies_about,
)

DEFAULT_REMARK = "Can you explain this?"
HOW_TO_PLAY = [
    ("Interrogate", "Question each suspect freely. Each one only knows their side of the night."),
    ("Cross-check", "Your notebook keeps clues and statements. Show evidence to catch a lie."),
    ("Accuse", "Name the culprit and cite your evidence. Only proof forces a confession."),
]
CONFRONT_REMARK = "That is not what I was told. What do you say to this?"
TEMPER_COLOURS = {
    "Calm": "#56627a",
    "Irritated": "#e2a848",
    "Angry": "#d0443a",
    "Refuses to talk": "#d0443a",
}
STYLE_PATH = Path(__file__).with_name("style.css")
PORTRAITS_DIR = Path(__file__).with_name("portraits")
INSPECTOR_LOOK = Look(hat="fedora", outfit="trench")


def _portrait_file(scenario: Scenario, suspect_id: str) -> Path | None:
    suspect = scenario.suspect(suspect_id)
    return PORTRAITS_DIR / suspect.portrait if suspect.portrait else None


def _portrait(scenario: Scenario, suspect_id: str, expression: Expression = "calm") -> str:
    look = scenario.suspect(suspect_id).look
    return ui.portrait(suspect_id, _portrait_file(scenario, suspect_id), look, expression)


def _portrait_uri(scenario: Scenario, suspect_id: str, expression: Expression = "calm") -> str:
    look = scenario.suspect(suspect_id).look
    return ui.portrait_uri(suspect_id, _portrait_file(scenario, suspect_id), look, expression)


def _inspector_portrait() -> str:
    return ui.portrait("inspector", look=INSPECTOR_LOOK)


def _html(fragment: str) -> None:
    st.markdown(fragment, unsafe_allow_html=True)


def _style() -> str:
    # Read on every run (a few kB): a cached copy would survive edits to the stylesheet.
    return f"<style>{STYLE_PATH.read_text(encoding='utf-8')}</style>"


# Caches are keyed on a fingerprint of their data files: a deploy that edits a scenario or
# the intent training data is picked up on the next rerun, without rebooting the app.
@st.cache_resource(max_entries=1)
def _cached_library(fingerprint: str) -> list[Scenario]:
    return load_library()


def _library() -> list[Scenario]:
    return _cached_library(library_fingerprint())


@st.cache_resource
def _database(path: str) -> Database:
    return Database(Path(path))


@st.cache_resource(max_entries=1)
def _cached_classifier(fingerprint: str) -> IntentClassifier | None:
    settings = get_settings()
    from alibi.nlu.intent_model import is_current, train_default

    if settings.offline or is_current(settings.intent_model_path):
        return load_intent_classifier(settings)
    # Fresh deployment or new training data: the artefact is not versioned, so it is
    # (re)built here, once per change of the data (about a minute).
    return train_default(settings.intent_model_path)


def _classifier() -> IntentClassifier | None:
    from alibi.nlu.intent_model import training_fingerprint

    return _cached_classifier(training_fingerprint())


@st.cache_resource
def _detector(model: str) -> ContradictionDetector:
    from alibi.nlu.contradiction import NLIContradictionDetector

    return NLIContradictionDetector(model)


def _settings() -> Settings:
    return get_settings()


def _db() -> Database:
    return _database(str(_settings().db_path))


def _scenario(scenario_id: str) -> Scenario:
    return next(s for s in _library() if s.id == scenario_id)


def _player() -> Player:
    return _db().player(st.session_state.player)


def _game() -> GameEngine:
    game: GameEngine = st.session_state.game
    return game


def _go(screen: str) -> None:
    st.session_state.screen = screen
    st.rerun()


def _start_game(scenario_id: str) -> None:
    settings = _settings()
    scenario = _scenario(scenario_id)
    try:
        with st.spinner("The suspects are taking their seats..."):
            game = create_game(
                scenario,
                settings,
                classifier=_classifier(),
                detector=_detector(settings.nli_model) if settings.nli_enabled else None,
            )
    except ValueError as error:
        st.error(f"The game cannot start: {error}. Check the LLM settings in .env.")
        return
    st.session_state.update(
        game=game,
        scenario_id=scenario_id,
        game_id=None,  # recorded when the interrogation starts, not for a glance at the case
        verdict=None,
        accused=None,
        suspect=None,
        player_notes="",
        marks={},
        hints=[],
        rated=False,
        toasts=[],
        revealed=[],
    )
    _go("briefing")


def home() -> None:
    """Player name, then the library with the recommended case first."""
    _html(ui.masthead("Interrogate the suspects, cross-check their stories, accuse with evidence."))
    # Not a widget key: Streamlit drops widget state on screens that do not render it.
    name = st.text_input(
        "Your detective name",
        value=st.session_state.get("player", ""),
        placeholder="Inspector...",
    ).strip()
    if not name:
        _welcome()
        return
    st.session_state.player = name
    player = _player()
    db = _db()
    library = _library()
    history = db.history(player.id)
    rating = player.rating or PLAYER_START
    closed = sum(g.ended_at is not None for g in history)
    _html(ui.rank_badge(player.name, detective_rank(rating), rating, closed))
    cards = library_cards(
        library,
        recommend_for(db, player, library),
        {s.id: db.scenario_stats(s.id) for s in library},
    )
    themes_col, level_col, played_col = st.columns(3)
    themes = themes_col.multiselect("Themes", sorted({t for s in library for t in s.themes}))
    levels = level_col.multiselect("Difficulty", DIFFICULTIES)
    hide_played = played_col.checkbox("Hide played cases")
    columns = st.columns(3)
    for index, card in enumerate(filter_cards(cards, themes, levels, hide_played)):
        with columns[index % 3]:
            _html(ui.case_folder(card))
            if st.button("Investigate", key=f"play-{card.scenario_id}"):
                _start_game(card.scenario_id)
    st.subheader("Leaderboards")
    tabs = st.tabs([s.title for s in library])
    for tab, scenario in zip(tabs, library, strict=True):
        with tab:
            _html(ui.leaderboard(db.leaderboard(scenario.id), highlight=player.name))


def _welcome() -> None:
    """What a case is about and tonight's cases, shown until the player gives a name."""
    st.caption("Sign the register to open a case: your record and recommendations follow you.")
    _html(ui.how_to_play(HOW_TO_PLAY))
    st.subheader("Tonight's cases")
    library = _library()
    for column, scenario in zip(st.columns(len(library)), library, strict=True):
        with column:
            level = difficulty_label(scenario.difficulty_prior)
            _html(ui.case_teaser(scenario.id, scenario.title, list(scenario.themes), level))


def briefing() -> None:
    """The public case summary."""
    case = _game().briefing()
    scenario = _scenario(st.session_state.scenario_id)
    st.title(case.title)
    facts = case.case
    fields = [("Victim", facts.victim), ("Place", facts.location), ("Time", facts.time)]
    _html(ui.case_report(fields, case.public_facts))
    st.subheader("Suspects")
    columns = st.columns(len(case.suspects))
    for column, suspect in zip(columns, case.suspects, strict=True):
        with column:
            _html(ui.mugshot(suspect.name, suspect.role, _portrait(scenario, suspect.id)))
    st.subheader("Evidence at the start")
    columns = st.columns(len(case.initial_clues) or 1)
    for column, clue in zip(columns, case.initial_clues, strict=False):
        with column:
            _html(ui.exhibit(clue.name, clue.description))
    with st.container(key="briefing-actions"):
        back, start = st.columns(2)
    if back.button("Back to the library", icon=":material/arrow_back:"):
        _go("home")
    if start.button("Start the interrogation", type="primary"):
        st.session_state.game_id = _db().start_game(_player().id, scenario.id)
        _go("play")


def _suspect_picker(scenario: Scenario) -> str:
    """Suspects as a column of portrait buttons on the left; return the selected id.

    On the left rather than above the conversation (playtest, #187): switching suspect is
    one click wherever the conversation is scrolled.
    """
    game = _game()
    selected = st.session_state.get("suspect") or scenario.suspects[0].id
    styles = []
    with st.sidebar, st.container(key="suspect-picker"):
        st.caption("Suspects")
        for suspect in scenario.suspects:
            temper = game.temper(suspect.id)
            image = _portrait_uri(
                scenario, suspect.id, face_expression(temper.label, temper.silent)
            )
            mood = TEMPER_COLOURS[temper.label]
            styles.append(ui.chip_style(f"talk-{suspect.id}", image, mood))
            chosen = suspect.id == selected
            label = chip_label(suspect.name, st.session_state.marks.get(suspect.id))
            if st.button(
                label, key=f"talk-{suspect.id}", type="primary" if chosen else "secondary"
            ):
                st.session_state.suspect = suspect.id
                st.rerun()
    st.html(f"<style>{''.join(styles)}</style>")  # style-only: takes no room on the page
    return selected


def _sidebar(scenario: Scenario) -> None:
    """Notebook, evidence progress and the accusation button."""
    game = _game()
    with st.sidebar:
        notebook = game.notebook()
        found, total = len(notebook.clue_ids), len(scenario.clues)
        with st.container(key="notebook-cover"):
            if st.button(f"My notebook  \n{len(notebook.entries)} notes"):
                _notebook_dialog(scenario)
        st.progress(found / total, text=f"Evidence collected: {found}/{total}")
        if st.button("Ask your sergeant", icon=":material/lightbulb:"):
            st.session_state.hints.append(next_hint(scenario, notebook))
        if st.session_state.hints:
            _html(ui.note("Sergeant:", st.session_state.hints[-1]))
            st.caption(f"Hints used: {len(st.session_state.hints)} (each costs points)")
        if st.button("Make an accusation", type="primary"):
            _go("accuse")


@st.dialog("Notebook", width="large", on_dismiss="rerun")  # chips show new marks
def _notebook_dialog(scenario: Scenario) -> None:
    """The open notebook: the evidence board, then the written notes."""
    notebook = _game().notebook()
    board_tab, notes_tab, mine_tab = st.tabs(["Evidence board", "Notes", "My notes"])
    with board_tab:
        suspects = [
            Pin(
                id=s.id,
                label=s.name,
                picture=_portrait_uri(scenario, s.id),
            )
            for s in scenario.suspects
        ]
        clues = [Pin(id=cid, label=scenario.clue(cid).name) for cid in notebook.clue_ids]
        _html(board_svg(suspects, clues, board_links(notebook)))
        st.caption("Thin string: the suspect gave this clue away. Thick string: caught lying.")
    with notes_tab:
        _notes(scenario, notebook)
    with mine_tab:
        _my_notes(scenario)


def _my_notes(scenario: Scenario) -> None:
    """The player's own notes and a verdict per suspect, kept for the whole game.

    Widgets inside a dialog lose their state when it closes, so every change is copied
    into plain session keys that the widgets start from.
    """
    st.text_area(
        "Your notes",
        value=st.session_state.player_notes,
        key="notes-input",
        height=160,
        placeholder="Timeline, hunches, questions to ask...",
        on_change=lambda: st.session_state.update(player_notes=st.session_state["notes-input"]),
    )
    st.caption("Your verdict on each suspect (shown on their portrait):")
    for suspect in scenario.suspects:
        st.segmented_control(
            suspect.name,
            MARKS,
            default=st.session_state.marks.get(suspect.id),
            key=f"mark-{suspect.id}",
            on_change=_save_mark,
            args=(suspect.id,),
        )


def _save_mark(suspect_id: str) -> None:
    mark = st.session_state[f"mark-{suspect_id}"]
    if mark:
        st.session_state.marks[suspect_id] = mark
    else:
        st.session_state.marks.pop(suspect_id, None)


def _notes(scenario: Scenario, notebook: Notebook) -> None:
    """Evidence as exhibit cards, then what each suspect said, grouped by suspect."""
    st.subheader("Evidence")
    columns = st.columns(2)
    for index, clue_id in enumerate(notebook.clue_ids):
        clue = scenario.clue(clue_id)
        with columns[index % 2]:
            _html(ui.exhibit(clue.name, clue.description))
    st.subheader("What they told you")
    groups = statements_by_suspect(notebook, scenario)
    if not groups:
        st.caption("Nothing noted yet. Question the suspects.")
    for group in groups:
        _html(ui.suspect_notes(group, _portrait(scenario, group.suspect_id)))


def play() -> None:
    """Interrogation: chat with the selected suspect, optionally showing a clue."""
    scenario = _scenario(st.session_state.scenario_id)
    game = _game()
    for message, icon in st.session_state.toasts:
        st.toast(message, icon=icon)
    st.session_state.toasts = []
    suspect_id = _suspect_picker(scenario)
    _sidebar(scenario)
    suspect = next(s for s in game.briefing().suspects if s.id == suspect_id)
    turns = game.transcript(suspect_id)
    _badge(suspect.name, suspect.role, suspect_id)
    inspector = _inspector_portrait()
    for turn in turns:
        exhibit = turn.shown.name if turn.shown else None
        _html(
            ui.bubble(
                turn.player_message,
                "You",
                inspector,
                mine=True,
                exhibit=exhibit,
                confronted=turn.confronted,
            )
        )
        caught = any(e.kind == "contradiction" for e in turn.new_entries)
        found = [c.name for c in turn.new_clues]
        latest = turn is turns[-1]
        face = _portrait(scenario, suspect_id, face_expression("", False, caught, bool(turn.tell)))
        _html(
            ui.bubble(
                turn.reply,
                suspect.name,
                face,
                False,
                caught,
                found,
                tell=turn.tell,
                typed=latest,
                slip=turn.slip is not None,
            )
        )
    _reveal_new_clues(scenario, turns[-1].new_clues if turns else [])
    suggestion = _suggestions(scenario, [t.player_message for t in turns])
    with st.container(key="pickers", horizontal=True):
        shown = _evidence_picker(scenario, suspect.name)
        confronted = _testimony_picker(scenario, suspect_id, suspect.name)
    question = st.chat_input(f"Ask {suspect.name} a question")
    if shown:
        _send(scenario, suspect_id, *shown)
    elif confronted:
        _send(scenario, suspect_id, confronted[0], testimony=confronted[1])
    elif suggestion or question:
        _send(scenario, suspect_id, suggestion or question or "")


def _reveal_new_clues(scenario: Scenario, clues: list[ClueCard]) -> None:
    """Play the clue animation once, on the first display of the reply that found it."""
    fresh = [c for c in clues if c.id not in st.session_state.revealed]
    if not fresh:
        return
    st.session_state.revealed += [c.id for c in fresh]
    cards = [(c.name, c.description, scenario.clue(c.id).kind) for c in fresh]
    _html(ui.clue_reveal(cards))


@st.fragment(run_every=2)
def _badge(name: str, role: str, suspect_id: str) -> None:
    """Portrait and temper gauge, refreshed on its own so that the gauge visibly cools.

    The face shows the temper, or what the latest reply gave away (a lie, being caught).
    """
    game = _game()
    temper = game.temper(suspect_id)
    turns = game.transcript(suspect_id)
    last = turns[-1] if turns else None
    caught = last is not None and any(e.kind == "contradiction" for e in last.new_entries)
    lying = last is not None and bool(last.tell)
    expression = face_expression(temper.label, temper.silent, caught, lying)
    face = _portrait(_scenario(st.session_state.scenario_id), suspect_id, expression)
    label = f"{temper.label} ({temper.seconds_left} s)" if temper.silent else temper.label
    with st.container(key="suspect-badge"):
        mood = "silent" if temper.silent else temper.label.lower()
        gauge = ui.gauge(label, temper.level, temper.silent)
        _html(ui.suspect_badge(name, role, face, gauge, mood))
        if temper.silent:
            st.caption(f"{name} refuses to talk. Wait, or show them a piece of evidence.")


def _suggestions(scenario: Scenario, asked: list[str]) -> str | None:
    """Starter questions as buttons; return the one clicked."""
    questions = suggested_questions(scenario.case, asked)
    if not questions:
        return None
    clicked = None
    with st.container(key="suggestions", horizontal=True):
        for slug, text in questions.items():
            if st.button(text, key=f"suggest-{slug}", type="tertiary"):
                clicked = text
    return clicked


def _evidence_picker(scenario: Scenario, name: str) -> tuple[str, str] | None:
    """Collected clues as exhibits; return `(remark, clue id)` when one is shown."""
    chosen = None
    with st.popover("Present evidence", icon=":material/folder_open:"):
        remark = st.text_input("What do you say?", value=DEFAULT_REMARK)
        columns = st.columns(2)
        for index, clue_id in enumerate(_game().notebook().clue_ids):
            clue = scenario.clue(clue_id)
            with columns[index % 2]:
                _html(ui.exhibit(clue.name, clue.description))
                if st.button(f"Show to {name}", key=f"show-{clue_id}"):
                    chosen = (remark.strip() or DEFAULT_REMARK, clue_id)
    return chosen


def _testimony_picker(scenario: Scenario, suspect_id: str, name: str) -> tuple[str, str] | None:
    """What others said about this suspect; return `(remark, statement)` once one is used."""
    statements = testimonies_about(_game().notebook(), scenario, suspect_id)
    chosen = None
    with st.popover("Confront with testimony", icon=":material/record_voice_over:"):
        if not statements:
            st.caption(f"Nobody has mentioned {name} yet: ask the others about them.")
            return None
        remark = st.text_input("What do you say?", value=CONFRONT_REMARK, key="confront-remark")
        for index, entry in enumerate(statements):
            _html(ui.typed(entry.text))
            if st.button(f"Confront {name}", key=f"confront-{index}"):
                chosen = (remark.strip() or CONFRONT_REMARK, entry.text)
    return chosen


def _send(
    scenario: Scenario,
    suspect_id: str,
    question: str,
    evidence: str | None = None,
    testimony: str | None = None,
) -> None:
    """Show the question at once and a thinking indicator while the suspect answers."""
    suspect = scenario.suspect(suspect_id)
    exhibit = scenario.clue(evidence).name if evidence else None
    inspector = _inspector_portrait()
    _html(ui.bubble(question, "You", inspector, True, exhibit=exhibit, confronted=testimony))
    thinking = st.empty()
    with thinking:
        _html(ui.thinking(suspect.name, _portrait(scenario, suspect_id)))
    try:
        result = _game().ask(suspect_id, question, evidence=evidence, testimony=testimony)
    except ValueError as error:
        thinking.empty()
        st.error(str(error))
        return
    _db().log_turn(st.session_state.game_id, result)
    st.session_state.toasts = [
        (f"New evidence added to your notebook: {c.name}", ":material/search:")
        for c in result.new_clues
    ] + [
        (f"{suspect.name} was caught lying. Noted in your notebook.", ":material/gavel:")
        for e in result.new_entries
        if e.kind == "contradiction"
    ]
    if result.slip:
        st.session_state.toasts.append(
            (
                f"{suspect.name} let something slip in anger. Noted in your notebook.",
                ":material/campaign:",
            )
        )
    st.rerun()


def accuse() -> None:
    """Pick the culprit and the clues that prove it."""
    game = _game()
    scenario = _scenario(st.session_state.scenario_id)
    st.title("Accusation")
    st.write("Point at the culprit and lay your evidence on the table. The engine decides.")
    st.subheader("1. Who did it?")
    accused = st.session_state.get("accused")
    columns = st.columns(len(scenario.suspects))
    for column, suspect in zip(columns, scenario.suspects, strict=True):
        with column:
            chosen = suspect.id == accused
            _html(
                ui.lineup_card(suspect.name, suspect.role, _portrait(scenario, suspect.id), chosen)
            )
            label = "Accused" if chosen else "Point at"
            if st.button(
                label, key=f"pick-{suspect.id}", type="primary" if chosen else "secondary"
            ):
                st.session_state.accused = suspect.id
                st.rerun()
    st.subheader("2. Your evidence")
    evidence = []
    columns = st.columns(3)
    for index, clue_id in enumerate(game.notebook().clue_ids):
        clue = scenario.clue(clue_id)
        with columns[index % 3], st.container(key=f"exhibit-{clue_id}"):
            _html(ui.exhibit(clue.name, clue.description))
            if st.checkbox("Cite this", key=f"cite-{clue_id}"):
                evidence.append(clue_id)
    name = scenario.suspect(accused).name if accused else "..."
    with st.container(key="accuse-actions"):
        back, go = st.columns(2)
    if back.button("Back to the interrogation"):
        _go("play")
    if not go.button(f"I accuse {name}", key="accuse", type="primary", disabled=not accused):
        return
    with st.spinner("The room falls silent..."):
        verdict = game.accuse(Accusation(suspect_id=str(accused), evidence=evidence))
    db = _db()
    notebook = game.notebook()
    summary = game_summary(
        notebook, scenario, {s.id: len(game.transcript(s.id)) for s in scenario.suspects}
    )
    hints = len(st.session_state.hints)
    score = game_score(verdict.outcome, summary, hints)
    db.finish_game(st.session_state.game_id, verdict, len(notebook.clue_ids), score, hints)
    st.session_state.score = score
    player = _player()
    before = player.rating or PLAYER_START
    after, _ = record_result(db, player, scenario, verdict.outcome)
    st.session_state.update(verdict=verdict, rating_change=after - before)
    _go("debrief")


def debrief() -> None:
    """Verdict, truth, figures, rating and the next recommendation."""
    verdict = st.session_state.verdict
    game = _game()
    scenario = _scenario(st.session_state.scenario_id)
    _html(ui.verdict_stamp(verdict.outcome))
    st.subheader(OUTCOME_HEADLINES[verdict.outcome])
    if verdict.confession:
        culprit = scenario.suspect(verdict.culprit_id)
        face = _portrait(scenario, culprit.id, "caught")
        _html(ui.confession(culprit.name, verdict.confession, face))
    _html(ui.truth(verdict.truth_summary))
    summary = game_summary(
        game.notebook(), scenario, {s.id: len(game.transcript(s.id)) for s in scenario.suspects}
    )
    cols = st.columns(5)
    cols[0].metric("Score", st.session_state.score)
    cols[1].metric("Questions", summary.questions)
    cols[2].metric("Clues found", f"{summary.clues_found}/{summary.clues_total}")
    cols[3].metric("Lies broken", summary.lies_broken)
    player = _player()
    rating = player.rating or PLAYER_START
    change = st.session_state.rating_change
    cols[4].metric("Rating", f"{rating:.0f}", f"{change:+.0f}")
    rank = detective_rank(rating)
    promoted = rank.title != detective_rank(rating - change).title
    _html(ui.rank_badge(player.name, rank, rating, promoted=promoted))
    _case_file(scenario, game.notebook())
    st.subheader("Leaderboard")
    _html(ui.leaderboard(_db().leaderboard(scenario.id), highlight=player.name))
    _rating_form()
    _next_case()


def _case_file(scenario: Scenario, notebook: Notebook) -> None:
    """The whole story, once the game is over: how, when, who lied, and what was missed."""
    case = case_file(scenario, notebook)
    st.subheader("The case file")
    how, night, lies, missed = st.tabs(["How it was done", "The night", "The lies", "Missed"])
    with how:
        _html(ui.note("Culprit:", case.culprit))
        _html(ui.note("Method:", case.method) + ui.note("Motive:", case.motive))
        _html(ui.note("Evidence that forces a confession:", ", ".join(case.required)))
    with night:
        _html(ui.timeline(case.timeline))
    with lies:
        for lie in case.lies:
            _html(ui.lie_report(lie))
    with missed:
        if not case.missed:
            st.caption("You found every clue.")
        for clue in case.missed:
            _html(ui.missed_clue(clue))


def _rating_form() -> None:
    if st.session_state.rated:
        st.caption("Thank you for your rating.")
        return
    st.subheader("How did you like this case?")
    stars = st.feedback("stars", key="stars")
    comment = st.text_input("Comment (optional)")
    if st.button("Save rating", disabled=stars is None):
        _db().rate(st.session_state.game_id, Rating(stars=int(stars or 0) + 1, comment=comment))
        st.session_state.rated = True
        st.rerun()


def _next_case() -> None:
    st.subheader("Next case")
    best = recommend_for(_db(), _player(), _library())[0]
    if best.played:
        st.write("You have played every case in the library.")
    else:
        with st.container(key="next-case"):
            st.markdown(f"**{_scenario(best.scenario_id).title}**")
            st.markdown("\n".join(f"- {reason}" for reason in best.reasons))
            if st.button("Play it", type="primary"):
                _start_game(best.scenario_id)
    if st.button("Back to the library"):
        _go("home")


SCREENS = {"home": home, "briefing": briefing, "play": play, "accuse": accuse, "debrief": debrief}


def main() -> None:
    """Dispatch to the current screen."""
    st.set_page_config(page_title="Alibi", layout="wide")
    _html(_style())
    st.session_state.setdefault("screen", "home")
    if st.session_state.setdefault("code_stamp", CODE_STAMP) != CODE_STAMP:
        # A game started before a deploy holds objects of the old code: start afresh.
        st.session_state.code_stamp = CODE_STAMP
        if st.session_state.screen != "home":
            st.session_state.screen = "home"
            st.toast(
                "Alibi was just updated: please open your case again.", icon=":material/update:"
            )
    SCREENS[st.session_state.screen]()


main()
