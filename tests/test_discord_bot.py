import importlib.util
from pathlib import Path

import pytest

from alibi.bot.games import DISCORD_LIMIT, GameDesk, _match
from alibi.config import Settings
from alibi.engine.factory import create_game
from alibi.scenarios.loader import load_library
from alibi.scenarios.schema import Scenario
from alibi.storage.db import Database

USER = 42


@pytest.fixture
def desk(tmp_path: Path) -> GameDesk:
    settings = Settings(
        offline=True, nli_enabled=False, intent_model_path=tmp_path / "missing.joblib"
    )

    def start(scenario: Scenario):
        return create_game(scenario, settings)

    return GameDesk(Database(tmp_path / "alibi.db"), load_library(), start)


def test_match_by_id_or_unambiguous_name() -> None:
    options = {"agnes": "Agnes Hale", "hugo": "Hugo Pratt", "tom": "Tom Reed"}
    assert _match("hugo", options) == "hugo"
    assert _match("Hale", options) == "agnes"
    assert _match("  REED ", options) == "tom"
    assert _match("a", options) is None  # ambiguous
    assert _match("zoe", options) is None
    assert _match("", options) is None


def test_full_game_on_discord_desk(desk: GameDesk, tmp_path: Path) -> None:
    assert "not on a case" in desk.ask(USER, "agnes", "Hello?")
    listing = desk.cases(USER)
    assert "(recommended)" in listing and "`curtain-call`" in listing

    briefing = desk.play(USER, "Blackwood")
    assert briefing.startswith("**The Blackwood Inheritance**")
    assert "Agnes Hale (Housekeeper)" in briefing

    reply = desk.ask(USER, "Hale", "Where were you this evening?")
    assert reply.startswith("**Agnes Hale:**") and "New clue: Locked music room" in reply
    assert "New clue: Cut foxgloves" in desk.ask(USER, "tom", "Where were you at half past ten?")
    assert "You hold no clue" in desk.ask(USER, "clara", "Explain.", clue="receipt")
    admission = desk.ask(USER, "clara", "Explain this.", clue="music room")
    assert "I was not playing" in admission and "Contradiction noted" in admission
    notebook = desk.notebook(USER)
    assert "`clue_piano`" in notebook and "Contradiction:" in notebook
    assert set(desk.choices(USER, "suspect")) == {"clara", "agnes", "hugo", "tom"}
    assert "clue_foxglove" in desk.choices(USER, "clue")

    assert "Cite only clues" in desk.accuse(USER, "clara", "piano, poison")
    verdict = desk.accuse(USER, "Clara", "music room, foxgloves")
    assert verdict.startswith("**Case closed.")
    assert "Your rating: 1" in verdict
    assert "not on a case" in desk.notebook(USER)

    assert desk.rate(USER, 9) == "Give 1 to 5 stars."
    assert desk.rate(USER, 5, "Lovely").startswith("Thank you")
    db = Database(tmp_path / "alibi.db")
    [game] = db.history(db.player(f"discord-{USER}").id)
    assert game.outcome == "solved" and game.questions == 3 and game.stars == 5


def test_quit_and_unknown_case(desk: GameDesk) -> None:
    assert desk.quit(USER) == "You are not on a case."
    assert "No case matches" in desk.play(USER, "atlantis")
    desk.play(USER, "night-train")
    assert desk.quit(USER).startswith("Case abandoned")
    assert desk.rate(USER, 4) == "Finish a case before rating it."


def test_replies_fit_in_a_discord_message(desk: GameDesk) -> None:
    desk.play(USER, "curtain-call")
    assert len(desk.ask(USER, "ivy", "x" * 990)) <= DISCORD_LIMIT


@pytest.mark.skipif(importlib.util.find_spec("discord") is None, reason="discord.py missing")
def test_discord_client_registers_the_commands(desk: GameDesk) -> None:
    path = Path(__file__).resolve().parents[1] / "app" / "discord_bot.py"
    spec = importlib.util.spec_from_file_location("discord_bot", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tree = module.build_tree(desk)
    names = {command.name for command in tree.get_commands()}
    assert names == {"cases", "play", "ask", "notebook", "accuse", "rate", "quit"}
