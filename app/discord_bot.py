"""Alibi on Discord: slash commands on top of `alibi.bot.games.GameDesk`.

Run from the repository root, with `DISCORD_TOKEN` in `.env` (setup in docs/discord.md):
    python app/discord_bot.py

Engine calls (LLM, NLI) block for seconds, so each command defers its reply and runs the
desk in a worker thread; the desk serialises the calls of one player.
"""

import asyncio
import logging
import sys
from collections.abc import Callable
from pathlib import Path

# Run as a script from the repository root: make the `alibi` package importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import discord  # noqa: E402
from discord import app_commands  # noqa: E402

from alibi.bot.games import GameDesk  # noqa: E402
from alibi.config import get_settings  # noqa: E402
from alibi.engine.factory import create_game, load_intent_classifier  # noqa: E402
from alibi.engine.game import GameEngine  # noqa: E402
from alibi.scenarios.loader import load_library  # noqa: E402
from alibi.scenarios.schema import Scenario  # noqa: E402
from alibi.storage.db import Database  # noqa: E402

logger = logging.getLogger("discord_bot")
MAX_CHOICES = 25  # Discord's limit for autocomplete suggestions


def build_desk() -> GameDesk:
    """Create the desk with the models loaded once for every game."""
    settings = get_settings()
    classifier = load_intent_classifier(settings)
    detector = None
    if settings.nli_enabled and not settings.offline:
        from alibi.nlu.contradiction import NLIContradictionDetector

        detector = NLIContradictionDetector(settings.nli_model)

    def start(scenario: Scenario) -> GameEngine:
        return create_game(scenario, settings, classifier=classifier, detector=detector)

    return GameDesk(Database(settings.db_path), load_library(), start)


def build_tree(desk: GameDesk) -> app_commands.CommandTree:
    """Discord client and its tree of game commands (the client is `tree.client`)."""
    client = discord.Client(intents=discord.Intents.default())
    tree = app_commands.CommandTree(client)

    async def run(interaction: discord.Interaction, action: Callable[[], str]) -> None:
        await interaction.response.defer(thinking=True)
        user_id = interaction.user.id

        def locked() -> str:
            with desk.lock(user_id):
                return action()

        try:
            text = await asyncio.to_thread(locked)
        except Exception:
            logger.exception("command failed for user %s", user_id)
            text = "Something went wrong on our side. Try again in a moment."
        await interaction.followup.send(text)

    def completer(kind: str) -> Callable:
        async def complete(interaction: discord.Interaction, current: str) -> list:
            options = desk.choices(interaction.user.id, kind)
            return [
                app_commands.Choice(name=name, value=key)
                for key, name in options.items()
                if current.lower() in name.lower() or current.lower() in key
            ][:MAX_CHOICES]

        return complete

    @tree.command(name="cases", description="List the cases, recommended one first")
    async def cases(interaction: discord.Interaction) -> None:
        await run(interaction, lambda: desk.cases(interaction.user.id))

    @tree.command(name="play", description="Start a case")
    @app_commands.autocomplete(case=completer("case"))
    async def play(interaction: discord.Interaction, case: str) -> None:
        await run(interaction, lambda: desk.play(interaction.user.id, case))

    @tree.command(name="ask", description="Question a suspect, optionally showing a clue")
    @app_commands.autocomplete(suspect=completer("suspect"), clue=completer("clue"))
    async def ask(
        interaction: discord.Interaction, suspect: str, question: str, clue: str | None = None
    ) -> None:
        await run(interaction, lambda: desk.ask(interaction.user.id, suspect, question, clue))

    @tree.command(name="notebook", description="Your clues, contradictions and key statements")
    async def notebook(interaction: discord.Interaction) -> None:
        await run(interaction, lambda: desk.notebook(interaction.user.id))

    @tree.command(name="accuse", description="Accuse a suspect, citing clues separated by commas")
    @app_commands.autocomplete(suspect=completer("suspect"))
    async def accuse(interaction: discord.Interaction, suspect: str, clues: str) -> None:
        await run(interaction, lambda: desk.accuse(interaction.user.id, suspect, clues))

    @tree.command(name="rate", description="Rate your last case from 1 to 5 stars")
    async def rate(
        interaction: discord.Interaction,
        stars: app_commands.Range[int, 1, 5],
        comment: str = "",
    ) -> None:
        await run(interaction, lambda: desk.rate(interaction.user.id, stars, comment))

    @tree.command(name="quit", description="Abandon the current case")
    async def quit_case(interaction: discord.Interaction) -> None:
        await run(interaction, lambda: desk.quit(interaction.user.id))

    @client.event
    async def on_ready() -> None:
        synced = await tree.sync()
        logger.info("logged in as %s, %d commands synced", client.user, len(synced))

    return tree


def main() -> None:
    """Start the bot."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    token = get_settings().discord_token
    if token is None or not token.get_secret_value():
        raise SystemExit("DISCORD_TOKEN is not set; see docs/discord.md")
    build_tree(build_desk()).client.run(token.get_secret_value(), log_handler=None)


if __name__ == "__main__":
    main()
