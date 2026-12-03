# Discord bot

`app/discord_bot.py` plays Alibi in a Discord server with slash commands, on the same
engine, database and recommender as the Streamlit app. Each Discord user has their own
game; their record is stored as the player `discord-<user id>`.

| Command | Effect |
|---|---|
| `/cases` | The library, recommended case first, with your rating |
| `/play case` | Start a case (abandons the running one) and show the briefing |
| `/ask suspect question [clue]` | Question a suspect, optionally showing a clue you hold |
| `/notebook` | Your clues (with their ids), contradictions and key statements |
| `/accuse suspect clues` | Accuse, citing clues separated by commas; shows the verdict |
| `/rate stars [comment]` | Rate your last case from 1 to 5 |
| `/quit` | Abandon the running case |

Suspects, clues and cases autocomplete, and can also be typed as an id or any unambiguous
part of a name ("Hale", "music room").

## Setup

1. <https://discord.com/developers/applications>: New Application, then the "Bot" page:
   reset and copy the token. No privileged intent is needed (slash commands only).
2. Put it in `.env` as `DISCORD_TOKEN` (never commit it).
3. "OAuth2" page, "URL Generator": scopes `bot` and `applications.commands`, permission
   "Send Messages". Open the generated URL and add the bot to your server.
4. Run, from the repository root:

   ```bash
   python app/discord_bot.py
   ```

   The log shows "logged in as ..., 7 commands synced". Global slash commands can take a
   few minutes to appear in Discord the first time.

The bot uses the same settings as the app (`LLM_PROVIDER`, `OFFLINE`, `DB_PATH`...).
Each `/ask` costs one LLM request (two with a regeneration), shared with the Streamlit
app's daily quota.

## Design

`alibi/bot/games.py` (`GameDesk`) holds the games and returns the message to post; it does
not import Discord and is tested without a connection (`tests/test_discord_bot.py`).
`app/discord_bot.py` only maps commands to the desk. Engine calls block for seconds (LLM,
NLI), so each command defers its reply and runs in a worker thread, with one lock per
player: players are served in parallel, one player's commands in order.
