# Alibi

A murder-mystery chatbot game. You are the detective: interrogate suspects in free conversation,
cross-check their statements, collect clues in your notebook, then accuse the culprit with
evidence. Each suspect is an LLM agent that only knows its own truth; confessions, key clues and
forbidden reveals are controlled by the game engine, not by the model. After each case, a
recommender suggests the next scenario matched to your skill and tastes.

**Play online:** <https://murder-party.streamlit.app/>

## Requirements

- Python 3.11
- A free [Google AI Studio](https://aistudio.google.com/apikey) (Gemini) API key, or a free [Groq](https://console.groq.com) key, or a local [Ollama](https://ollama.com) install

## Installation

```bash
git clone https://github.com/liloubkr/Murder-Party.git
cd Murder-Party
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
cp .env.example .env   # then fill in the values
```

## Configuration

| Variable | Role |
|---|---|
| `LLM_PROVIDER` | `gemini` (default), `groq` or `ollama` |
| `GEMINI_API_KEY` / `GROQ_API_KEY` | API key of the chosen provider (secret) |
| `GEMINI_MODEL` / `GROQ_MODEL` / `OLLAMA_MODEL` | Exact model identifiers |
| `OLLAMA_BASE_URL` | Default `http://localhost:11434/v1` |
| `LLM_TEMPERATURE` | 0.3-0.5 recommended (default 0.4) |
| `LLM_TIMEOUT_SECONDS` | Request timeout (default 30) |
| `MAX_REGENERATIONS` | Regenerations after an accidental contradiction (default 1) |
| `LLM_FALLBACKS` | Optional `provider:model` list tried in order when the provider fails (e.g. `gemini:other-model,ollama:llama3.1:8b`) |
| `LLM_CACHE` / `LLM_CACHE_DIR` | Disk cache of LLM answers (`on` in dev/tests, `off` in demo) |
| `DB_PATH` | SQLite database file |
| `INTENT_MODEL_PATH` | Trained intent classifier, built by `python eval/train_intent.py` (keyword baseline if missing) |
| `NLI_ENABLED` | Contradiction check of new claims (default `on`; the model is downloaded once, about 0.7 GB) |
| `DISCORD_TOKEN` | Discord bot token, only for `app/discord_bot.py` (secret) |
| `OFFLINE` | `on`: no LLM call, suspects give a fixed reply outside canonical answers (UI work without quota) |
| `NLI_MODEL` / `NLI_THRESHOLD` | NLI cross-encoder and contradiction threshold, chosen by `eval/tune_nli.py` |
| `NLI_CHECK_LEDGER` | Also check new claims against everything the suspect already said, not only its story (default `off`, see `docs/evaluation.md`) |

## Usage

```bash
python eval/train_intent.py        # once: builds the intent classifier (about a minute, CPU)
streamlit run app/streamlit_app.py
```

Enter a detective name, pick a case (the recommended one comes first), read the briefing,
then question the suspects: choose one in the sidebar and type your questions. Select a clue
under the chat to show it with your next question; the right clue can break a lie. Your
notebook (sidebar) keeps the clues, the key statements and the contradictions. When you are
ready, make an accusation: name the culprit and cite the clues that prove it. The debrief
tells the truth, updates your rating and recommends the next case.

To try the interface without any LLM call, set `OFFLINE=on` (and `NLI_ENABLED=off` to skip
the NLI model download): suspects then give a fixed reply outside the canonical answers.

Game data stays local in `DB_PATH` (SQLite).

To play on Discord instead, see `docs/discord.md` (`python app/discord_bot.py`).

## Online demo

The app is published at <https://murder-party.streamlit.app/> on Streamlit Community
Cloud, which redeploys it whenever `main` moves; see `docs/deploy.md` for the setup.
The online version runs without the NLI consistency check (memory limit of the free tier).

## Before a demo

1. Do not run the evaluation scripts on the demo day: they use the free daily quota
   (Gemini: 500 requests per day per model; a game uses about 30 to 50).
2. Check every configured provider (one request each):
   ```bash
   python -m alibi.llm.health
   ```
   It reports, per provider, `OK` with the latency, or the reason it fails (key rejected,
   unknown model, daily quota exhausted and when it resets, provider unreachable).
3. Set `LLM_FALLBACKS` to a second model or a local Ollama, so that the game switches over
   if the primary provider fails.

If no provider answers during a game, the suspect says it needs a moment and the game goes
on: canonical answers, evidence and the accusation keep working without the LLM.

## Development

```bash
ruff check . && ruff format --check . && pytest
```

Branches: `main` (stable), `dev` (integration), `feature/<issue>-<short-name>` (one per issue).
Open pull requests against `dev`.

## Credits

The three game scenarios in `scenarios/` are original. Any scenario adapted from MuSR (Sprague et al., 2024, CC BY 4.0) must say so in its `source` field.
