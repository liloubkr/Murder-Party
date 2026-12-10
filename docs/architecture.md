# Architecture

## Processing of one player message

`GameEngine.ask(suspect_id, message, evidence=None)` (`alibi/engine/game.py`):

```
player message (+ optional clue shown)
 -> validation          1 to 1000 characters, known suspect, clue already in the notebook
 -> intent classifier   label + confidence (trained model, keyword baseline if missing)
 -> input guard         injection patterns or confident `cheating` intent
                        -> in-character deflection, no LLM call, nothing remembered
 -> temper              suspect silenced by anger and no clue shown
                        -> silent reply, no LLM call, nothing remembered
 -> shown evidence      clue in a lie's `breaks_on` -> the engine breaks the lie:
                        reply = scripted admission, `contradiction` in the notebook
 -> router              investigative intent, confident, canonical answer for it,
                        `unlock` clues held, its clues not all held yet; a message
                        asking several questions is also classified per question
                        and every answer with a new clue is served, in order
                          -> hand-written canonical answer (may reveal clues)
                        otherwise
                          -> suspect agent: own sheet + statement ledger + rolling memory
                             ONE LLM call, JSON {"reply": str, "claims": [str]}
 -> output guard        meta, confession, secret, truth, clue not found yet
 -> consistency         NLI: new claims vs the suspect's story (active lies, admissions);
                        repeats of accepted claims skipped; ledger only if NLI_CHECK_LEDGER
                        rejected -> one regeneration with feedback -> fallback
                        (one of several evasive lines, never twice in a row)
 -> statement ledger    every accepted claim, re-injected in later prompts
 -> notebook            clues, notable statements, contradictions
 -> temper              pressure raises it: broken lie +2, clue shown +1,
                        accusation +1.5, repeated question +1; -1 every 30 s;
                        irritated from 1.5, angry from 5, silent at 10 until
                        below 8 (`engine/temper.py`, games only)
 -> slip                angry, once per bout: one unsaid fact of the sheet naming
                        another suspect is added to the reply, never one that repeats
                        a clue-revealing canonical answer (`engine/slip.py`)
```

If no LLM provider answers (`FailoverClient` tries each configured provider), the suspect
asks for a moment and the game goes on: canonical answers, evidence and the accusation
never need the LLM. `accuse()` ends the game; the confession gate (`engine/confession.py`)
decides the verdict from the cited clues, never the LLM.

## Layout

| Path | Responsibility |
|---|---|
| `alibi/config.py` | Settings from the environment and `.env` |
| `alibi/llm/` | Provider-agnostic client (Gemini, Groq, Ollama), retries, disk cache, failover, health check, fake client |
| `alibi/scenarios/` | Scenario schema and loader (cross-reference and discoverability checks) |
| `alibi/agents/` | Suspect prompt, rolling memory, JSON reply parsing |
| `alibi/engine/` | Turn pipeline, router, evidence, consistency, ledger, notebook, confession gate, factory |
| `alibi/guards/` | Input and output guards |
| `alibi/nlu/` | Intent labels and classifiers, NLI contradiction detector, their evaluation helpers |
| `alibi/recsys/` | Elo ratings, recommender, database glue |
| `alibi/storage/` | SQLite repository: players, games, turns, ratings |
| `alibi/ui/` | Display rules shared by the front-ends (cards, filters, notebook sections) |
| `alibi/bot/` | Discord game desk, independent of the Discord library |
| `alibi/evaluation/` | Attack battery, leak judge, stability test, detective agent, recommender simulation |
| `app/streamlit_app.py` | Streamlit front-end |
| `app/discord_bot.py` | Discord front-end (slash commands) |
| `scenarios/` | The three game scenarios (YAML) |
| `data/` | Labelled intents, NLI pairs, attacks, stability questions |
| `eval/` | Training and evaluation scripts; results in `eval/results/` (not versioned) |
| `models/` | Trained intent classifier (not versioned, rebuilt by `eval/train_intent.py`) |
| `.github/workflows/` | CI: lint and tests on every pull request |

## Contracts between modules

| Contract | File | Used by |
|---|---|---|
| Scenario format | `alibi/scenarios/schema.py` | loader, engine, agents, recommender |
| Intent labels | `alibi/nlu/labels.py` | scenario schema, classifiers, router, guards |
| Chat client | `alibi/llm/base.py` (`ChatClient`), `alibi/llm/fake.py` | suspect agents, detective agent, tests, offline mode |
| Game session | `alibi/engine/api.py` (`GameSession`) | Streamlit, Discord, evaluation scripts |
| Intent classifier | `alibi/nlu/base.py` (`IntentClassifier`) | engine, input guard |
| Contradiction detector | `alibi/nlu/base.py` (`ContradictionDetector`) | consistency check, stability metric |

Front-ends only talk to a `GameSession` started by
`alibi.engine.factory.create_game(scenario)`, which reads the settings, loads the trained
intent classifier if present and the NLI model if enabled. With `OFFLINE=on` it uses a
fixed-reply client: the whole engine runs without any LLM (UI work, tests). Front-ends
store turns and outcomes themselves (`alibi/storage/db.py`) and update the ratings with
`alibi.recsys.service.record_result`.

## Key mechanisms

**Clue discovery** is explicit in the scenario file: a clue is `initial` or listed in the
`reveals` field of a canonical answer, so the loader computes which clues can be found and
rejects a scenario whose required clues or lie-breaking clues cannot.

**Evidence** is shown with a message: `ask(suspect_id, message, evidence=clue_id)`. If the
clue is in the `breaks_on` of one of the suspect's active lies, the engine breaks the lie:
the reply is the scenario's `admission`, the notebook gets a `contradiction` entry, and
canonical answers tagged with that `lie` are no longer served. A clue in a secret's
`reveal_if` lets the suspect tell that secret.

**Canonical answers** are served once per clue: when the player already holds every clue
an answer reveals, the LLM answers follow-up questions instead, with the canonical text in
its ledger. Answers that reveal no clue (fixed statements) are always served.

**Consistency**: every new LLM claim is scored against what the suspect has said (active
lie claims, admissions, the last 40 ledger claims) by the NLI cross-encoder
(`docs/nli.md`). Ledger claims superseded by an admission are planned contradictions and
are skipped. Sheet facts written in the third person are not compared, NLI models misjudge
them.

**Notebook**: every claim goes to the ledger, but only notable ones get a notebook line
(`alibi/engine/notability.py`): canonical answers and claims with a time, another person's
name or a clue already found.

## Further reading

| Document | Topic |
|---|---|
| `docs/nli.md` | NLI model choice and threshold |
| `docs/intent.md` | Intent classifier: data, protocol, results |
| `docs/recsys.md` | Recommender and its simulation |
| `docs/evaluation.md` | Attack battery, stability test, detective agent |
| `docs/deploy.md` | Online demo on Streamlit Community Cloud |
| `docs/discord.md` | Discord bot |
