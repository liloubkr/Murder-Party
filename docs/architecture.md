# Architecture

## Processing of one player message

```
player message
 -> input_guard         detect cheating / prompt injection (log + in-character refusal)
 -> intent_classifier   label + confidence
 -> evidence check      did the player present evidence? -> engine may break a planned lie
 -> router
      key-clue intent AND canonical answer AND unlock conditions met
        -> canonical answer (optional short in-character rephrase)
      otherwise
        -> suspect agent: persona + own knowledge + statement ledger + rolling memory
           ONE LLM call, JSON output {"reply": str, "claims": [str]}
 -> output_guard        block leaks (culprit identity, forbidden facts)
 -> consistency         NLI: new claims vs sheet + this suspect's ledger
      accidental contradiction -> regenerate once -> safe fallback line
      planned contradiction    -> keep, flag as clue in notebook
 -> statement ledger    store accepted claims (re-injected next turns)
 -> game_engine         notebook, discovered clues, phase, confession gate
 -> storage             log turn + guard / consistency decisions (SQLite)
```

## Layout

| Path | Responsibility |
|---|---|
| `app/streamlit_app.py` | UI only, calls the engine API |
| `alibi/config.py` | Settings from environment |
| `alibi/llm/` | Provider-agnostic client, retries, disk cache |
| `alibi/scenarios/` | Scenario schema, loader, library |
| `alibi/agents/` | Suspect prompt building, persona, rolling memory |
| `alibi/engine/` | Game state, turn pipeline, confessions, statement ledger, consistency |
| `alibi/guards/` | Input and output guards |
| `alibi/nlu/` | Intent classifier and NLI contradiction detector |
| `alibi/recsys/` | Scenario recommendation |
| `alibi/storage/` | SQLite repository |
| `scenarios/` | Game content (YAML) |
| `data/` | Labelled intents and NLI evaluation pairs |
| `eval/` | Detective agent, attack battery, evaluation scripts |
| `gen/` | Optional scenario generation pipeline |
| `models/` | Trained artefacts (not versioned, rebuilt by script) |

## Contracts between modules

| Contract | File | Used by |
|---|---|---|
| Scenario format | `alibi/scenarios/schema.py` | loader, engine, agents, recommender |
| Intent labels | `alibi/nlu/labels.py` | scenario schema, intent classifier, router |
| Chat client | `alibi/llm/base.py` (`ChatClient`), `alibi/llm/fake.py` | suspect agents, detective agent, tests |
| Game session | `alibi/engine/api.py` (`GameSession`), `alibi/engine/fake.py` | Streamlit, Discord, evaluation scripts |

Front-ends only talk to a `GameSession`. Until the real engine is ready they can use
`FakeGameSession`, which needs no LLM and reveals a clue on every second question.

Clue discovery is explicit in the scenario file: a clue is `initial` or listed in the
`reveals` field of a canonical answer, so the loader can check that every clue required for
the confession is reachable.

Evidence is shown with a message: `ask(suspect_id, message, evidence=clue_id)`. The clue
must already be in the notebook. If it is listed in the `breaks_on` of one of the suspect's
active lies, the engine breaks the lie: the reply is the scenario's `admission`, the
notebook gets a `contradiction` entry, and canonical answers tagged with that `lie` are no
longer served. A clue listed in a secret's `reveal_if` lets the suspect tell that secret.

Front-ends start a real game with `alibi.engine.factory.create_game(scenario)`, which reads
the provider settings from the environment.

Consistency: every new LLM claim is scored against what the suspect has said (active lie
claims, admissions, the last 40 ledger claims) by a `ContradictionDetector`
(`alibi/nlu/base.py`). Ledger claims superseded by an admission are planned contradictions
and are skipped. Sheet facts written in the third person are not compared: NLI models
misjudge them (see `docs/nli.md`). An accidental contradiction, an output-guard violation
or an unparseable reply triggers one regeneration with feedback, then the fallback line.

Notebook: every claim goes to the statement ledger, but only notable ones get a notebook
line (`alibi/engine/notability.py`): canonical answers, answers to investigative questions,
and claims with a time, another person's name or a clue already found. Admissions appear
once, as `contradiction` entries.
