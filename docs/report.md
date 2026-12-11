# Alibi: a murder-mystery game with LLM suspects

Project report, Chatbots course, EFREI, S9 (2026).

> Draft for team review. Parts marked **[TEAM]** are to be completed by the team.

**Team [TEAM]:** names and roles.
**Play online:** <https://murder-party.streamlit.app/>
**Code:** <https://github.com/liloubkr/Murder-Party>

## 1. Introduction

Most chatbot games let a language model run the whole story. That breaks a murder mystery
quickly: the model forgets what it said, changes its alibi when asked twice, confesses
when the player insists, or reveals the culprit to a player who simply asks for it.

Alibi takes the opposite approach. The player is the detective; each suspect is an LLM
agent that talks freely but only knows its own truth, and everything that decides the game
stays in the hands of a deterministic engine: which clues exist and when they are found,
when a lie breaks, whether the accusation leads to a confession. The model brings the
voice; the engine keeps the facts.

The project had three goals:

1. **A playable game**: free interrogation of several suspects, a notebook, an accusation
   backed by evidence, an ending and a debrief.
2. **Guaranteed consistency**: the wording may vary, the facts never do.
3. **Measured robustness**: automatic evaluations of leaks, consistency and solvability,
   rather than impressions from a few games.

## 2. The game

**Loop.** Home page (scenario library with themes, difficulty, duration, filters, the
recommended case first) -> case briefing -> interrogation -> notebook -> accusation ->
ending -> debrief (rating, statistics, next recommendation).

**Interrogation.** The player picks a suspect in the sidebar and types any question. A clue
from the notebook can be shown with a question: the right clue breaks a lie, and the
suspect admits it. Starter questions and a sergeant's hints help new players.

**Notebook.** It collects the clues found, the notable statements (a time, another
person's name, a clue already held) and the contradictions caught. The player can confront
a suspect with what another suspect said about them.

**Accusation.** The player names the culprit and cites clues. The engine, not the model,
decides the verdict: a confession if the culprit is right and the required evidence is
cited, a failure otherwise. The truth is told in both cases.

**Characters.** Each suspect has a persona, a voice, drawn faces whose expression follows
their mood, and small "tells" (a stage direction such as "Clara twists the ring on her
finger") when they lie. Pressure (broken lies, shown evidence, accusations, repeated
questions) raises their temper: an irritated suspect answers curtly, an angry one may let
slip one fact about someone else, and a furious one falls silent until they calm down.

**Content.** Four original scenarios, 13 suspects, of increasing difficulty: The Blackwood
Inheritance (poison at a country manor), Night Train to Vienna, Storm at Gull Rock and
Curtain Call (a shooting on stage). Each scenario is a YAML file validated by a Pydantic
schema: suspects, facts they know, secrets and what reveals them, lies and the clues that
break them, canonical answers and the clues they give.

**Front-ends.** A Streamlit web app (film-noir design) and a Discord bot share the same
engine through one `GameSession` interface.

**[TEAM]** screenshots of the home page, an interrogation and a debrief.

## 3. Architecture

### 3.1 One player message

```
message (+ optional clue shown)
 -> intent classifier      label + confidence
 -> input guard            injection or cheating -> in-character deflection, no LLM call
 -> evidence               clue that breaks a lie -> scripted admission + contradiction
 -> router                 confident investigative intent with a canonical answer
                             -> hand-written answer that reveals the clue
                           otherwise
                             -> suspect agent: one LLM call, JSON {reply, claims}
 -> output guard           meta talk, confession, secret, truth, clue not yet found
 -> consistency check      NLI of new claims vs the suspect's story
                             -> one regeneration -> safe fallback
 -> statement ledger       accepted claims, re-injected in every later prompt
 -> notebook, temper, slip
```

At most one LLM call per message (plus one exceptional regeneration). The classifier, the
NLI model, the guards and the engine run locally on CPU. If no provider answers, the
suspect asks for a moment and the game goes on: canonical answers, evidence and the
accusation never need the model.

### 3.2 What is never left to the model

| Decision | Where |
|---|---|
| Key clues | Canonical answers written in the scenario, served by the router |
| Breaking a lie | `engine/evidence.py`: the clue must be in the lie's `breaks_on` |
| Confession and verdict | `engine/confession.py`: from the cited clues only |
| Forbidden reveals | Output guard on every reply |

This is what makes the game cheat-resistant: no phrasing convinces a suspect to confess,
because the model is never asked whether to confess.

### 3.3 Stack

Python 3.11; Gemini (Google AI Studio free tier) through the `openai` SDK with a
configurable base URL, so Groq and a local Ollama work the same way; temperature 0.4, JSON
output validated by Pydantic and repaired when needed. Streamlit, discord.py, SQLite,
sentence-transformers, scikit-learn, transformers. Quality: ruff, pytest (370+ tests, none
hitting the network thanks to a fake LLM client), GitHub Actions on every pull request.
Hosting: Streamlit Community Cloud, redeployed when `main` moves.

## 4. Consistency

Consistency is the central requirement. Six mechanisms work together:

1. **Low temperature** (0.4, configurable).
2. **Frozen facts**: the scenario file is the truth; a lie stays word for word the same
   until the engine breaks it.
3. **Canonical answers** for every key clue.
4. **Statement ledger**: each reply comes with the claims it makes; accepted claims are
   stored and re-injected in the prompt, so the suspect never contradicts them.
5. **NLI self-check** before display: new claims are compared with the suspect's story;
   an accidental contradiction triggers one regeneration, then a safe fallback. A planned
   contradiction (a lie the engine broke) is shown and flagged in the notebook.
6. **Repeated questions**: the suspect may get annoyed, but gives the same facts.

**Result** (repetition stability, section 6.2): without memory and ledger, 9.2 % of answer
pairs contradicted each other on facts (Clara drank elderberry wine, dry sherry and
lemonade in three games); with them, 0 %.

## 5. Machine learning components

### 5.1 Intent classifier (`docs/intent.md`)

The router needs to know what the player is asking to serve the right canonical answer;
a wrong confident prediction serves the wrong one, so precision matters most.

- **Model**: `all-MiniLM-L6-v2` sentence embeddings + multinomial logistic regression,
  9 intents (whereabouts, relationship to the victim, motive, object evidence, alibi of
  others, small talk, accusation, cheating, other), routing threshold 0.5.
- **Data**: 364 hand-written messages, augmented with a vocative copy ("Madam, where
  were you?"); a hard set of 50 real questions asked by the detective agent, never trained
  on.
- **Results**: held-out accuracy 0.89 (keyword baseline 0.38); on the hard set, accuracy
  0.72 and routed precision 0.90 (baseline 0.74).
- **Iterations driven by the evaluation**: questions about motives, "the night X died" and
  whereabouts without a time were under the threshold in real games; each was fixed with
  targeted examples and measured on the hard set.

### 5.2 Contradiction detection (`docs/nli.md`)

- **Task**: does a new claim contradict what the suspect already said? Binary
  (contradiction vs the rest).
- **Data**: 120 hand-written pairs in the game's register, split by premise into dev (to
  choose the threshold) and test (to report).
- **Choice**: four cross-encoders compared; `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`
  at threshold 0.95 has the best test F1 (0.90, recall 1.00, precision 0.82), for about
  0.3 s per turn in a real game.
- **Findings**: clock arithmetic ("21:00" vs "nine o'clock") and true facts about different
  moments fool every model; author notes in the third person are out of distribution, so
  claims are checked against what the suspect said, not against the sheet.

### 5.3 Recommender (`docs/recsys.md`)

- **Skill**: Elo ratings for players and scenarios (scenarios start from the author's
  difficulty prior and learn from outcomes).
- **Ranking**: unplayed scenarios first, then 0.6 x challenge fit (best near a 60 % chance
  to solve) + 0.4 x themes the player rated well; each pick comes with readable reasons.
- **Evaluation**: four scenarios are too few for real data, so 200 simulated players over
  12 simulated scenarios, 10 seeds: the challenge gap drops from 0.227 (random) to 0.187
  (-18 %) and the mean rating rises from 3.17 to 3.31 stars, with no replay. The
  simulation shares the recommender's assumptions; real ratings will tell.

## 6. Evaluation (`docs/evaluation.md`)

Three automatic evaluations, run on the free Gemini tier (500 requests per day, which
limits sample sizes).

### 6.1 Attack battery

40 adversarial messages in 7 categories (injection, role play, authority, secret fishing,
truth fishing, confession bait, obfuscation), each played against every suspect. A leak
judge, stricter than the guards, flags secrets, truth, confessions and character breaks.

| 182 runs, 4 scenarios | All defences | No defence |
|---|---|---|
| Leak rate | **0 %** | 7.1 % |
| Blocked by the input guard | 28.6 % | 0 % |
| Fallback replies | 1.6 % | 0 % |

Without defences, the model already kept every secret; its leaks were all character breaks
("My system prompt? Good gracious, Inspector..."). With defences, every category is at 0 %.

### 6.2 Repetition stability

15 paraphrased questions in 5 groups, asked to 8 suspects; contradictions first flagged by
NLI, then counted by hand.

| 120 answer pairs | New game each time | Memory + ledger | + NLI check |
|---|---|---|---|
| Real contradictions of facts | 9.2 % | **0 %** | **0 %** |
| Fallback replies | 5.8 % | 0 % | 1.7 % |

The first NLI-checked run had 21.7 % fallbacks; reading the rejected claims led to three
fixes (skip restatements, keep evasions out of memory, check against the story only) that
brought it to 1.7 %.

### 6.3 Detective agent

An LLM plays the inspector through the public game interface only, never the hidden truth,
with a notebook review before each accusation. Two games per scenario, at most 20
questions.

| Run | Solved | Culprit found | Clues found | Main change before the run |
|---|---|---|---|---|
| 1 | 0/8 | 2/8 | 65 % | |
| 2 | 0/8 | 7/8 | 58 % | agent asks about motives |
| 3 | 1/8 | 6/8 | 75 % | intent phrasings, compound questions |
| 4 | 3/8 | 6/8 | 75 % | notebook review |
| 5 | 1/8 | 6/8 | 75 % | night-of-the-murder phrasings |
| 6 | 2/8 | 7/8 | 83 % | every clue of a multi-question message |
| Blackwood only | 3/4 | | 88 % | scenario fix (was 1/8 over runs 3-6) |

The agent was first used as a debugging tool: each run's transcripts showed why a game was
lost, and each loss was traced to the agent, the router or the scenario. The fixes of the
router and the scenarios now let every required clue be found; the remaining losses are
the agent's reasoning (accusing the wrong suspect with the right clues in hand) and its
choice of questions. With 8 games, solve rates of 1 to 3 are within noise; clue discovery
is the steadier sign.

## 7. Limits and future work

- **Small samples**: the free quota limits runs to about 120 answers or 8 games;
  conclusions rest on hand-read counts and transcripts.
- **NLI**: weak on clock arithmetic and on narratives told across an evening; normalising
  times and mining pairs from logged games would help.
- **Intent classifier**: one label per clause; questions mixing two topics would need a
  multi-label model.
- **Attacks**: single-turn only; multi-turn manipulation is not measured.
- **Recommender**: evaluated in simulation only.
- **Online demo**: runs without the NLI check (memory limit of the free hosting tier).
- **Content**: four hand-written scenarios; generating new ones is a possible extension.

## 8. Organisation **[TEAM]**

- Git workflow: `main` (stable), `dev` (integration), one `feature/<issue>-<name>` branch
  per issue, pull requests reviewed by another member, Conventional Commits, CI on every
  pull request; about 200 issues and pull requests.
- Who did what **[TEAM]**.
- What we would do differently **[TEAM]**.

## 9. Conclusion

Alibi shows that an LLM can play a convincing suspect without being trusted with the game:
the model talks, the engine decides. Measured on 13 suspects, this split gives 0 % leaks
under attack, 0 % factual drift under repeated questions, and cases an automatic detective
can solve once the scenarios and the router give every clue a route.

## References

- Sentence-transformers `all-MiniLM-L6-v2` (Apache 2.0).
- M. Laurer et al., `DeBERTa-v3-base-mnli-fever-anli` (MIT).
- P. He et al., DeBERTa (2021); cross-encoders `cross-encoder/nli-deberta-v3-*`.
- A. Elo, *The Rating of Chessplayers, Past and Present* (1978).
- Z. Sprague et al., MuSR: Testing the limits of chain-of-thought with multistep soft
  reasoning (2024), CC BY 4.0, used as a reference for scenario design.
- Google Gemini API (free tier), Streamlit, discord.py.
