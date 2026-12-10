# Intent classifier

The router serves a hand-written canonical answer only when the player's message has an
investigative intent with enough confidence (`alibi/engine/router.py`). The intent also
feeds the input guard (`cheating`) and the notebook (`alibi/engine/notability.py`). A wrong
confident prediction is the worst error: the suspect gives the wrong canonical answer.

## Model

`alibi/nlu/intent_model.py`: the sentence-transformers encoder
`sentence-transformers/all-MiniLM-L6-v2` (Apache 2.0, 22M parameters, CPU) turns each
message into a normalised 384-dimension vector; a multinomial logistic regression maps it
to one of the 9 intents of `alibi/nlu/labels.py`. Its probability is the router's
confidence (threshold 0.5).

`create_game` and the evaluation scripts use the trained model when
`INTENT_MODEL_PATH` (default `models/intent.joblib`) exists, the keyword baseline
(`alibi/nlu/keyword_intent.py`) otherwise. The artefact is not versioned; rebuild it with
`python eval/train_intent.py` (about a minute on CPU, no LLM call). The artefact records a
fingerprint of `data/intents/train.yaml`; the Streamlit app retrains when it is missing or
was trained on other data, and reloads the scenarios when a scenario file changes, so a
deploy needs no reboot (#185).

## Data

- `data/intents/train.yaml`: 336 hand-written player messages, 30 to 50 per intent, with
  varied names, times and phrasings. Labelling rules are at the top of the file.
- `data/intents/hard.yaml`: 50 real questions asked by the detective agent in game
  transcripts, labelled by hand, never used for training. They are longer and often mix two
  topics ("Agnes, did you see anyone near the study or handling the brandy decanter around
  22:30?").

**Augmentation:** every training message is also copied with a generic addressee in front
("Madam, where were you?"). A first model without it sent almost every message starting
with a name ("Hugo, where were you at 22:30?") to `alibi_other` (questions about other
people), because the training messages never addressed the suspect by name while players
always do. The names are generic and do not appear in the scenarios.

## Protocol

Stratified 80/20 split of the training set (seed 0); regularisation strength chosen among
0.5 to 32 by 5-fold cross-validation on the training part (augmenting the training folds
only), C = 2 (`--c 2`, the value the deployed model uses; the cross-validation scores are
flat between 1 and 8); evaluation on the held-out part (73 messages) and on the hard set
(50); final fit on all 364 messages (728 with augmentation). Metrics:

- **coverage**: share of investigative messages predicted investigative with confidence
  >= 0.5, i.e. eligible for a canonical answer;
- **routed precision**: share of those whose intent is right.

## Results

| | Held-out: trained | Held-out: keywords | Hard: trained | Hard: keywords |
|---|---|---|---|---|
| Accuracy | **0.89** | 0.38 | **0.72** | 0.50 |
| Macro F1 | **0.88** | 0.40 | **0.68** | 0.50 |
| Coverage | **0.79** | 0.38 | 0.68 | **0.70** |
| Routed precision | **0.97** | 0.94 | **0.90** | 0.74 |

The trained model doubles the keyword accuracy on held-out messages. On the real questions
it is right 72 % of the time, and when it routes to a canonical answer it is right 90 % of
the time against 74 % for the keywords: fewer wrong canonical answers, at the cost of
slightly fewer canonical answers (the rest goes to the LLM, which is safe).

Before augmentation the hard-set accuracy was 0.61. Since the hard set revealed the
vocative problem, the hard-set numbers after the fix are somewhat optimistic; the held-out
numbers are not affected.

## Motive and relationship questions (#130)

The second detective run ([evaluation](evaluation.md)) asked many more questions about
motives and the victim, and most of them fell under the routing threshold, so the canonical
answers that give the motive clues were never served. The training set had few of the
detective's phrasings: "who do you think had a reason to want him dead?", "how did you get
on with...?", the victim named by a title ("the professor", "the colonel"). 28 such
messages were added (generic names only), and 5 real motive questions from that run were
added to the hard set.

| Hard set (49 questions), C = 2 | Before | After |
|---|---|---|
| Accuracy | 0.71 | 0.71 |
| Macro F1 | 0.68 | 0.68 |
| Coverage | 0.60 | **0.65** |
| Routed precision | 0.88 | **0.89** |

| Question (final model) | Before | After |
|---|---|---|
| "Who do you think had a reason to want Professor Penn dead, Noor?" | motive 0.43 | motive **0.83** |
| "How did you get on with Viktor Lang?" | relationship 0.44 | relationship **0.65** |
| "Noor, how did you get on with the professor?" | relationship 0.23 | relationship **0.57** |

More real questions reach a canonical answer, without more wrong ones. The second table is
optimistic: the new training messages were written after reading those questions. A
higher C (8) raises coverage to 0.84 but drops routed precision to 0.83, i.e. more wrong
canonical answers, so C stays at 2.

## The night of the murder (#166)

In the fourth detective run ([evaluation](evaluation.md)) the agent lost the Blackwood case
twice because "Tom, what were you doing around 22:30 on the night Sir Edmund died?" scored
`whereabouts` 0.496, just under the threshold: the LLM answered instead of the canonical
answer that gives the foxglove clue. The training set asked "where were you at 22:30?" but
never tied the time to "the night X died". 12 such messages were added (other names, times
and verbs; the hard-set question itself is not in the training set).

| C = 2 | Held-out before | Held-out after | Hard before | Hard after |
|---|---|---|---|---|
| Accuracy | 0.84 | **0.87** | 0.71 | 0.71 |
| Macro F1 | 0.83 | **0.87** | 0.68 | 0.68 |
| Coverage | **0.73** | 0.70 | 0.65 | **0.67** |
| Routed precision | 0.97 | 0.97 | **0.89** | 0.86 |

| Question (final model) | Before | After |
|---|---|---|
| "Tom, what were you doing around 22:30 on the night Sir Edmund died?" (first clause) | whereabouts 0.50 | whereabouts **0.66** |

The held-out split is redrawn when the data changes, so its small moves are noise. On the
hard set one more question is routed and none of the routed errors is a false
`whereabouts` (they are the confusions listed below), so the new messages do not pull other
intents towards `whereabouts`. The second table is optimistic: the new messages were
written after reading that question.

## Whereabouts without a time (#171)

In the fifth detective run the agent asked "Mr. Reed, where were you on the night of Sir
Edmund's death, and did you notice anything unusual around the house?". The first clause
scored `whereabouts` 0.35: no time is given, and "death" appeared mostly in motive examples
("who benefits from his death?"). The question was added to the hard set (50 questions),
then 16 training messages about the night of the murder without a time ("where were you
on the night of the colonel's death?", "walk me through your evening...").

| C = 2 | Held-out before | Held-out after | Hard (50) before | Hard (50) after |
|---|---|---|---|---|
| Accuracy | 0.87 | **0.89** | 0.72 | 0.72 |
| Macro F1 | 0.87 | **0.88** | 0.68 | 0.68 |
| Coverage | 0.70 | **0.79** | 0.66 | **0.68** |
| Routed precision | 0.97 | 0.97 | 0.86 | **0.90** |

| Question (final model) | Before | After |
|---|---|---|
| "where were you on the night of Sir Edmund's death" (first clause) | whereabouts 0.35 | whereabouts **0.57** |

The question now reaches the canonical answer, but only just above the threshold; more
messages written for it would fit this one question rather than the intent, so the set
stops here. Motive questions that mention a death still go to `motive`. As before, the
question table is optimistic; "who benefits from Sir Edmund's death?" still scores motive 0.64.

## Remaining errors (hard set)

- Questions that mention another person while asking about the suspect ("where were you
  at 22:15 when Clara claims...") still go to `alibi_other` (2 of 12 `whereabouts`).
- Accusations phrased as questions about an object ("did you take the pistol and tamper
  with it?") go to `object_evidence`.
- Messages that mix two topics have no single right answer; a multi-label model or a
  per-clause split would be the next step.
