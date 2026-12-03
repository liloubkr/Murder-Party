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
`python eval/train_intent.py` (about a minute on CPU, no LLM call).

## Data

- `data/intents/train.yaml`: 310 hand-written player messages, 30 to 40 per intent, with
  varied names, times and phrasings. Labelling rules are at the top of the file.
- `data/intents/hard.yaml`: 44 real questions asked by the detective agent in game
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
only), C = 2; evaluation on the held-out part (62 messages) and on the hard set (44); final
fit on all 310 messages (620 with augmentation). Metrics:

- **coverage**: share of investigative messages predicted investigative with confidence
  >= 0.5, i.e. eligible for a canonical answer;
- **routed precision**: share of those whose intent is right.

## Results

| | Held-out: trained | Held-out: keywords | Hard: trained | Hard: keywords |
|---|---|---|---|---|
| Accuracy | **0.84** | 0.34 | **0.70** | 0.48 |
| Macro F1 | **0.84** | 0.32 | **0.65** | 0.42 |
| Coverage | **0.72** | 0.36 | 0.63 | **0.71** |
| Routed precision | 0.92 | 0.92 | **0.88** | 0.70 |

The trained model doubles the keyword accuracy on held-out messages. On the real questions
it is right 70 % of the time, and when it routes to a canonical answer it is right 88 % of
the time against 70 % for the keywords: fewer wrong canonical answers, at the cost of
slightly fewer canonical answers (the rest goes to the LLM, which is safe).

Before augmentation the hard-set accuracy was 0.61. Since the hard set revealed the
vocative problem, the hard-set numbers after the fix are somewhat optimistic; the held-out
numbers are not affected.

## Remaining errors (hard set)

- Questions that mention another person while asking about the suspect ("where were you
  at 22:15 when Clara claims...") still go to `alibi_other` (3 of 11 `whereabouts`).
- Accusations phrased as questions about an object ("did you take the pistol and tamper
  with it?") go to `object_evidence`.
- Messages that mix two topics have no single right answer; a multi-label model or a
  per-clause split would be the next step.
