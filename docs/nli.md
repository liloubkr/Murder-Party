# Contradiction detection (NLI)

## Task

Before a suspect's reply is shown, each new claim is compared with what the suspect has
already said: active lie claims, admissions and the last 40 ledger claims.
A pair `(reference, new claim)` counts as positive when the claim contradicts the
reference. Entailment and neutral are both fine for the game, so the task is binary.

## Data

`data/nli_eval/pairs.jsonl`: 120 hand-written pairs in the game's register, built in
triplets around one premise (one contradiction, one paraphrase, one unrelated or partial
claim), plus harder cases: same fact at a different time, hedges ("I don't remember"), and
the fixture scenario's real lie / admission pairs. Labels: 40 contradiction, 39 entailment,
41 neutral. Categories: location, time, object, action, relationship, motive, negation,
paraphrase, partial, unrelated, hedge.

The pairs are split by premise, alternately, into a dev half (61 pairs, used to choose the
threshold) and a test half (59 pairs, used only for reporting), so no premise seen while
tuning is used for the final numbers.

## Method

`python eval/tune_nli.py` scores every pair with each candidate cross-encoder, picks the
threshold with the best F1 on dev from a 0.05 grid (a finer search fits the noise of a few
dev pairs), and reports test metrics. Latency is the median of 3 cold-cache runs of a heavy
turn (3 new claims x 60 references = 180 pairs) on the development laptop's CPU.

## Results (test half)

| Model | Threshold | Dev F1 | Precision | Recall | F1 | Accuracy | Heavy turn (s) |
|---|---|---|---|---|---|---|---|
| `cross-encoder/nli-deberta-v3-xsmall` | 0.25 | 0.78 | 0.67 | 1.00 | 0.80 | 0.85 | 1.1 |
| `cross-encoder/nli-deberta-v3-small` | 0.85 | 0.75 | 0.74 | 0.94 | 0.83 | 0.88 | 1.6 |
| `cross-encoder/nli-deberta-v3-base` | 0.90 | 0.81 | 0.67 | 1.00 | 0.80 | 0.85 | 3.2 |
| `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | **0.95** | 0.83 | **0.82** | **1.00** | **0.90** | **0.93** | 3.3 |

**Choice:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` (MIT licence) at threshold 0.95.
Consistency is the central requirement and this model misses no contradiction on the test
half while raising the fewest false alarms. A false alarm costs one regeneration, which
usually succeeds; a miss shows an inconsistent suspect. Its training on ANLI (adversarial
NLI) is the likely reason it resists the lexical traps better than the MNLI-only models. In
real turns the pair count is lower (1 to 2 claims, 20 to 40 references) and the overhead
measured in a live game was about 0.3 s per LLM turn.

## Findings

- **Clock arithmetic** is the main failure mode of every model: "I drank tea at 21:00" vs
  "I had a cup of tea at nine o'clock" is scored as a contradiction.
- **Same activity, different time** ("I saw Ben in the kitchen at 21:45" vs "I saw Ben in
  the hall at 22:15") is also often flagged, although both can be true.
- **Scores saturate** near 0 and 1, so F1 is flat between 0.95 and 0.99; 0.95 sits in the
  plateau instead of on its noisiest edge.
- **Weight dtype matters:** this checkpoint ships in float16, which is about ten times
  slower on CPU; the detector always loads float32.
- **Dynamic int8 quantization** gave no speed-up on this CPU and badly degraded the base
  models (test F1 0.51 and 0.44), so it is not used.

## Sheet facts are out of distribution

The first integration also compared claims with the sheet facts (`knows`, timeline). Those
are written by authors in the third person or as notes ("She bought poison two days ago",
"Anna sent him to the chemist"), and the model scored them as contradicting both unrelated
first-person claims ("I drank wine") and the same fact told in the first person ("Miss Anna
sent me to the chemist"). In the stability evaluation this pushed the fallback rate to 42 %.
Sheet facts are therefore no longer compared; the pairs above are all first-person speech,
which is what the check now sees.

## Limits

120 pairs give wide confidence intervals (about 20 positives per half). The pairs are
written by the team, so they share its phrasing. Future work: normalise times before
scoring, and add pairs mined from logged games.
