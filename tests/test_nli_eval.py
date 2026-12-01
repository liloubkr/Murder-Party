from collections import Counter

from alibi.nlu.nli_eval import choose_threshold, load_pairs, metrics_at, split_by_premise


def test_pairs_file_is_valid_and_balanced() -> None:
    pairs = load_pairs()
    assert len(pairs) >= 100
    assert len({p.id for p in pairs}) == len(pairs)
    counts = Counter(p.label for p in pairs)
    assert min(counts.values()) >= 30


def test_split_keeps_premises_apart() -> None:
    splits = split_by_premise(load_pairs())
    dev = {p.premise for p in splits["dev"]}
    test = {p.premise for p in splits["test"]}
    assert dev and test and not dev & test
    assert all(any(p.is_contradiction for p in splits[s]) for s in ("dev", "test"))


def test_metrics_at_threshold() -> None:
    m = metrics_at([0.9, 0.8, 0.2, 0.7], [True, False, False, True], 0.75)
    assert (m.precision, m.recall, m.accuracy) == (0.5, 0.5, 0.5)


def test_choose_threshold_separates_and_prefers_higher_on_ties() -> None:
    chosen = choose_threshold([0.95, 0.9, 0.3, 0.1], [True, True, False, False])
    assert chosen.f1 == 1.0
    assert chosen.threshold == 0.9
