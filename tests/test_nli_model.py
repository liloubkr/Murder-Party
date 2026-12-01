"""Checks the real NLI model; skipped unless ALIBI_MODEL_TESTS=1 (downloads ~0.7 GB)."""

import os

import pytest

from alibi.config import Settings

pytestmark = pytest.mark.skipif(
    os.environ.get("ALIBI_MODEL_TESTS") != "1", reason="set ALIBI_MODEL_TESTS=1 to run"
)


def test_configured_model_separates_clear_cases() -> None:
    from alibi.nlu.contradiction import NLIContradictionDetector

    settings = Settings()
    detector = NLIContradictionDetector(settings.nli_model)
    contradiction, paraphrase, unrelated = detector.contradiction_scores(
        [
            ("I was in the garden at 21:40.", "At 21:40 I was in the library."),
            ("I never left the drawing room.", "I stayed in the drawing room the whole time."),
            ("I barely knew the victim.", "Lord Ashby collected old maps."),
        ]
    )
    assert contradiction >= settings.nli_threshold
    assert paraphrase < settings.nli_threshold
    assert unrelated < settings.nli_threshold
