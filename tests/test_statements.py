from alibi.engine.statements import StatementLedger


def test_claims_are_stored_per_suspect_in_order() -> None:
    ledger = StatementLedger()
    ledger.add("anna", ["I was in the garden", "I saw nobody"], turn=1)
    ledger.add("ben", ["I cleared the glasses"], turn=1)
    assert ledger.claims_of("anna") == ["I was in the garden", "I saw nobody"]
    assert ledger.claims_of("ben") == ["I cleared the glasses"]
    assert ledger.claims_of("nobody") == []


def test_duplicates_are_skipped_and_new_claims_returned() -> None:
    ledger = StatementLedger()
    ledger.add("anna", ["I was in the garden"], turn=1)
    added = ledger.add("anna", ["i was in  the garden.", "I wore a blue dress", ""], turn=2)
    assert added == ["I wore a blue dress"]
    assert ledger.claims_of("anna") == ["I was in the garden", "I wore a blue dress"]
    assert ledger.by_suspect["anna"][1].turn == 2


def test_ledger_round_trips_through_json() -> None:
    ledger = StatementLedger()
    ledger.add("anna", ["I was in the garden"], turn=3)
    restored = StatementLedger.model_validate_json(ledger.model_dump_json())
    assert restored.claims_of("anna") == ["I was in the garden"]
