from app.nlp.scoring import choose_by_delta


def test_choose_by_delta_a() -> None:
    decision, diff = choose_by_delta(0.8, 0.5, delta=0.1)
    assert decision == "A"
    assert diff > 0


def test_choose_by_delta_b() -> None:
    decision, diff = choose_by_delta(0.4, 0.9, delta=0.1)
    assert decision == "B"
    assert diff < 0


def test_choose_by_delta_both() -> None:
    decision, diff = choose_by_delta(0.61, 0.57, delta=0.1)
    assert decision == "both"
    assert abs(diff) <= 0.1
