from app.main import _weights_for_mode


def test_weights_for_year_only() -> None:
    weights, source = _weights_for_mode(
        "year_only",
        {"w_year": 0.2, "w_doc_type": 0.3, "w_authority": 0.5},
    )
    assert weights == {"w_year": 1.0, "w_doc_type": 0.0, "w_authority": 0.0}
    assert source == "mode_override_year_only"


def test_weights_for_no_authority_renormalizes() -> None:
    weights, source = _weights_for_mode(
        "no_authority",
        {"w_year": 0.2, "w_doc_type": 0.3, "w_authority": 0.5},
    )
    assert round(weights["w_year"] + weights["w_doc_type"] + weights["w_authority"], 6) == 1.0
    assert weights["w_authority"] == 0.0
    assert source == "mode_override_no_authority"
