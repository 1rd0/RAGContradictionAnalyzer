from app.nlp.tuning import tune_weights_grid_search


def test_tuning_selects_authority_dominant_on_toy_dataset() -> None:
    dataset = [
        {
            "id": "c1",
            "source_a": {"source_date": "2025-01-01", "doc_type": "guideline", "authority": 0.2},
            "source_b": {"source_date": "2015-01-01", "doc_type": "web", "authority": 0.95},
            "label": "B",
        },
        {
            "id": "c2",
            "source_a": {"source_date": "2014-01-01", "doc_type": "web", "authority": 0.9},
            "source_b": {"source_date": "2025-01-01", "doc_type": "guideline", "authority": 0.15},
            "label": "A",
        },
    ]

    result = tune_weights_grid_search(
        dataset=dataset,
        seed=42,
        dev_ratio=0.5,
        step=1.0,
        delta_min=0.0,
        delta_max=0.0,
        delta_step=1.0,
    )

    best = result["best_params"]["weights"]
    assert best == {"w_year": 0.0, "w_doc_type": 0.0, "w_authority": 1.0}
