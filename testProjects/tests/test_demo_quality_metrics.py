from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_runner_module():
    root = Path(__file__).resolve().parents[1]
    script = root / "data" / "demo" / "run_demo_cases.py"
    spec = importlib.util.spec_from_file_location("demo_runner", script)
    if spec is None or spec.loader is None:
        raise RuntimeError("failed to load run_demo_cases.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_evaluate_case_checks_conflict_expectations() -> None:
    runner = _load_runner_module()

    case = {
        "id": "case-conflict",
        "expect": {"conflict": True, "min_sources": 2, "min_claims": 1},
    }
    response = {
        "sources": [{"source_id": "a"}, {"source_id": "b"}],
        "claims": [{"claim": "x"}],
        "contradictions": [{"label": "contradiction"}],
    }

    ok, reasons, diagnostics = runner.evaluate_case(case, response)
    assert ok is True
    assert reasons == []
    assert diagnostics["observed_conflict"] is True


def test_evaluate_case_fails_on_unexpected_conflict() -> None:
    runner = _load_runner_module()

    case = {
        "id": "case-no-conflict",
        "expect": {"conflict": False, "min_sources": 1},
    }
    response = {
        "sources": [{"source_id": "a"}],
        "claims": [{"claim": "x"}],
        "contradictions": [{"label": "contradiction"}],
    }

    ok, reasons, diagnostics = runner.evaluate_case(case, response)
    assert ok is False
    assert diagnostics["observed_conflict"] is True
    assert any("expected no conflicts" in reason for reason in reasons)


def test_compute_conflict_metrics() -> None:
    runner = _load_runner_module()
    case_reports = [
        {"expected_conflict": True, "observed_conflict": True},   # tp
        {"expected_conflict": True, "observed_conflict": False},  # fn
        {"expected_conflict": False, "observed_conflict": True},  # fp
        {"expected_conflict": False, "observed_conflict": False}, # tn
    ]
    metrics = runner.compute_conflict_metrics(case_reports)

    assert metrics["considered"] == 4
    assert metrics["tp"] == 1
    assert metrics["tn"] == 1
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5


def test_detect_error_types_flags_retrieval_and_nli() -> None:
    runner = _load_runner_module()
    case = {
        "id": "case-errors",
        "expect": {
            "conflict": False,
            "required_source_ids": ["doc-1", "doc-2"],
        },
    }
    response = {
        "components_enabled": {"claims": True, "nli": True, "resolver": True, "answer": True},
        "sources": [{"source_id": "doc-1"}],
        "claims": [{"claim": "This claim has,too,many,comma,separated,parts,for,atomicity"}],
        "contradictions": [{"label": "contradiction"}],
        "conflict_resolution": {
            "decision": "both",
            "scores_by_source": [{"authority_method": "unknown"}],
            "uncertainties": ["doc-1: unknown_authority"],
        },
    }
    _, _, diagnostics = runner.evaluate_case(case, response)
    errors = runner.detect_error_types(case, response, diagnostics)

    assert "retrieval_error" in errors
    assert "nli_error" in errors
    assert "claim_extraction_error" in errors
    assert "metadata_missing" in errors
