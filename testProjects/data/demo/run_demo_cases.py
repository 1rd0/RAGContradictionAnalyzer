#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from urllib import error, parse, request


HERE = Path(__file__).resolve().parent
DEFAULT_CASES = HERE / "query_cases.ru.json"
DEFAULT_REPORT = HERE / "quality_report.latest.json"
DEFAULT_ERROR_ANALYSIS = HERE / "error_analysis.latest.json"


def http_json(method: str, url: str, payload: dict | None = None) -> dict:
    body = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = request.Request(url=url, method=method.upper(), data=body, headers=headers)
    try:
        with request.urlopen(req, timeout=40) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} for {url}: {raw[:400]}") from exc
    except Exception as exc:
        raise RuntimeError(f"Request failed for {url}: {exc}") from exc

    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        raise RuntimeError(f"Non-JSON response from {url}: {raw[:400]}")


def evaluate_case(case: dict, response: dict) -> tuple[bool, list[str], dict[str, Any]]:
    expect = case.get("expect", {}) or {}
    reasons: list[str] = []

    actual_sources = len(response.get("sources", []) or [])
    actual_claims = len(response.get("claims", []) or [])
    actual_conflicts = len(response.get("contradictions", []) or [])
    observed_decision = str(
        (response.get("conflict_resolution") or {}).get("decision")
        or (response.get("resolution") or {}).get("conflict_resolution", {}).get("decision")
        or ""
    ).strip()

    min_sources = int(expect.get("min_sources", 0))
    if actual_sources < min_sources:
        reasons.append(f"sources {actual_sources} < min_sources {min_sources}")

    max_sources = expect.get("max_sources")
    if max_sources is not None and actual_sources > int(max_sources):
        reasons.append(f"sources {actual_sources} > max_sources {int(max_sources)}")

    min_claims = int(expect.get("min_claims", 0))
    if actual_claims < min_claims:
        reasons.append(f"claims {actual_claims} < min_claims {min_claims}")

    min_conflicts = int(expect.get("min_conflicts", 0))
    if actual_conflicts < min_conflicts:
        reasons.append(f"contradictions {actual_conflicts} < min_conflicts {min_conflicts}")

    max_conflicts = expect.get("max_conflicts")
    if max_conflicts is not None and actual_conflicts > int(max_conflicts):
        reasons.append(f"contradictions {actual_conflicts} > max_conflicts {int(max_conflicts)}")

    expect_conflict = expect.get("conflict")
    if expect_conflict is True and actual_conflicts == 0:
        reasons.append("expected conflict, got 0 contradictions")
    if expect_conflict is False and actual_conflicts > 0:
        reasons.append(f"expected no conflicts, got {actual_conflicts}")

    expected_sources = expect.get("required_source_ids") or expect.get("gold_source_ids") or []
    observed_source_ids = {
        str((item or {}).get("source_id", "")).strip()
        for item in (response.get("sources") or [])
        if isinstance(item, dict)
    }
    for source_id in expected_sources:
        normalized = str(source_id).strip()
        if normalized and normalized not in observed_source_ids:
            reasons.append(f"required source missing: {normalized}")

    expected_decision = str(expect.get("decision") or expect.get("expected_decision") or "").strip()
    if expected_decision and observed_decision and observed_decision != expected_decision:
        reasons.append(f"decision {observed_decision} != expected {expected_decision}")

    diagnostics = {
        "sources": actual_sources,
        "claims": actual_claims,
        "contradictions": actual_conflicts,
        "expected_conflict": expect_conflict,
        "observed_conflict": actual_conflicts > 0,
        "expected_sources": expected_sources,
        "observed_source_ids": sorted(observed_source_ids),
        "expected_decision": expected_decision,
        "observed_decision": observed_decision,
    }
    return (len(reasons) == 0), reasons, diagnostics


def compute_conflict_metrics(case_results: list[dict[str, Any]]) -> dict[str, Any]:
    tp = tn = fp = fn = 0
    considered = 0
    for item in case_results:
        expected = item.get("expected_conflict")
        observed = bool(item.get("observed_conflict"))
        if expected is None:
            continue
        considered += 1
        if expected and observed:
            tp += 1
        elif (not expected) and (not observed):
            tn += 1
        elif (not expected) and observed:
            fp += 1
        elif expected and (not observed):
            fn += 1

    if considered == 0:
        return {
            "considered": 0,
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
        }

    accuracy = (tp + tn) / considered
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "considered": considered,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _is_non_atomic_claim(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return True
    if len(value) > 240:
        return True
    if "\n" in value:
        return True
    if value.count(",") >= 6:
        return True
    if value.count(";") >= 4:
        return True
    return False


def detect_error_types(case: dict, response: dict, diagnostics: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    expect = case.get("expect", {}) or {}
    components = response.get("components_enabled", {}) or {}

    expected_sources = diagnostics.get("expected_sources") or []
    observed_source_ids = set(diagnostics.get("observed_source_ids") or [])
    if expected_sources:
        missing = [sid for sid in expected_sources if str(sid).strip() and str(sid).strip() not in observed_source_ids]
        if missing:
            errors.append("retrieval_error")

    claims = response.get("claims") or []
    claims_enabled = bool(components.get("claims", True))
    if claims_enabled:
        if diagnostics.get("sources", 0) > 0 and len(claims) == 0:
            errors.append("claim_extraction_error")
        elif any(_is_non_atomic_claim((c or {}).get("claim", "")) for c in claims):
            errors.append("claim_extraction_error")

    nli_enabled = bool(components.get("nli", True))
    expected_conflict = diagnostics.get("expected_conflict")
    observed_conflicts = int(diagnostics.get("contradictions", 0))
    if nli_enabled and expected_conflict is not None and "retrieval_error" not in errors:
        if expected_conflict is False and observed_conflicts > 0:
            errors.append("nli_error")
        elif expected_conflict is True and observed_conflicts == 0:
            errors.append("nli_error")

    resolver_enabled = bool(components.get("resolver", True))
    expected_decision = str(diagnostics.get("expected_decision") or "").strip()
    observed_decision = str(diagnostics.get("observed_decision") or "").strip()
    if resolver_enabled and expected_decision in {"A", "B"} and observed_decision == "both":
        errors.append("resolver_ambiguity")

    conflict_resolution = (
        response.get("conflict_resolution")
        or (response.get("resolution") or {}).get("conflict_resolution")
        or {}
    )
    scores_by_source = conflict_resolution.get("scores_by_source") or []
    uncertainties = set(str(item) for item in (conflict_resolution.get("uncertainties") or []))
    if any(str((row or {}).get("authority_method", "")).strip() == "unknown" for row in scores_by_source):
        errors.append("metadata_missing")
    elif any("unknown_authority" in item for item in uncertainties):
        errors.append("metadata_missing")
    elif expect.get("requires_authority", False):
        errors.append("metadata_missing")

    return sorted(set(errors))


def build_error_analysis(case_reports: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, dict[str, Any]] = {}
    for report in case_reports:
        for err in report.get("error_types", []):
            if err not in summary:
                summary[err] = {
                    "count": 0,
                    "question_ids": [],
                    "examples": [],
                }
            item = summary[err]
            item["count"] += 1
            item["question_ids"].append(report.get("id", "case"))
            if len(item["examples"]) < 5:
                item["examples"].append(
                    {
                        "id": report.get("id", "case"),
                        "question": report.get("question", ""),
                        "run_mode": report.get("run_mode", "full"),
                        "reasons": report.get("reasons", []),
                    }
                )

    for item in summary.values():
        item["question_ids"] = sorted(set(item["question_ids"]))

    return {
        "error_types": summary,
        "total_cases": len(case_reports),
        "cases_with_errors": sum(1 for case in case_reports if case.get("error_types")),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run demo RAG cases against local backend")
    parser.add_argument("--api", default="http://localhost:8080", help="Base API URL")
    parser.add_argument("--cases", default=str(DEFAULT_CASES), help="Path to JSON file with query cases")
    parser.add_argument("--reload-demo", action="store_true", help="Call POST /demo/reload before tests")
    parser.add_argument(
        "--force-reload",
        action="store_true",
        help="Send force=true to /demo/reload (forces reindex of demo sources)",
    )
    parser.add_argument(
        "--report-out",
        default=str(DEFAULT_REPORT),
        help="Path to save reproducible JSON report with metrics",
    )
    parser.add_argument(
        "--error-analysis-out",
        default=str(DEFAULT_ERROR_ANALYSIS),
        help="Path to save error typology report JSON",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_url = args.api.rstrip("/")
    cases_path = Path(args.cases)

    if not cases_path.exists():
        print(f"[ERROR] Cases file not found: {cases_path}")
        return 2

    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(cases, list):
        print(f"[ERROR] Cases file must contain a list: {cases_path}")
        return 2

    if args.reload_demo:
        reload_url = f"{base_url}/demo/reload"
        if args.force_reload:
            reload_url = f"{reload_url}?{parse.urlencode({'force': 'true'})}"
        reload_report = http_json("POST", reload_url)
        print("[INFO] demo reload:", json.dumps(reload_report, ensure_ascii=False))

    health = http_json("GET", f"{base_url}/health")
    print(
        "[INFO] health:",
        json.dumps(
            {
                "status": health.get("status"),
                "vector_backend": health.get("vector_backend"),
                "indexed_docs": health.get("indexed_docs"),
                "demo_bootstrap_status": (health.get("demo_bootstrap") or {}).get("status"),
            },
            ensure_ascii=False,
        ),
    )

    failed = 0
    case_reports: list[dict[str, Any]] = []

    for case in cases:
        case_id = str(case.get("id", "case"))
        question = str(case.get("question", "")).strip()
        top_k = int(case.get("top_k", 5))
        language = str(case.get("language", "auto")).strip() or "auto"
        run_mode = str(case.get("mode", "full")).strip() or "full"

        if not question:
            print(f"[FAIL] {case_id}: empty question")
            failed += 1
            case_reports.append(
                {
                    "id": case_id,
                    "ok": False,
                    "reasons": ["empty question"],
                    "expected_conflict": None,
                    "observed_conflict": False,
                    "error_types": ["claim_extraction_error"],
                }
            )
            continue

        response = http_json(
            "POST",
            f"{base_url}/query",
            {
                "question": question,
                "top_k": top_k,
                "language": language,
                "mode": run_mode,
            },
        )
        ok, reasons, diagnostics = evaluate_case(case, response)

        claims_count = diagnostics["claims"]
        conflicts_count = diagnostics["contradictions"]
        sources_count = diagnostics["sources"]

        meta = response.get("meta", {}) or {}
        claims_method = (meta.get("claims") or {}).get("method", "n/a")
        nli_method = (meta.get("nli") or {}).get("method", "n/a")
        answer_method = (meta.get("answer") or {}).get("method", "n/a")

        if ok:
            print(
                f"[PASS] {case_id} | mode={run_mode} sources={sources_count} claims={claims_count} "
                f"contradictions={conflicts_count} | methods: claims={claims_method}, nli={nli_method}, answer={answer_method}"
            )
        else:
            failed += 1
            print(
                f"[FAIL] {case_id} | mode={run_mode} sources={sources_count} claims={claims_count} "
                f"contradictions={conflicts_count} | methods: claims={claims_method}, nli={nli_method}, answer={answer_method}"
            )
            for reason in reasons:
                print(f"       - {reason}")

        error_types = detect_error_types(case, response, diagnostics)
        case_reports.append(
            {
                "id": case_id,
                "question": question,
                "run_mode": run_mode,
                "ok": ok,
                "reasons": reasons,
                "error_types": error_types,
                "expected_conflict": diagnostics["expected_conflict"],
                "observed_conflict": diagnostics["observed_conflict"],
                "expected_decision": diagnostics["expected_decision"],
                "observed_decision": diagnostics["observed_decision"],
                "observed": {
                    "sources": sources_count,
                    "claims": claims_count,
                    "contradictions": conflicts_count,
                },
                "methods": {
                    "claims": claims_method,
                    "nli": nli_method,
                    "answer": answer_method,
                },
            }
        )

    total = len(cases)
    passed = total - failed
    pass_rate = (passed / total) if total else 0.0
    conflict_metrics = compute_conflict_metrics(case_reports)
    error_analysis = build_error_analysis(case_reports)

    print(f"[SUMMARY] passed={passed} failed={failed} total={total} pass_rate={pass_rate:.3f}")
    print(
        "[METRICS] "
        f"conflict_accuracy={conflict_metrics['accuracy']} "
        f"precision={conflict_metrics['precision']} "
        f"recall={conflict_metrics['recall']} "
        f"f1={conflict_metrics['f1']}"
    )
    print(
        "[ERROR_ANALYSIS] "
        + ", ".join(
            f"{name}={payload['count']}"
            for name, payload in sorted(error_analysis["error_types"].items())
        )
    )

    report_out = Path(args.report_out)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_payload = {
        "api": base_url,
        "cases_path": str(cases_path.resolve()),
        "health": {
            "status": health.get("status"),
            "vector_backend": health.get("vector_backend"),
            "indexed_docs": health.get("indexed_docs"),
            "demo_bootstrap_status": (health.get("demo_bootstrap") or {}).get("status"),
        },
        "summary": {
            "passed": passed,
            "failed": failed,
            "total": total,
            "pass_rate": round(pass_rate, 4),
        },
        "metrics": {
            "conflict": conflict_metrics,
        },
        "error_analysis": error_analysis,
        "cases": case_reports,
    }
    report_out.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[INFO] report saved: {report_out}")

    error_analysis_out = Path(args.error_analysis_out)
    error_analysis_out.parent.mkdir(parents=True, exist_ok=True)
    error_analysis_payload = {
        "api": base_url,
        "cases_path": str(cases_path.resolve()),
        **error_analysis,
    }
    error_analysis_out.write_text(
        json.dumps(error_analysis_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[INFO] error analysis saved: {error_analysis_out}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
