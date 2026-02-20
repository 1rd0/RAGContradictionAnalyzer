from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from app.nlp.scoring import choose_by_delta, compute_score


LABEL_ALIASES = {
    "a": "A",
    "source_a": "A",
    "left": "A",
    "b": "B",
    "source_b": "B",
    "right": "B",
    "both": "both",
    "tie": "both",
    "uncertain": "both",
}


def normalize_label(raw: Any) -> str:
    token = str(raw or "").strip().lower()
    return LABEL_ALIASES.get(token, "both" if token == "" else str(raw).strip())


def _safe_meta(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def normalize_tuning_dataset(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, dict):
        for key in ("items", "examples", "samples", "dataset"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            payload = [payload]

    if not isinstance(payload, list):
        raise ValueError("dataset must be a list or object with items/examples/samples/dataset list")

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(payload):
        if not isinstance(item, dict):
            continue
        source_a = _safe_meta(item.get("source_a") or item.get("a"))
        source_b = _safe_meta(item.get("source_b") or item.get("b"))
        label = normalize_label(item.get("label") or item.get("expected") or item.get("decision"))
        if label not in {"A", "B", "both"}:
            continue
        if not source_a or not source_b:
            continue
        rows.append(
            {
                "id": str(item.get("id") or f"sample-{idx}"),
                "question": str(item.get("question") or "").strip(),
                "source_a": source_a,
                "source_b": source_b,
                "label": label,
            }
        )
    if not rows:
        raise ValueError("dataset has no valid samples")
    return rows


def split_dev_test(
    rows: list[dict[str, Any]],
    seed: int = 42,
    dev_ratio: float = 0.3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    data = list(rows)
    rng = random.Random(int(seed))
    rng.shuffle(data)

    if len(data) < 2:
        return data, data

    dev_size = max(1, min(len(data) - 1, int(round(len(data) * float(dev_ratio)))))
    dev = data[:dev_size]
    test = data[dev_size:]
    return dev, test


def _label_metrics(truth: list[str], pred: list[str], label: str) -> tuple[float, float, float]:
    tp = sum(1 for t, p in zip(truth, pred) if t == label and p == label)
    fp = sum(1 for t, p in zip(truth, pred) if t != label and p == label)
    fn = sum(1 for t, p in zip(truth, pred) if t == label and p != label)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def evaluate_resolver_dataset(
    rows: list[dict[str, Any]],
    weights: dict[str, float],
    delta: float,
    year_half_life: float = 6.0,
) -> dict[str, Any]:
    truth: list[str] = []
    pred: list[str] = []

    for item in rows:
        score_a = compute_score(
            item["source_a"],
            weights=weights,
            year_half_life=year_half_life,
        )["score"]
        score_b = compute_score(
            item["source_b"],
            weights=weights,
            year_half_life=year_half_life,
        )["score"]
        label_pred, _ = choose_by_delta(score_a, score_b, delta=delta)
        truth.append(item["label"])
        pred.append(label_pred)

    total = len(rows)
    correct = sum(1 for t, p in zip(truth, pred) if t == p)
    accuracy = correct / total if total else 0.0

    labels = ["A", "B", "both"]
    per_label: dict[str, dict[str, float]] = {}
    f1_values: list[float] = []
    for label in labels:
        precision, recall, f1 = _label_metrics(truth, pred, label)
        per_label[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        }
        f1_values.append(f1)
    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0

    return {
        "samples": total,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "per_label": per_label,
    }


def _float_range(start: float, stop: float, step: float) -> list[float]:
    values: list[float] = []
    cur = float(start)
    stop = float(stop)
    step = max(float(step), 1e-6)
    while cur <= stop + 1e-9:
        values.append(round(cur, 6))
        cur += step
    return values


def build_weight_grid(step: float = 0.05) -> list[dict[str, float]]:
    s = max(float(step), 0.01)
    points = _float_range(0.0, 1.0, s)
    combos: list[dict[str, float]] = []
    for w_year in points:
        for w_doc_type in points:
            w_authority = round(1.0 - w_year - w_doc_type, 6)
            if w_authority < -1e-9:
                continue
            if w_authority < 0:
                w_authority = 0.0
            total = w_year + w_doc_type + w_authority
            if abs(total - 1.0) > 1e-5:
                continue
            combos.append(
                {
                    "w_year": round(w_year, 6),
                    "w_doc_type": round(w_doc_type, 6),
                    "w_authority": round(w_authority, 6),
                }
            )
    # remove duplicates introduced by rounding
    uniq = {(c["w_year"], c["w_doc_type"], c["w_authority"]): c for c in combos}
    return list(uniq.values())


def tune_weights_grid_search(
    dataset: list[dict[str, Any]],
    seed: int = 42,
    dev_ratio: float = 0.3,
    step: float = 0.05,
    delta_min: float = 0.0,
    delta_max: float = 0.3,
    delta_step: float = 0.05,
    year_half_life: float = 6.0,
) -> dict[str, Any]:
    rows = normalize_tuning_dataset(dataset)
    dev_rows, test_rows = split_dev_test(rows, seed=seed, dev_ratio=dev_ratio)

    weights_grid = build_weight_grid(step=step)
    deltas = _float_range(delta_min, delta_max, delta_step)

    best: dict[str, Any] | None = None
    leaderboard: list[dict[str, Any]] = []

    for weights in weights_grid:
        for delta in deltas:
            dev_metrics = evaluate_resolver_dataset(
                dev_rows,
                weights=weights,
                delta=delta,
                year_half_life=year_half_life,
            )
            row = {
                "weights": weights,
                "delta": round(float(delta), 6),
                "dev_metrics": dev_metrics,
            }
            leaderboard.append(row)
            if best is None:
                best = row
                continue
            best_dev = best["dev_metrics"]
            # Primary key: macro_f1, then accuracy.
            if (
                dev_metrics["macro_f1"] > best_dev["macro_f1"]
                or (
                    dev_metrics["macro_f1"] == best_dev["macro_f1"]
                    and dev_metrics["accuracy"] > best_dev["accuracy"]
                )
            ):
                best = row

    if best is None:
        raise RuntimeError("grid search produced no candidates")

    best_weights = best["weights"]
    best_delta = best["delta"]
    test_metrics = evaluate_resolver_dataset(
        test_rows,
        weights=best_weights,
        delta=best_delta,
        year_half_life=year_half_life,
    )

    leaderboard_sorted = sorted(
        leaderboard,
        key=lambda item: (item["dev_metrics"]["macro_f1"], item["dev_metrics"]["accuracy"]),
        reverse=True,
    )
    top = leaderboard_sorted[:20]

    return {
        "best_params": {
            "weights": best_weights,
            "delta": best_delta,
            "objective": "macro_f1_then_accuracy",
        },
        "split": {
            "seed": int(seed),
            "dev_ratio": float(dev_ratio),
            "dev_samples": len(dev_rows),
            "test_samples": len(test_rows),
            "total_samples": len(rows),
        },
        "dev_metrics": best["dev_metrics"],
        "test_metrics": test_metrics,
        "search_space": {
            "weight_step": float(step),
            "weight_candidates": len(weights_grid),
            "delta_min": float(delta_min),
            "delta_max": float(delta_max),
            "delta_step": float(delta_step),
            "delta_candidates": len(deltas),
        },
        "top_candidates": top,
    }


def run_tuning_and_save(
    dataset: list[dict[str, Any]],
    weights_file: str,
    report_file: str,
    seed: int = 42,
    dev_ratio: float = 0.3,
    step: float = 0.05,
    delta_min: float = 0.0,
    delta_max: float = 0.3,
    delta_step: float = 0.05,
    year_half_life: float = 6.0,
) -> dict[str, Any]:
    result = tune_weights_grid_search(
        dataset=dataset,
        seed=seed,
        dev_ratio=dev_ratio,
        step=step,
        delta_min=delta_min,
        delta_max=delta_max,
        delta_step=delta_step,
        year_half_life=year_half_life,
    )

    weights_path = Path(weights_file)
    report_path = Path(report_file)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    weights_payload = {
        "weights": result["best_params"]["weights"],
        "delta": result["best_params"]["delta"],
        "weights_source": "tuned",
        "updated_at": result.get("updated_at", ""),
        "last_tune_at": result.get("updated_at", ""),
    }
    weights_path.write_text(json.dumps(weights_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        **result,
        "saved": {
            "weights_file": str(weights_path.resolve()),
            "report_file": str(report_path.resolve()),
        },
    }
