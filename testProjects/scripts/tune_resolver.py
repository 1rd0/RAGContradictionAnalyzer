#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.nlp.tuning import normalize_tuning_dataset, tune_weights_grid_search


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grid-search tuning for conflict resolver weights")
    parser.add_argument("--dataset", required=True, help="Path to tuning dataset JSON")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-ratio", type=float, default=0.3)
    parser.add_argument("--step", type=float, default=0.05, help="Weight grid step")
    parser.add_argument("--delta-min", type=float, default=0.0)
    parser.add_argument("--delta-max", type=float, default=0.3)
    parser.add_argument("--delta-step", type=float, default=0.05)
    parser.add_argument("--year-half-life", type=float, default=6.0)
    parser.add_argument(
        "--weights-out",
        default="storage/resolver_weights.json",
        help="Output JSON with tuned weights for runtime",
    )
    parser.add_argument(
        "--report-out",
        default="storage/resolver_tuning_report.json",
        help="Output report JSON with dev/test metrics",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        print(f"[ERROR] dataset not found: {dataset_path}")
        return 2

    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    dataset = normalize_tuning_dataset(raw)
    result = tune_weights_grid_search(
        dataset=dataset,
        seed=args.seed,
        dev_ratio=args.dev_ratio,
        step=args.step,
        delta_min=args.delta_min,
        delta_max=args.delta_max,
        delta_step=args.delta_step,
        year_half_life=args.year_half_life,
    )

    now = _utc_now_iso()
    weights_payload = {
        "weights": result["best_params"]["weights"],
        "delta": result["best_params"]["delta"],
        "weights_source": "tuned",
        "updated_at": now,
        "last_tune_at": now,
    }
    report_payload = {
        **result,
        "updated_at": now,
        "dataset_path": str(dataset_path.resolve()),
    }

    weights_out = Path(args.weights_out)
    report_out = Path(args.report_out)
    weights_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.parent.mkdir(parents=True, exist_ok=True)

    weights_out.write_text(json.dumps(weights_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_out.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("[OK] best params:", json.dumps(result["best_params"], ensure_ascii=False))
    print("[OK] dev metrics:", json.dumps(result["dev_metrics"], ensure_ascii=False))
    print("[OK] test metrics:", json.dumps(result["test_metrics"], ensure_ascii=False))
    print(f"[OK] weights saved: {weights_out.resolve()}")
    print(f"[OK] report saved: {report_out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
