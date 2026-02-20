#!/usr/bin/env bash
set -euo pipefail

API_URL="${1:-http://localhost:8080}"

python3 data/demo/run_demo_cases.py --api "$API_URL" --reload-demo
