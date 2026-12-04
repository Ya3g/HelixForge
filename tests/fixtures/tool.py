"""Synthetic executable used only to exercise the orchestration contract."""

import json
import sys
import time
from pathlib import Path

mode, input_path, output_path = sys.argv[1:]
payload = json.loads(Path(input_path).read_text())
if mode == "fail":
    sys.exit(7)
if mode == "sleep":
    time.sleep(60)
if mode == "retry":
    marker = Path(output_path).parent / "retried"
    if not marker.exists():
        marker.touch()
        sys.exit(75)
    mode = "generate"
if mode in ("generate", "invalid", "duplicates", "mixed"):
    candidates = [
        {
            "id": "candidate",
            "sequence": "ACDEFGHIKLMNPQRSTVWY" * 3,
            "warnings": ["SYNTHETIC TEST DATA; not a protein design."],
        }
    ]
    if mode == "invalid":
        candidates[0]["sequence"] = "A" * 20
    elif mode == "duplicates":
        candidates.append(candidates[0] | {"id": "duplicate"})
    elif mode == "mixed":
        candidates.append(candidates[0] | {"id": "different", "sequence": "G" * 60})
elif mode == "empty":
    candidates = []
else:
    candidates = payload["candidates"]
    for candidate in candidates:
        candidate["metrics"] = {"synthetic_score": 0.9}
        if mode == "mutate":
            candidate["sequence"] = "G" * 60
        elif mode == "low":
            candidate["metrics"]["synthetic_score"] = 0.1
        elif mode == "reject":
            candidate["rejection_reasons"] = ["Evaluator rejected the binding pose"]
        elif mode == "missing":
            candidate["metrics"] = {}
Path(output_path).write_text(json.dumps({"candidates": candidates}))
