"""Synthetic contract example. No model inference or biological evaluation occurs."""

import json
import sys
from pathlib import Path

mode, input_path, output_path = sys.argv[1:]
payload = json.loads(Path(input_path).read_text())
if mode == "generate":
    candidates = [
        {
            "id": "synthetic-1",
            "sequence": "ACDEFGHIKLMNPQRSTVWY" * 3,
            "warnings": ["SYNTHETIC DATA: not a designed or validated binder."],
        }
    ]
elif mode == "evaluate":
    candidates = payload["candidates"]
    for candidate in candidates:
        candidate["metrics"] = {"synthetic_score": 0.9}
else:
    raise ValueError(f"Unknown synthetic operation: {mode}")
Path(output_path).write_text(json.dumps({"candidates": candidates}))
