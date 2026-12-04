import json
import shutil
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from helixforge.artifact_review import load_request, run_review

ROOT = Path(__file__).resolve().parents[2]


class ArchiveRegressionTest(unittest.TestCase):
    def test_changed_attachment_is_excluded_and_run_cannot_be_overwritten(self):
        cfg, _, targets = load_request(ROOT / "examples/artifact-review/review.queue.json")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
            store = Path(temp) / "store"
            shutil.copytree(ROOT / "examples/artifact-review/evidence", store)
            folder = store / sha256(b"ACDEF").hexdigest()
            (folder / "HF-001.txt").write_bytes(b"changed after indexing")
            output = Path(temp) / "result"
            result = run_review(output, cfg, targets, store, use_model=False)
            self.assertEqual((result["pending_count"], result["status"]), (0, "awaiting_evidence"))
            (view,) = json.loads((output / "candidates.json").read_bytes())["targets"]
            self.assertIn("attachment_1:file_digest_mismatch", view["records"][0]["issues"])
            with self.assertRaises(FileExistsError):
                run_review(output, cfg, targets, store, use_model=False)
