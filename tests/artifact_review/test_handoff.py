"""Offline acceptance tests for documentary artifact review."""

import hashlib
import io
import json
import os
import socket
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from helixforge.artifact_review import load_request, run_review, supervisor

KIT = Path(__file__).resolve().parents[2]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_bytes())


class HandoffTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.home = work / "home"
        self.home.mkdir()
        self.store = self.home / "cup-input" / "evidence"
        self.input_file = work / "arbitrary filename.fa"
        self.cfg = work / "settings.json"
        self.input_file.write_bytes(b">unknown record\nACDEF\n")
        self.set_config()
        stack.enter_context(patch.object(Path, "home", return_value=self.home))
        stack.enter_context(
            patch.dict(
                os.environ,
                {
                    "MOONSHOT_API_KEY": "",
                    "HF_EVIDENCE_STORE": "",
                    "SLURM_JOB_ID": "70000",
                    "HOME": str(self.home),
                },
            )
        )
        stack.enter_context(
            patch.object(
                socket, "create_connection", side_effect=AssertionError("Unexpected network use")
            )
        )

    def set_config(self, **updates):
        values = dict(
            read_json(KIT / "examples" / "artifact-review" / "review.queue.json"),
            target_file=self.input_file.name,
        )
        write_json(self.cfg, dict(values, **updates))

    def review(self):
        config, _, targets = load_request(self.cfg)
        run = Path(tempfile.mkdtemp(dir=self.home))
        result = run_review(run, config, targets, self.store)
        self.assertEqual(result, read_json(run / "result.json"))
        self.assertEqual(
            (result["generated_count"], result["scientifically_evaluated_count"]), (0, 0)
        )
        self.assertIsNone(result["human_approved_count"])
        self.assertEqual(result["delivery_scope"], "not_exported")
        handoff = read_json(run / "handoff.json")
        self.assertEqual(handoff["external_submission"], "not_exported")
        self.assertEqual(handoff["human_approval"], "pending")
        for name in ("report.md", "trace.json", "candidates.json"):
            self.assertTrue((run / name).stat().st_size > 0)
        return run, result, read_json(run / "candidates.json")["targets"]

    def inventory(self, ids=("ROW-Z", "ROW-A")):
        target = digest(b"ACDEF")
        folder = self.store / target
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for index, cid in enumerate(ids):
            job = f"test-{index}"
            file = folder / f"{index}.txt"
            file.write_text("Existing documentary attachment " + cid, encoding="utf-8")
            receipt = folder / f"{index}.json"
            write_json(receipt, dict(candidate_id=cid, job_id=job, target_sequence_sha256=target))
            files = [
                {"kind": kind, "path": item.name, "sha256": digest(item.read_bytes())}
                for kind, item in (("candidate_file", file), ("job_receipt", receipt))
            ]
            rows.append(dict(candidate_id=cid, source="Offline QA", job_id=job, evidence=files))
        index_file = folder / "inventory.json"
        data = dict(schema_version=1, target_sequence_sha256=target, candidates=rows)
        write_json(index_file, data)
        return index_file, data

    def test_unregistered_target_without_materials(self):
        _, result, (view,) = self.review()
        self.assertEqual(result["status"], "awaiting_candidates")
        self.assertEqual(result["existing_candidate_count"], 0)
        self.assertEqual(
            (view["inventory_state"], view["decision"]["source"]), ("missing", "rules")
        )

    def test_complete_rows_preserve_inventory_order_and_cap(self):
        self.inventory(("TEAM-C", "TEAM-A", "TEAM-B"))
        self.set_config(review_target_count=2)
        run, result, (view,) = self.review()
        self.assertEqual(result["existing_candidate_count"], 3)
        self.assertEqual(view["pending_ids"], ["TEAM-C", "TEAM-A"])
        self.assertEqual(
            [row["candidate_id"] for row in view["records"]], ["TEAM-C", "TEAM-A", "TEAM-B"]
        )
        for row in view["records"]:
            self.assertEqual(row["evidence_state"], "complete")
            for item in row["evidence"]:
                copied = run / view["archive_directory"] / item["archive_path"]
                self.assertEqual(digest(copied.read_bytes()), item["sha256"])
        (self.store / digest(b"ACDEF") / "0.txt").write_text("Changed after archive")
        receipt = view["records"][0]["evidence"][0]
        self.assertEqual(
            digest((run / view["archive_directory"] / receipt["archive_path"]).read_bytes()),
            receipt["sha256"],
        )

    def test_wrong_receipt_and_invalid_inventory(self):
        idx, data = self.inventory(("ROW-A",))
        receipt = idx.parent / "0.json"
        write_json(receipt, dict(read_json(receipt), candidate_id="some other record"))
        data["candidates"][0]["evidence"][1]["sha256"] = digest(receipt.read_bytes())
        write_json(idx, data)
        _, result, (view,) = self.review()
        self.assertEqual(result["status"], "awaiting_evidence")
        self.assertIn("attachment_2:job_receipt_identity_mismatch", view["records"][0]["issues"])
        self.assertEqual(view["pending_ids"], [])
        write_json(idx, dict(data, candidates=data["candidates"] * 2))
        _, result, (view,) = self.review()
        self.assertEqual(
            (view["inventory_state"], view["issues"]), ("invalid", ["duplicate_candidate_id"])
        )
        self.assertEqual((result["existing_candidate_count"], result["pending_count"]), (0, 0))

    def test_legacy_exact_file_receives_no_unearned_validation(self):
        self.store.mkdir(parents=True)
        raw_digest = digest(self.input_file.read_bytes())
        note = self.store / "note.txt"
        note.write_text("team log", encoding="utf-8")
        write_json(
            self.store / (raw_digest + ".json"),
            {
                "schema_version": 1,
                "target_sha256": raw_digest,
                "candidates": [
                    {
                        "candidate_id": "OLD",
                        "evidence": [{"kind": "review_note", "path": note.name}],
                    }
                ],
            },
        )
        run, result, (view,) = self.review()
        self.assertEqual(
            (view["inventory_format"], view["status"]), ("legacy_file", "awaiting_evidence")
        )
        row = view["records"][0]
        self.assertEqual((row["candidate_id"], row["evidence_state"]), ("OLD", "incomplete"))
        item = row["evidence"][0]
        self.assertFalse(item["digest_verified"])
        self.assertEqual(
            (run / view["archive_directory"] / item["archive_path"]).read_bytes(), note.read_bytes()
        )
        self.assertEqual(result["pending_count"], 0)
        self.input_file.write_bytes(
            self.input_file.read_bytes().replace(b"unknown record", b"different name")
        )
        self.assertEqual(self.review()[1]["existing_candidate_count"], 0)

    def test_multi_target_and_sequence_alias(self):
        self.inventory()
        self.input_file.write_bytes(b">original\nACDEF\n>other\nGHIK\n>alias\r\nacd\r\nef\r\n")
        _, result, (known, other) = self.review()
        self.assertEqual((result["input_record_count"], result["unique_target_count"]), (3, 2))
        self.assertEqual(result["status"], "partial_review_ready")
        self.assertEqual((result["pending_count"], result["existing_candidate_count"]), (2, 2))
        self.assertEqual(known["aliases"][0]["header"], "alias")
        self.assertEqual(known["pending_ids"], ["ROW-Z", "ROW-A"])
        self.assertEqual(other["status"], "awaiting_candidates")
        self.assertEqual(other["records"], [])

    def test_prompt_hold_and_zero_cap_change_handoff(self):
        self.inventory()
        self.assertEqual(self.review()[1]["pending_count"], 2)
        self.set_config(prompt="[hold]")
        _, held, (view,) = self.review()
        self.assertEqual((held["pending_count"], held["status"]), (0, "awaiting_evidence"))
        self.assertTrue(view["decision"]["preferences"]["hold_all"])
        self.set_config(review_target_count=0)
        _, retained, _ = self.review()
        self.assertEqual((retained["pending_count"], retained["status"]), (0, "retained_only"))

    def test_provider_response_takes_effect_using_simulated_http(self):
        self.inventory()
        prompt = "Please hold the handoff if provenance remains unclear."
        self.set_config(prompt=prompt)
        body = {
            "model": "offline-endpoint-label",
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "action": "request_evidence",
                                "reason": "Withhold for a documentary clarification.",
                            }
                        )
                    }
                }
            ],
        }
        with (
            patch.dict(os.environ, MOONSHOT_API_KEY="offline-test-key"),
            patch.object(supervisor.request, "build_opener") as opener,
        ):
            opener.return_value.open.return_value = io.BytesIO(json.dumps(body).encode())
            run, result, (view,) = self.review()
        self.assertEqual((result["pending_count"], result["status"]), (0, "awaiting_evidence"))
        self.assertEqual(view["decision"]["provider_model"], "offline-endpoint-label")
        self.assertEqual(read_json(run / "trace.json")[0]["decision"]["action"], "request_evidence")
        sent = json.loads(opener.return_value.open.call_args.args[0].data)
        metadata = json.loads(sent["messages"][1]["content"])
        self.assertEqual(metadata["review_instruction"], prompt)
        self.assertTrue(view["decision"]["review_instruction_sent"])
        for forbidden in ("ROW-Z", "ACDEF", "offline-test-key"):
            self.assertNotIn(forbidden, json.dumps(sent))


if __name__ == "__main__":
    unittest.main()
