"""Run without credentials or internet: check audit actions and outbound payload contents."""

import io
import json
import os
import unittest
from unittest.mock import patch
from urllib import error

from helixforge.artifact_review import supervisor as sup


class TestSupervisor(unittest.TestCase):
    ready = {
        "record_count": 3,
        "complete_count": 2,
        "incomplete_count": 1,
        "issue_count": 1,
        "review_cap": 3,
        "inventory_state": "present",
    }
    allowed = ["send_for_review", "request_evidence"]
    key = "test-key-mock-000"

    def test_offline_outcomes(self):
        with patch.dict(os.environ, {"MOONSHOT_API_KEY": ""}):
            ready = sup.decide(self.ready, self.allowed, "[queue-complete]")
            self.assertEqual(
                (ready["source"], ready["attempts"], ready["action"]),
                ("rules", 0, "send_for_review"),
            )
            held = sup.decide(self.ready, self.allowed, "缺材料就暂停")
            self.assertEqual(
                (held["action"], held["allowed_actions"]),
                ("request_evidence", ["request_evidence"]),
            )
            missing = sup.decide(
                dict(record_count=0, inventory_state="missing"), ["request_materials"], ""
            )
            self.assertEqual(missing["action"], "request_materials")
            broken = sup.decide(dict(self.ready, inventory_state="invalid"), self.allowed, "")
            zero = sup.decide(dict(self.ready, review_cap=0), self.allowed, "")
            self.assertEqual(zero["action"], broken["action"])
            self.assertEqual(zero["action"], "request_evidence")

    def test_response_decides_route_and_protects_local_content(self):
        prompt = ">TEST FASTA\nKMILATGQ\nAuthorization: Bearer hidden-123 [queue-complete]"
        hidden_context = dict(
            self.ready, candidate_id="private-record", attachment_path="/secret/path"
        )
        with (
            patch.dict(os.environ, {"MOONSHOT_API_KEY": self.key}),
            patch.object(sup.request, "build_opener") as client,
        ):
            client.return_value.open.return_value = io.BytesIO(
                json.dumps(
                    {
                        "model": "backend_version",
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {"action": "request_evidence", "reason": "核验待补充材料。"}
                                    )
                                }
                            }
                        ],
                    }
                ).encode()
            )
            result = sup.decide(hidden_context, self.allowed, prompt)
            call = client.return_value.open.call_args
            data = call.args[0].data.decode()
            self.assertEqual(call.args[0].full_url, sup.ENDPOINT)
            for secret in ("KMILATGQ", "hidden-123", "private-record", "/secret/path", self.key):
                self.assertNotIn(secret, data)
            self.assertTrue(result["preferences"]["queue_complete"])
            self.assertFalse(result["review_instruction_sent"])
            self.assertEqual(
                (
                    result["action"],
                    result["source"],
                    result["attempts"],
                    result["model"],
                    result["provider_model"],
                ),
                ("request_evidence", "live_kimi", 1, sup.MODEL, "backend_version"),
            )
            self.assertEqual(client.return_value.open.call_count, 1)
            self.assertEqual(call.kwargs["timeout"], 60)

    def test_custom_instruction_delivery(self):
        prompt = (
            "For this handoff, consider pausing when origin documents conflict with job receipts."
        )
        with (
            patch.dict(os.environ, {"MOONSHOT_API_KEY": self.key}),
            patch.object(sup.request, "build_opener") as client,
        ):
            client.return_value.open.return_value = io.BytesIO(
                json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {"action": "request_evidence", "reason": "补充来源记录。"}
                                    )
                                }
                            }
                        ]
                    }
                ).encode()
            )
            result = sup.decide(self.ready, self.allowed, prompt)
            metadata = json.loads(
                json.loads(client.return_value.open.call_args.args[0].data)["messages"][1][
                    "content"
                ]
            )
            self.assertEqual(metadata["review_instruction"], prompt)
            self.assertTrue(result["review_instruction_sent"])
        for sensitive in (
            "Include " + self.key,
            "sequence: kmilatgq",
            "kmilatgq",
            "acdefghiklmnpqrstvwy",
            "review the FGHKLMN entry",
            "A C D E F G H",
            "password: test-123",
        ):
            with self.subTest(sensitive=sensitive):
                self.assertIsNone(sup._review_instruction(sensitive, self.key))

    def test_malformed_or_unavailable_provider(self):
        errors = [
            b"<body>No JSON</body>",
            b"{}",
            json.dumps(
                {
                    "choices": [
                        {"message": {"content": json.dumps({"action": "rank", "reason": "bad"})}}
                    ]
                }
            ).encode(),
            b"x" * (sup.MAX_RESPONSE + 1),
            error.HTTPError(sup.ENDPOINT, 401, self.key, {}, io.BytesIO()),
            TimeoutError(self.key),
        ]
        with patch.dict(os.environ, {"MOONSHOT_API_KEY": self.key}):
            for fixture in errors:
                with (
                    self.subTest(fixture=type(fixture).__name__),
                    patch.object(sup.request, "build_opener") as client,
                ):
                    if isinstance(fixture, bytes):
                        client.return_value.open.return_value = io.BytesIO(fixture)
                    else:
                        client.return_value.open.side_effect = fixture
                    result = sup.decide(self.ready, self.allowed, "")
                    self.assertEqual(
                        (result["source"], result["action"], result["attempts"]),
                        ("fallback_rules", "send_for_review", 1),
                    )
                    self.assertIsNotNone(result["error"])
                    self.assertNotIn(self.key, json.dumps(result))

    def test_bad_caller_actions_or_counts(self):
        with self.assertRaises(ValueError):
            sup.decide(self.ready, ["order_samples"], "")
        with self.assertRaises(ValueError):
            sup.decide(dict(self.ready, complete_count=0), ["send_for_review"], "")
        with self.assertRaises(ValueError):
            sup.decide(dict(self.ready, complete_count=True), self.allowed, "")


if __name__ == "__main__":
    unittest.main()
