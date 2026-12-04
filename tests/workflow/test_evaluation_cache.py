import copy

import pytest
from sqlalchemy import update

from helixforge.evaluation_cache import EvaluationMemo
from helixforge.models import Candidate, ToolResult
from helixforge.store import Store, evaluation_cache


@pytest.fixture
def memo_context(settings, campaign):
    settings.tools["evaluator"].cache.enabled = True
    store = Store(settings)
    memo = EvaluationMemo(store, "evaluator", settings.tools["evaluator"])
    candidate = Candidate(id="first", sequence="A" * 60).model_dump(mode="json")
    payload = {
        "campaign": campaign.model_dump(mode="json"),
        "parameters": {},
        "seed": 42,
        "candidates": [candidate],
        "artifacts": {},
        "target_report": {},
    }
    output = Candidate(
        id="first",
        sequence="A" * 60,
        metrics={"synthetic_score": 0.9},
        metric_sources={"synthetic_score": "evaluator@fixture"},
    )
    return store, memo, payload, output


def remember(context):
    store, memo, payload, output = context
    keys = memo.keys(payload)
    memo.remember(keys, payload["candidates"], ToolResult(candidates=[output]), "source-job")
    return keys


def test_cache_remaps_identity_but_preserves_original_evidence(memo_context):
    store, memo, payload, output = memo_context
    original_keys = remember(memo_context)
    assert original_keys and store.cached_evaluation(original_keys["first"])
    payload["candidates"][0]["id"] = "different-run"
    hits, misses, keys = memo.lookup(payload)
    assert keys["different-run"] == original_keys["first"]
    assert not misses
    assert hits[0]["id"] == "different-run"
    assert hits[0]["metric_sources"]["synthetic_score"] == "evaluator@fixture"
    assert hits[0]["provenance"]["cache_reuse"]["job_id"] == "source-job"


@pytest.mark.parametrize(
    "change", ["seed", "parameters", "version", "revision", "sequence", "report"]
)
def test_semantic_or_model_changes_invalidate_cache(memo_context, change):
    store, memo, payload, output = memo_context
    remember(memo_context)
    if change == "seed":
        payload["seed"] += 1
    elif change == "parameters":
        payload["parameters"]["recycles"] = 10
    elif change == "version":
        memo.tool.version = "new-model"
    elif change == "revision":
        memo.tool.cache.revision = "new-input-contract"
    elif change == "sequence":
        payload["candidates"][0]["sequence"] = "G" * 60
    else:
        payload["target_report"]["mapping"] = {"A10": 100}
    hits, misses, keys = memo.lookup(payload)
    assert not hits and len(misses) == 1


def test_input_structures_are_content_addressed(memo_context, tmp_path):
    store, memo, payload, output = memo_context
    structure = tmp_path / "input.cif"
    structure.write_text("original")
    payload["candidates"][0]["structure"] = str(structure)
    remember(memo_context)
    other = tmp_path / "same-content.cif"
    other.write_text("original")
    payload["candidates"][0]["structure"] = str(other)
    assert memo.lookup(payload)[0]
    other.write_text("changed")
    assert not memo.lookup(payload)[0]


def test_changed_or_removed_output_artifacts_invalidate_cache(memo_context, tmp_path):
    store, memo, payload, output = memo_context
    predicted = tmp_path / "predicted.cif"
    predicted.write_text("predicted")
    output.structure = str(predicted)
    remember(memo_context)
    hits, _, _ = memo.lookup(payload)
    assert EvaluationMemo.valid_hits(hits)
    predicted.write_text("modified")
    assert not EvaluationMemo.valid_hits(hits)
    assert not memo.lookup(payload)[0]
    predicted.unlink()
    assert not memo.lookup(payload)[0]


def test_ttl_is_enforced(memo_context):
    store, memo, payload, output = memo_context
    keys = remember(memo_context)
    with store.engine.begin() as conn:
        conn.execute(
            update(evaluation_cache)
            .where(
                evaluation_cache.c.key == keys["first"],
            )
            .values(expires=0)
        )
    assert not memo.lookup(payload)[0]


def test_auxiliary_artifacts_are_not_unsafely_reused(memo_context):
    store, memo, payload, output = memo_context
    memo.remember(
        memo.keys(payload),
        payload["candidates"],
        ToolResult(
            candidates=[output],
            artifacts={"pae": "/provider-specific/pae.json"},
        ),
        "source-job",
    )
    assert not memo.lookup(payload)[0]


def test_local_source_changes_invalidate_cache(memo_context, tmp_path):
    store, memo, payload, output = memo_context
    script = tmp_path / "score.py"
    script.write_text("version-one")
    memo.tool.argv.append(str(script))
    remember(memo_context)
    assert memo.lookup(payload)[0]
    script.write_text("version-two")
    assert not memo.lookup(payload)[0]


def test_credentials_are_fingerprinted_not_persisted(memo_context, monkeypatch):
    store, memo, payload, output = memo_context
    memo.tool.api_key_env = "CACHE_TEST_KEY"
    monkeypatch.setenv("CACHE_TEST_KEY", "secret-one")
    keys = remember(memo_context)
    assert "secret-one" not in repr(store.cached_evaluation(keys["first"]))
    monkeypatch.setenv("CACHE_TEST_KEY", "secret-two")
    assert not memo.lookup(payload)[0]


def test_sequence_only_cache_requires_explicit_declaration(memo_context, tmp_path):
    store, memo, payload, output = memo_context
    memo.tool.cache.input_kind = "sequence"
    payload["candidates"][0]["structure"] = "/not-read-by-sequence-evaluator.cif"
    remember(memo_context)
    payload["candidates"][0]["structure"] = "/different-ignored-pose.cif"
    assert memo.lookup(payload)[0]
    memo.tool.cache.input_kind = "structure"
    assert not memo.lookup(payload)[0]


def test_frozen_hit_expiration_is_detected_before_consumption(memo_context):
    store, memo, payload, output = memo_context
    remember(memo_context)
    hits, _, _ = memo.lookup(payload)
    expired = copy.deepcopy(hits)
    expired[0]["provenance"]["cache_reuse"]["expires_at"] = 0
    assert not EvaluationMemo.valid_hits(expired)


def test_empty_or_malformed_cache_records_are_misses(memo_context):
    store, memo, payload, output = memo_context
    key = memo.keys(payload)["first"]
    store.cache_evaluation(key, {"files": {}, "candidate": {}}, 100)
    assert not memo.lookup(payload)[0]


def test_hashing_retries_one_transient_file_revision(tmp_path, monkeypatch):
    from helixforge import evaluation_cache
    from helixforge.files import file_hash

    path = tmp_path / "changing.txt"
    path.write_text("first")
    calls = []

    def transient_change(filename, *revision):
        calls.append(filename)
        if len(calls) == 1:
            path.write_text("second revision")
        return file_hash(path)

    monkeypatch.setattr(evaluation_cache, "_hash_at_revision", transient_change)
    assert evaluation_cache._content_hash(path) == file_hash(path)
    assert len(calls) == 2


def test_hashing_never_accepts_a_continuously_changing_file(tmp_path, monkeypatch):
    from helixforge import evaluation_cache

    path = tmp_path / "changing.txt"
    path.write_text("first")
    calls = []

    def continuous_change(filename, *revision):
        calls.append(filename)
        path.write_text(path.read_text() + ".")
        return "not-a-stable-hash"

    monkeypatch.setattr(evaluation_cache, "_hash_at_revision", continuous_change)
    with pytest.raises(OSError, match="File changed"):
        evaluation_cache._content_hash(path)
    assert len(calls) == 2
