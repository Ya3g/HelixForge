import json
import time

import httpx
import pytest

from helixforge.adapters import ToolFailure, collect_local, external_prediction, prepare_commands
from helixforge.files import read_json, write_json
from helixforge.models import Tool


def test_bindcraft_has_bounded_budget_and_isolation(campaign, tmp_path):
    campaign.target.chains = ["A"]
    campaign.target.structure = "/tmp/target.pdb"
    tool = Tool(
        kind="bindcraft2",
        role="generate",
        modalities=["minibinder", "VHH"],
        argv=["bindcraft"],
        version="fixture",
    )
    payload = {
        "campaign": campaign.model_dump(mode="json"),
        "parameters": {},
        "seed": 42,
        "artifacts": {},
    }
    command = prepare_commands(tool, payload, tmp_path)[0]
    generated = read_json(tmp_path / "bc2.json")
    assert command[:2] == ["bindcraft", "design"]
    assert generated["max_trajectories"] == 20
    assert generated["workers_per_gpu"] == 1
    assert generated["project_folder"] == str(tmp_path / "bc2")
    payload["parameters"] = {"project_folder": "/unsafe"}
    with pytest.raises(ToolFailure, match="Protected"):
        prepare_commands(tool, payload, tmp_path)


def test_rfdiffusion_command_and_backbone_collection(campaign, tmp_path):
    campaign.target.chains = ["A"]
    campaign.target.structure = "/tmp/target.pdb"
    campaign.target.hotspots = ["A10"]
    tool = Tool(
        kind="rfdiffusion",
        role="generate",
        modalities=["minibinder"],
        argv=["python", "scripts/run_inference.py"],
        version="fixture",
    )
    command = prepare_commands(
        tool,
        {
            "campaign": campaign.model_dump(mode="json"),
            "parameters": {"contigs": "A1-100/0 60-80", "num_designs": 2},
            "seed": 42,
        },
        tmp_path,
    )[0]
    assert "contigmap.contigs=[A1-100/0 60-80]" in command
    assert "inference.design_startnum=42" in command
    assert "ppi.hotspot_res=[A10]" in command
    pdb = tmp_path / "backbones" / "design_42.pdb"
    pdb.touch()
    result = collect_local(tool, tmp_path)
    assert list(result.artifacts.values()) == [str(pdb)]


def test_proteinmpnn_requires_explicit_chain_and_ignores_native_sequence(tmp_path):
    pdb = tmp_path / "backbone.pdb"
    pdb.write_text(
        "ATOM      1  CA  ALA B   1      10.000  10.000  10.000  1.00 90.00           C  \n"
        "TER\nEND\n"
    )
    tool = Tool(
        kind="proteinmpnn",
        role="transform",
        modalities=["minibinder"],
        argv=["python", "protein_mpnn_run.py"],
        version="fixture",
    )
    payload = {
        "parameters": {"binder_chain": "B"},
        "seed": 42,
        "artifacts": {"backbone:parent": str(pdb)},
    }
    commands = prepare_commands(tool, payload, tmp_path)
    assert commands[0][commands[0].index("--pdb_path_chains") + 1] == "B"
    fasta = tmp_path / "mpnn-0" / "seqs" / "backbone.fa"
    fasta.parent.mkdir(parents=True)
    fasta.write_text(">native\nAAAA\n>sample=1\nACDE\n")
    result = collect_local(tool, tmp_path)
    assert len(result.candidates) == 1
    assert result.candidates[0].sequence == "ACDE"
    assert result.candidates[0].parent_id == "parent"


def test_http_contract_idempotency_auth_and_resume(tmp_path, monkeypatch):
    observed = []
    real_client = httpx.Client

    def handler(request):
        observed.append(request)
        assert request.headers["Idempotency-Key"] == "local-job"
        assert request.headers["Authorization"] == "Bearer fixture-secret"
        if request.method == "POST":
            return httpx.Response(200, json={"job_id": "remote-job"})
        if request.url.path.endswith("/result"):
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "id": "candidate",
                            "sequence": "A" * 60,
                            "metrics": {"af3_ipSAE": 0.8},
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"status": "succeeded"})

    monkeypatch.setenv("AF_TEST_KEY", "fixture-secret")
    monkeypatch.setattr(
        "helixforge.adapters.httpx.Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    tool = Tool(
        kind="alphafold_http",
        role="evaluate",
        modalities=["minibinder"],
        version="fixture",
        base_url="https://example.test",
        api_key_env="AF_TEST_KEY",
    )
    result = external_prediction(tool, {}, tmp_path, "local-job", time.monotonic() + 10)
    assert result.candidates[0].metrics["af3_ipSAE"] == 0.8
    external_prediction(tool, {}, tmp_path, "local-job", time.monotonic() + 10)
    assert len([item for item in observed if item.method == "POST"]) == 1
    assert "fixture-secret" not in json.dumps(read_json(tmp_path / "external.json"))


def test_external_transient_failure_preserves_uncertainty(tmp_path, monkeypatch):
    real_client = httpx.Client
    monkeypatch.setattr(
        "helixforge.adapters.httpx.Client",
        lambda **kwargs: real_client(
            transport=httpx.MockTransport(lambda request: httpx.Response(503)),
            **kwargs,
        ),
    )
    tool = Tool(
        kind="alphafold_http",
        role="evaluate",
        modalities=["minibinder"],
        version="fixture",
        base_url="https://example.test",
    )
    with pytest.raises(ToolFailure) as caught:
        external_prediction(tool, {}, tmp_path, "idempotency-key", time.monotonic() + 10)
    assert caught.value.retryable and caught.value.uncertain


def test_missing_external_credential_fails_before_network(tmp_path):
    tool = Tool(
        kind="alphafold_http",
        role="evaluate",
        modalities=["minibinder"],
        version="fixture",
        base_url="https://example.test",
        api_key_env="DELIBERATELY_MISSING_KEY",
    )
    with pytest.raises(ToolFailure, match="Missing credential"):
        external_prediction(tool, {}, tmp_path, "local-job", time.monotonic() + 10)


def test_uncertain_remote_cancellation_is_not_reported_as_cancelled(tmp_path, monkeypatch):
    real_client = httpx.Client
    write_json(tmp_path / "external.json", {"job_id": "existing-job"})
    (tmp_path / "cancel").touch()
    monkeypatch.setattr(
        "helixforge.adapters.httpx.Client",
        lambda **kwargs: real_client(
            transport=httpx.MockTransport(lambda request: httpx.Response(503)),
            **kwargs,
        ),
    )
    tool = Tool(
        kind="alphafold_http",
        role="evaluate",
        modalities=["minibinder"],
        version="fixture",
        base_url="https://example.test",
    )
    with pytest.raises(ToolFailure) as caught:
        external_prediction(tool, {}, tmp_path, "job", time.monotonic() + 10)
    assert caught.value.uncertain


def test_malformed_submission_response_requires_reconciliation(tmp_path, monkeypatch):
    real_client = httpx.Client
    monkeypatch.setattr(
        "helixforge.adapters.httpx.Client",
        lambda **kwargs: real_client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
            **kwargs,
        ),
    )
    tool = Tool(
        kind="alphafold_http",
        role="evaluate",
        modalities=["minibinder"],
        version="fixture",
        base_url="https://example.test",
    )
    with pytest.raises(ToolFailure) as caught:
        external_prediction(tool, {}, tmp_path, "idempotency-key", time.monotonic() + 10)
    assert caught.value.uncertain


def test_corrupt_remote_reference_never_resubmits(tmp_path):
    (tmp_path / "external.json").write_text("corrupt")
    tool = Tool(
        kind="alphafold_http",
        role="evaluate",
        modalities=["minibinder"],
        version="fixture",
        base_url="https://example.test",
    )
    with pytest.raises(ToolFailure) as caught:
        external_prediction(tool, {}, tmp_path, "idempotency-key", time.monotonic() + 10)
    assert caught.value.uncertain


def test_echoed_scores_keep_their_original_provider():
    from helixforge.models import Candidate
    from helixforge.runner import metric_sources

    original = Candidate(
        id="candidate",
        sequence="A" * 60,
        metrics={"bc2_score": 0.9},
        metric_sources={"bc2_score": "bindcraft2@fixture"},
    )
    evaluated = original.model_copy(deep=True)
    evaluated.metrics["af3_score"] = 0.8
    assert metric_sources(evaluated, "alphafold@fixture", original.model_dump()) == {
        "bc2_score": "bindcraft2@fixture",
        "af3_score": "alphafold@fixture",
    }
