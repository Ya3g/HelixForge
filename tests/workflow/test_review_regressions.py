import csv
import os
import signal
import time

import httpx
import pytest

from helixforge.adapters import ToolFailure, collect_local, external_prediction
from helixforge.evaluation_cache import EvaluationMemo
from helixforge.files import write_json
from helixforge.models import Candidate, Tool, ToolResult
from helixforge.runtime import Runtime


def external_tool():
    return Tool(
        kind="alphafold_http",
        role="evaluate",
        modalities=["minibinder"],
        base_url="https://example.test",
        version="fixture",
        timeout_seconds=1,
        max_attempts=2,
    )


def test_cancel_of_external_retry_retains_unconfirmed_execution(settings, campaign):
    settings.tools["external"] = external_tool()
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    job_id = runtime.store.enqueue(run_id, "external", "external", {}, campaign.budget)
    runtime.store.claim()
    runtime.store.set_job(job_id, status="queued")
    runtime.store.cancel(run_id)
    assert runtime.store.job(job_id)["status"] == "uncertain"
    assert "remote" in runtime.store.job(job_id)["error"].lower()


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group contract")
def test_process_group_is_cleaned_even_if_its_parent_has_exited(monkeypatch):
    from helixforge import runner

    calls = []

    class ExitedParent:
        pid = 123456

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: calls.append((pid, sig)))
    runner.stop_process(ExitedParent())
    assert calls == [(123456, signal.SIGTERM), (123456, signal.SIGKILL)]


def test_bc2_structure_lookup_does_not_match_another_design_prefix(tmp_path):
    folder = tmp_path / "bc2" / "3_Ranked"
    folder.mkdir(parents=True)
    with (folder / "!_Ranked.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["design", "Binder_Sequence"])
        writer.writeheader()
        writer.writerow({"design": "binder1", "Binder_Sequence": "A" * 60})
    (folder / "binder10.cif").touch()
    tool = Tool(
        kind="bindcraft2",
        role="generate",
        modalities=["minibinder"],
        argv=["bindcraft"],
        version="fixture",
    )
    assert collect_local(tool, tmp_path).candidates[0].structure is None


@pytest.mark.parametrize("lookup_mode", ["relative", "path_override"])
@pytest.mark.skipif(os.name == "nt", reason="POSIX executable fixture")
def test_cache_fingerprints_the_executable_used_by_the_tool(
    settings,
    campaign,
    tmp_path,
    lookup_mode,
):
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    executable = binary_dir / "review-scorer"
    executable.write_text("#!/bin/sh\nexit 0\n")
    executable.chmod(0o755)
    tool = settings.tools["evaluator"]
    tool.cache.enabled = True
    tool.cwd = str(binary_dir)
    if lookup_mode == "relative":
        tool.argv = ["./review-scorer"]
    else:
        tool.argv = ["review-scorer"]
        tool.environment = {"PATH": str(binary_dir)}
    runtime = Runtime(settings)
    memo = EvaluationMemo(runtime.store, "evaluator", tool)
    candidate = Candidate(id="candidate", sequence="A" * 60)
    payload = {
        "campaign": campaign.model_dump(mode="json"),
        "parameters": {},
        "seed": 42,
        "candidates": [candidate.model_dump(mode="json")],
        "target_report": {},
        "artifacts": {},
    }
    output = candidate.model_copy(deep=True)
    output.metrics = {"score": 0.9}
    output.metric_sources = {"score": "evaluator@fixture"}
    memo.remember(
        memo.keys(payload), payload["candidates"], ToolResult(candidates=[output]), "source"
    )
    assert memo.lookup(payload)[0]
    executable.write_text("#!/bin/sh\nexit 1\n")
    assert not memo.lookup(payload)[0]


def test_revoked_credentials_do_not_report_an_existing_remote_job_as_stopped(tmp_path):
    write_json(tmp_path / "external.json", {"job_id": "still-running"})
    tool = external_tool()
    tool.api_key_env = "DELIBERATELY_MISSING_REVIEW_CREDENTIAL"
    with pytest.raises(ToolFailure) as caught:
        external_prediction(tool, {}, tmp_path, "idempotency", time.monotonic() + 10)
    assert caught.value.uncertain


def test_cancellation_before_first_submission_does_not_create_a_remote_job(tmp_path, monkeypatch):
    from helixforge.adapters import Cancelled

    requests = []
    real_client = httpx.Client
    monkeypatch.setattr(
        "helixforge.adapters.httpx.Client",
        lambda **kwargs: real_client(
            transport=httpx.MockTransport(
                lambda request: (
                    requests.append(request) or httpx.Response(200, json={"job_id": "new"})
                ),
            ),
            **kwargs,
        ),
    )
    (tmp_path / "cancel").touch()
    with pytest.raises(Cancelled):
        external_prediction(external_tool(), {}, tmp_path, "idempotency", time.monotonic() + 10)
    assert not requests


def test_cancel_claim_race_does_not_free_an_uncertain_remote_slot(settings, campaign):
    settings.tools["external"] = external_tool()
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    remote = runtime.store.enqueue(run_id, "external", "external", {}, campaign.budget)
    runtime.store.claim()
    runtime.store.cancel(run_id)
    # A worker may have read the old cancellation flag before queueing a retry.
    runtime.store.set_job(remote, status="queued")
    other_run = runtime.create(campaign)
    runtime.store.enqueue(other_run, "other", "generator", {}, campaign.budget)
    assert runtime.store.claim() is None
    assert runtime.store.job(remote)["status"] == "uncertain"


def test_external_retry_backoff_keeps_its_concurrency_reservation(settings, campaign):
    from sqlalchemy import update

    from helixforge.store import jobs

    settings.tools["external"] = external_tool()
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    remote = runtime.store.enqueue(run_id, "external", "external", {}, campaign.budget)
    runtime.store.claim()
    runtime.store.set_job(remote, status="queued")
    other_run = runtime.create(campaign)
    runtime.store.enqueue(other_run, "other", "generator", {}, campaign.budget)
    assert runtime.store.claim() is None
    with runtime.store.engine.begin() as conn:
        conn.execute(update(jobs).where(jobs.c.id == remote).values(updated=time.time() - 10))
    assert runtime.store.claim()["id"] == remote


def test_supervisor_does_not_skip_cancelling_a_preexisting_remote_job(
    settings,
    tmp_path,
    monkeypatch,
):
    from helixforge import runner
    from helixforge.adapters import Cancelled

    requests = []
    tool = external_tool()
    write_json(tmp_path / "external.json", {"job_id": "remote"})
    write_json(
        tmp_path / "launch.json",
        {
            "id": "local",
            "tool_name": "external",
            "tool": tool.model_dump(mode="json"),
            "payload": {},
            "gpu_id": None,
        },
    )
    (tmp_path / "cancel").touch()

    def cancel_remote(*args):
        requests.append("cancelled")
        raise Cancelled("Provider confirmed cancellation")

    monkeypatch.setattr(runner, "external_prediction", cancel_remote)
    runner.supervise(tmp_path)
    assert requests == ["cancelled"]
    from helixforge.files import read_json

    assert read_json(tmp_path / "terminal.json")["status"] == "cancelled"


def test_retry_waits_for_the_previous_supervisor_to_exit(settings, campaign):
    from helixforge.files import process_identity
    from helixforge.worker import Worker

    settings.tools["generator"].max_attempts = 2
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    job = runtime.store.enqueue(run_id, "retry", "generator", {}, campaign.budget)
    runtime.store.claim()
    folder = runtime.store.job_dir(job)
    write_json(
        folder / "supervisor.json",
        {
            "pid": os.getpid(),
            "identity": process_identity(os.getpid()),
            "started": time.time(),
        },
    )
    write_json(
        folder / "terminal.json",
        {
            "status": "failed",
            "retryable": True,
            "finished": time.time(),
            "error": "fixture",
        },
    )
    Worker(settings, runtime.store).tick()
    assert runtime.store.job(job)["status"] == "starting"
    assert (folder / "terminal.json").is_file()
    assert not (folder / "attempt-1").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group contract")
def test_real_process_group_cleanup_kills_a_term_resistant_orphan(tmp_path):
    import subprocess
    import sys

    from helixforge.files import process_identity
    from helixforge.runner import stop_process

    ready = tmp_path / "ready"
    parent_code = (
        "import subprocess,sys,time,pathlib;"
        "child=subprocess.Popen([sys.executable,'-c',"
        "'import signal,time,pathlib,os;signal.signal(signal.SIGTERM,signal.SIG_IGN);"
        'pathlib.Path(__import__("sys").argv[1]).write_text(str(os.getpid()));time.sleep(60)\','
        "sys.argv[1]]);"
        "\nwhile not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.01)\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-c", parent_code, str(ready)],
        start_new_session=True,
    )
    try:
        parent.wait(timeout=10)
        child_pid = int(ready.read_text())
        assert process_identity(child_pid) is not None
        stop_process(parent)
        deadline = time.monotonic() + 5
        while process_identity(child_pid) is not None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert process_identity(child_pid) is None
    finally:
        try:
            os.killpg(parent.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        parent.wait(timeout=5)


def test_corrupt_submission_metadata_is_an_uncertain_failure(tmp_path):
    write_json(tmp_path / "submission.json", ["not", "a", "record"])
    with pytest.raises(ToolFailure) as caught:
        external_prediction(external_tool(), {}, tmp_path, "idempotency", time.monotonic() + 10)
    assert caught.value.uncertain


def test_unresolved_job_relative_weights_do_not_enable_cache_reuse(
    settings, campaign, tmp_path, monkeypatch
):
    from helixforge.files import file_hash

    monkeypatch.chdir(tmp_path)
    weights = tmp_path / "weights.bin"
    weights.write_bytes(b"fixture")
    tool = settings.tools["evaluator"]
    tool.cache.enabled = True
    tool.weight_hashes = {"weights.bin": file_hash(weights)}
    runtime = Runtime(settings)
    payload = {
        "campaign": campaign.model_dump(mode="json"),
        "parameters": {},
        "seed": 42,
        "candidates": [Candidate(id="candidate", sequence="A" * 60).model_dump(mode="json")],
        "target_report": {},
        "artifacts": {},
    }
    assert EvaluationMemo(runtime.store, "evaluator", tool).keys(payload) == {}


def test_vhh_format_flag_requires_an_actual_configured_evaluator_source(campaign):
    from helixforge.science import assess

    spec = type(campaign).model_validate(
        campaign.model_dump()
        | {
            "label": "TNFR1",
            "modality": "VHH",
            "lengths": [100, 150],
            "target": {
                "name": "synthetic",
                "accession": "P19438-1",
                "start": 1,
                "end": 211,
                "sequence": "A" * 211,
            },
            "policy": {},
            "evaluators": ["numbering"],
        }
    )
    candidate = Candidate(
        id="vhh",
        sequence="A" * 120,
        cdr_sequence="G" * 30,
        metrics={"vhh_format_valid": 1},
        metric_sources={"vhh_format_valid": "generator@fixture"},
    )
    assert assess([candidate.model_dump()], spec)[1] == []
    candidate.metric_sources["vhh_format_valid"] = "numbering@fixture"
    assert assess([candidate.model_dump()], spec)[1] == ["vhh"]


def test_unverified_vhh_flags_do_not_mask_a_fresh_numbering_evaluation(settings, campaign):
    from helixforge.workflow import Workflow

    spec = type(campaign).model_validate(
        campaign.model_dump()
        | {
            "label": "TNFR1",
            "modality": "VHH",
            "lengths": [100, 150],
            "target": {
                "name": "synthetic",
                "accession": "P19438-1",
                "start": 1,
                "end": 211,
                "sequence": "A" * 211,
            },
            "policy": {},
        }
    )
    runtime = Runtime(settings)
    run_id = runtime.store.create_run(spec.model_dump(mode="json"))
    candidate = Candidate(
        id="vhh",
        sequence="A" * 120,
        metrics={"vhh_format_valid": 1},
        metric_sources={"vhh_format_valid": "generator@fixture"},
    )
    result = Workflow(settings, runtime.store).prefilter(
        {
            "run_id": run_id,
            "spec": spec.model_dump(mode="json"),
            "round": 1,
            "index": 0,
            "round_candidates": [candidate.model_dump(mode="json")],
            "candidates": [],
        }
    )
    screened = result["round_candidates"][0]
    assert "vhh_format_valid" not in screened["metrics"]
    assert screened["provenance"]["unverified_vhh_format"]["value"] == 1
