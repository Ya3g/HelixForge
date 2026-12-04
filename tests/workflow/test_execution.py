import time

import pytest

from helixforge.files import read_json
from helixforge.models import GPU, Budget
from helixforge.runtime import Runtime
from helixforge.store import Store
from helixforge.worker import Worker


def complete(worker, store, job_id, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        worker.tick()
        job = store.job(job_id)
        if job["status"] in ("failed", "cancelled", "succeeded", "uncertain"):
            for process in worker.children:
                process.wait(timeout=5)
            return job
        time.sleep(0.1)
    pytest.fail("Job did not reach a terminal state")


def test_idempotency_and_gpu_reservations(settings, campaign):
    settings.gpus = [GPU(id="0", capacity_mb=4000)]
    settings.max_concurrent_jobs = 2
    settings.tools["generator"].gpu_memory_mb = 3000
    store = Store(settings)
    run = store.create_run(campaign.model_dump(mode="json"))
    first = store.enqueue(run, "one", "generator", {}, Budget())
    assert first == store.enqueue(run, "one", "generator", {}, Budget())
    with pytest.raises(ValueError, match="different inputs"):
        store.enqueue(run, "one", "generator", {"changed": True}, Budget())
    store.enqueue(run, "two", "generator", {}, Budget())
    assert store.claim()["gpu_id"] == "0"
    assert store.claim() is None


def test_running_supervisor_survives_worker_restart(settings, campaign):
    runtime = Runtime(settings)
    run = runtime.create(campaign)
    result = runtime.advance(run)
    job_id = result["state"]["job_id"]
    original = Worker(settings, runtime.store)
    original.tick()
    terminal = complete(Worker(settings, runtime.store), runtime.store, job_id)
    assert terminal["status"] == "succeeded"
    assert terminal["attempt"] == 1
    for process in original.children:
        process.wait(timeout=5)


def test_timeout_stops_process(settings, campaign):
    settings.tools["generator"].argv[2] = "sleep"
    settings.tools["generator"].timeout_seconds = 1
    runtime = Runtime(settings)
    run = runtime.create(campaign)
    job_id = runtime.advance(run)["state"]["job_id"]
    job = complete(Worker(settings, runtime.store), runtime.store, job_id)
    assert job["status"] == "failed"
    assert "timeout" in job["error"]
    child = read_json(runtime.store.job_dir(job_id) / "child.json")
    from helixforge.files import process_identity

    assert process_identity(child["pid"]) is None


def test_infrastructure_retry_is_bounded(settings, campaign):
    tool = settings.tools["generator"]
    tool.argv[2] = "retry"
    tool.max_attempts = 2
    tool.retry_exit_codes = [75]
    runtime = Runtime(settings)
    run = runtime.create(campaign)
    job_id = runtime.advance(run)["state"]["job_id"]
    job = complete(Worker(settings, runtime.store), runtime.store, job_id)
    assert job["status"] == "succeeded"
    assert job["attempt"] == 2
    assert (runtime.store.job_dir(job_id) / "attempt-1" / "terminal.json").is_file()


def test_cancellation_reaches_supervisor(settings, campaign):
    settings.tools["generator"].argv[2] = "sleep"
    runtime = Runtime(settings)
    run = runtime.create(campaign)
    job_id = runtime.advance(run)["state"]["job_id"]
    worker = Worker(settings, runtime.store)
    worker.tick()
    runtime.store.cancel(run)
    job = complete(worker, runtime.store, job_id)
    assert job["status"] == "cancelled"


def test_uncertain_job_is_never_relaunched(settings, campaign):
    runtime = Runtime(settings)
    run = runtime.create(campaign)
    job_id = runtime.advance(run)["state"]["job_id"]
    runtime.store.claim()
    runtime.store.set_job(job_id, started=time.time() - 30)
    worker = Worker(settings, runtime.store)
    worker.tick()
    assert runtime.store.job(job_id)["status"] == "uncertain"
    worker.tick()
    assert runtime.store.job(job_id)["attempt"] == 1
    with pytest.raises(ValueError, match="Confirm"):
        runtime.store.resolve(job_id, "checked", False)
    runtime.store.resolve(job_id, "No supervisor or child was started", True)
    assert runtime.store.job(job_id)["status"] == "failed"


def test_live_gpu_memory_can_block_dispatch(settings, campaign):
    settings.gpus = [GPU(id="0", capacity_mb=40000)]
    settings.tools["generator"].gpu_memory_mb = 20000
    store = Store(settings)
    run = store.create_run(campaign.model_dump(mode="json"))
    store.enqueue(run, "gpu", "generator", {}, Budget())
    assert store.claim({"0": 10000}) is None
    assert store.claim({"0": 30000})["gpu_id"] == "0"


def test_external_job_budget(settings, campaign):
    from helixforge.models import Tool

    settings.tools["alphafold"] = Tool(
        kind="alphafold_http",
        role="evaluate",
        modalities=["minibinder"],
        base_url="https://example.test",
        version="fixture",
        timeout_seconds=1,
    )
    store = Store(settings)
    run = store.create_run(campaign.model_dump(mode="json"))
    with pytest.raises(ValueError, match="External"):
        store.enqueue(run, "external", "alphafold", {}, Budget(max_external_jobs=0))


def test_configured_weights_are_verified_before_execution(settings, campaign, tmp_path):
    weight = tmp_path / "weights.bin"
    weight.write_bytes(b"fixture")
    settings.tools["generator"].weight_hashes = {str(weight): "incorrect"}
    runtime = Runtime(settings)
    run = runtime.create(campaign)
    job_id = runtime.advance(run)["state"]["job_id"]
    job = complete(Worker(settings, runtime.store), runtime.store, job_id)
    assert job["status"] == "failed"
    assert "Weight hash mismatch" in job["error"]
    assert not (runtime.store.job_dir(job_id) / "child.json").exists()


def test_child_is_cleaned_up_if_metadata_write_fails(settings, campaign, tmp_path, monkeypatch):
    from helixforge import runner
    from helixforge.files import write_json

    settings.tools["generator"].argv[2] = "sleep"
    write_json(
        tmp_path / "launch.json",
        {
            "id": "fixture",
            "tool_name": "generator",
            "tool": settings.tools["generator"].model_dump(mode="json"),
            "gpu_id": None,
            "payload": {
                "campaign": campaign.model_dump(mode="json"),
                "parameters": {},
                "seed": 42,
                "artifacts": {},
                "candidates": [],
            },
        },
    )
    stopped = []
    original_stop = runner.stop_process

    def failing_write(path, data):
        if path.name == "child.json":
            raise OSError("Synthetic metadata write failure")
        return write_json(path, data)

    def stop(process):
        original_stop(process)
        stopped.append(process.returncode)

    monkeypatch.setattr(runner, "write_json", failing_write)
    monkeypatch.setattr(runner, "stop_process", stop)
    runner.supervise(tmp_path)
    assert stopped and stopped[0] is not None
    assert "metadata write failure" in read_json(tmp_path / "terminal.json")["error"]


def test_worker_polling_only_loads_active_job_metadata(settings, campaign):
    store = Store(settings)
    run_id = store.create_run(campaign.model_dump(mode="json"))
    completed = store.enqueue(run_id, "old", "generator", {"large": "payload"}, campaign.budget)
    active = store.enqueue(run_id, "active", "generator", {"large": "payload"}, campaign.budget)
    store.set_job(completed, status="succeeded", result={"large": "result"})
    store.set_job(active, status="running")
    rows = store.active_jobs()
    assert [row["id"] for row in rows] == [active]
    assert "payload" not in rows[0]
    assert "result" not in rows[0]
