"""Durable per-job supervisor, independent of the queue worker."""

import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from helixforge.adapters import (
    Cancelled,
    ToolFailure,
    collect_local,
    external_prediction,
    prepare_commands,
)
from helixforge.files import (
    command_environment,
    executable_path,
    file_hash,
    process_identity,
    read_json,
    write_json,
)
from helixforge.locking import try_exclusive
from helixforge.models import Tool


def metric_sources(candidate, provider: str, original: dict | None = None) -> dict[str, str]:
    sources = {}
    for name, value in candidate.metrics.items():
        if original and name in original["metrics"] and original["metrics"][name] == value:
            # Echoing an input score is not independent evaluation evidence.
            sources[name] = original["metric_sources"].get(name, "unverified")
        else:
            sources[name] = provider
    return sources


def stop_process(process):
    if os.name != "nt":
        import signal

        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            process.wait()
            return
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        return
    import psutil

    try:
        parent = psutil.Process(process.pid)
        processes = parent.children(recursive=True) + [parent]
    except psutil.NoSuchProcess:
        process.wait(timeout=5)
        return
    for item in processes:
        try:
            item.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(processes, timeout=5)
    for item in alive:
        try:
            item.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(alive, timeout=5)
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def supervise(folder: Path):
    with try_exclusive(folder / "runner.lock") as acquired:
        if not acquired:
            return
        if (folder / "terminal.json").exists():
            return
        launch = read_json(folder / "launch.json")
        tool = Tool.model_validate(launch["tool"])
        payload = launch["payload"]
        write_json(
            folder / "supervisor.json",
            {
                "pid": os.getpid(),
                "identity": process_identity(os.getpid()),
                "started": time.time(),
            },
        )
        deadline = time.monotonic() + tool.timeout_seconds
        terminal = {"status": "failed", "retryable": False}
        try:
            environment = command_environment(tool.environment)
            revision = None
            if tool.cwd and shutil.which("git"):
                git = subprocess.run(
                    ["git", "-C", tool.cwd, "rev-parse", "HEAD"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if git.returncode == 0:
                    revision = git.stdout.strip()
            checked_weights = {}
            for path, expected in tool.weight_hashes.items():
                weight = Path(path)
                if not weight.is_absolute():
                    weight = Path(tool.cwd or folder) / weight
                actual = file_hash(weight)
                if actual != expected:
                    raise ToolFailure(f"Weight hash mismatch: {path}")
                checked_weights[path] = actual
            source_manifest = {
                "declared_version": tool.version,
                "git_revision": revision,
                "executable": executable_path(tool.argv[0], tool.cwd or folder, environment)
                if tool.argv
                else None,
                "verified_weight_hashes": checked_weights,
            }
            write_json(folder / "execution_manifest.json", source_manifest)
            if (folder / "cancel").exists() and tool.kind != "alphafold_http":
                raise Cancelled("Cancellation requested")
            if tool.kind == "alphafold_http":
                result = external_prediction(tool, payload, folder, launch["id"], deadline)
            else:
                commands = prepare_commands(tool, payload, folder)
                environment["CUDA_VISIBLE_DEVICES"] = launch["gpu_id"] or ""
                environment["LANGSMITH_TRACING"] = "false"
                with (
                    (folder / "stdout.log").open("ab") as stdout,
                    (folder / "stderr.log").open("ab") as stderr,
                ):
                    for argv in commands:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Local tool execution timeout")
                        options = {}
                        if sys.platform == "win32":
                            options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                        else:
                            options["start_new_session"] = True
                        process = subprocess.Popen(
                            argv,
                            cwd=tool.cwd or folder,
                            env=environment,
                            stdout=stdout,
                            stderr=stderr,
                            **options,
                        )
                        try:
                            write_json(
                                folder / "child.json",
                                {
                                    "pid": process.pid,
                                    "identity": process_identity(process.pid),
                                    "argv": argv,
                                },
                            )
                            while process.poll() is None:
                                if (folder / "cancel").exists():
                                    raise Cancelled("Cancellation requested")
                                if time.monotonic() >= deadline:
                                    raise TimeoutError("Local tool execution timeout")
                                time.sleep(0.1)
                        finally:
                            stop_process(process)
                        if process.returncode:
                            raise ToolFailure(
                                f"Tool exited with code {process.returncode}",
                                retryable=process.returncode in tool.retry_exit_codes,
                            )
                result = collect_local(tool, folder)
            provider = f"{launch['tool_name']}@{tool.version}"
            result.artifacts["execution_manifest"] = str(folder / "execution_manifest.json")
            original_candidates = (
                {candidate["id"]: candidate for candidate in payload["candidates"]}
                if tool.role == "evaluate"
                else {}
            )
            for candidate in result.candidates:
                if tool.role != "evaluate":
                    candidate.id = f"{launch['id']}.{candidate.id}"
                    candidate.provenance.update(
                        {
                            "job_id": launch["id"],
                            "seed": payload["seed"],
                            "tool": launch["tool_name"],
                            "version": tool.version,
                            "weight_hashes": tool.weight_hashes,
                            "execution_manifest": source_manifest,
                            "input_hash": file_hash(folder / "launch.json"),
                        }
                    )
                candidate.metric_sources = metric_sources(
                    candidate,
                    provider,
                    original_candidates.get(candidate.id),
                )
            result_path = folder / "normalized.json"
            write_json(result_path, result.model_dump(mode="json"))
            terminal = {
                "status": "succeeded",
                "result": result.model_dump(mode="json"),
                "result_hash": file_hash(result_path),
                "retryable": False,
            }
        except Cancelled as error:
            terminal.update(status="cancelled", error=str(error))
        except ToolFailure as error:
            terminal.update(
                error=str(error),
                retryable=error.retryable,
                uncertain=error.uncertain,
            )
        except Exception as error:
            terminal.update(error=f"{type(error).__name__}: {error}")
            if tool.kind == "alphafold_http" and any(
                (folder / name).exists() for name in ("external.json", "submission.json")
            ):
                terminal["uncertain"] = True
            with (folder / "runner-error.log").open("a") as stream:
                traceback.print_exc(file=stream)
        write_json(folder / "terminal.json", terminal | {"finished": time.time()})


if __name__ == "__main__":
    supervise(Path(sys.argv[1]).resolve())
