"""Queue dispatch, conservative recovery, and GPU reservations."""

import csv
import io
import subprocess
import sys
import time

from helixforge.files import process_identity, read_json, write_json
from helixforge.locking import try_exclusive
from helixforge.models import Settings
from helixforge.store import Store


class Worker:
    def __init__(self, settings: Settings, store: Store):
        self.settings, self.store = settings, store
        self.children = []

    def tick(self):
        with try_exclusive(self.store.root / "worker.lock") as acquired:
            if not acquired:
                return
            self._tick()

    def _tick(self):
        for process in self.children[:]:
            if process.poll() is not None:
                self.children.remove(process)
        for job in self.store.active_jobs():
            folder = self.store.job_dir(job["id"])
            if self.store.run(job["run_id"])["cancelled"]:
                (folder / "cancel").touch()
            terminal_path = folder / "terminal.json"
            if terminal_path.exists():
                terminal = read_json(terminal_path)
                supervisor_path = folder / "supervisor.json"
                elapsed = None
                if supervisor_path.exists() and terminal.get("finished") is not None:
                    started = read_json(supervisor_path).get("started")
                    if started is not None:
                        elapsed = max(0, terminal["finished"] - started)
                run = self.store.run(job["run_id"])
                tool = run["config"]["tools"][job["tool"]]
                retry = (
                    terminal["status"] == "failed"
                    and terminal.get("retryable")
                    and job["attempt"] < tool["max_attempts"]
                    and not run["cancelled"]
                )
                if retry:
                    if supervisor_path.exists():
                        identity = read_json(supervisor_path)
                        if identity.get("identity") is not None and (
                            process_identity(identity["pid"]) == identity["identity"]
                        ):
                            continue
                    archive = folder / f"attempt-{job['attempt']}"
                    archive.mkdir(exist_ok=True)
                    for name in (
                        "terminal.json",
                        "supervisor.json",
                        "child.json",
                        "normalized.json",
                        "result.json",
                    ):
                        path = folder / name
                        if path.exists():
                            path.replace(archive / name)
                    self.store.set_job(job["id"], status="queued", error=terminal.get("error"))
                else:
                    status = "uncertain" if terminal.get("uncertain") else terminal["status"]
                    if status == "uncertain" and job["status"] == "uncertain":
                        continue
                    self.store.set_job(
                        job["id"],
                        status=status,
                        result=terminal.get("result"),
                        error=terminal.get("error"),
                    )
                self.store.event(
                    job["run_id"],
                    "job_attempt_finished",
                    {
                        "job_id": job["id"],
                        "attempt": job["attempt"],
                        "status": terminal["status"],
                        "retry": bool(retry),
                        "result_hash": terminal.get("result_hash"),
                        "error": terminal.get("error"),
                        "elapsed_seconds": elapsed,
                        "gpu_id": job["gpu_id"],
                        "candidate_count": len(
                            (terminal.get("result") or {}).get("candidates", [])
                        ),
                    },
                )
                continue
            supervisor = folder / "supervisor.json"
            alive = False
            if supervisor.exists():
                identity = read_json(supervisor)
                alive = (
                    identity["identity"] is not None
                    and process_identity(identity["pid"]) == identity["identity"]
                )
            if alive:
                if job["status"] != "running":
                    self.store.set_job(job["id"], status="running")
            elif (
                job["status"] != "uncertain"
                and time.time() - (job["started"] or job["updated"]) > 15
            ):
                self.store.set_job(
                    job["id"],
                    status="uncertain",
                    error="Supervisor unavailable. Reconcile child/remote job before resolving.",
                )
                self.store.event(job["run_id"], "execution_uncertain", {"job_id": job["id"]})
        free = None
        if self.settings.gpus and self.settings.probe_gpu_memory:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,uuid,memory.free",
                    "--format=csv,noheader,nounits",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=10,
            )
            free = {}
            for index, uuid, memory in csv.reader(io.StringIO(result.stdout)):
                free[index.strip()] = free[uuid.strip()] = max(0, int(memory.strip()) - 512)
        job = self.store.claim(free)
        if job:
            run = self.store.run(job["run_id"])
            folder = self.store.job_dir(job["id"])
            write_json(
                folder / "launch.json",
                {
                    "id": job["id"],
                    "tool_name": job["tool"],
                    "tool": run["config"]["tools"][job["tool"]],
                    "payload": job["payload"],
                    "gpu_id": job["gpu_id"],
                },
            )
            popen_options = {}
            if sys.platform == "win32":
                popen_options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                popen_options["start_new_session"] = True
            try:
                with (folder / "supervisor.log").open("ab") as log:
                    self.children.append(
                        subprocess.Popen(
                            [sys.executable, "-m", "helixforge.runner", str(folder)],
                            stdout=log,
                            stderr=log,
                            **popen_options,
                        )
                    )
            except OSError as error:
                self.store.set_job(job["id"], status="failed", error=str(error))

    def serve(self, interval: float = 1):
        try:
            while True:
                self.tick()
                time.sleep(interval)
        except KeyboardInterrupt:
            # Supervisors continue independently and can be reconciled by the next worker.
            return
