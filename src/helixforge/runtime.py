"""Persistent graph sessions and run-level execution locks."""

import copy
import os
from contextlib import contextmanager
from pathlib import Path

from langgraph.types import Command

from helixforge.locking import try_exclusive
from helixforge.models import Campaign, Settings, load_json
from helixforge.store import TERMINAL, Store
from helixforge.workflow import Workflow, validate_campaign


def load_settings(path: str) -> Settings:
    location = Path(path).resolve()
    settings = load_json(location, Settings)
    base = location.parent
    settings.data_dir = str((base / settings.data_dir).resolve())
    for tool in settings.tools.values():
        if tool.cwd:
            tool.cwd = str((base / tool.cwd).resolve())
    return settings


def load_campaign(path: str) -> Campaign:
    location = Path(path).resolve()
    spec = load_json(location, Campaign)
    if spec.target.structure:
        spec.target.structure = str((location.parent / spec.target.structure).resolve())
    return spec


@contextmanager
def checkpoint(settings: Settings, root: Path):
    url = os.environ.get(settings.checkpoint_url_env)
    if url:
        from langgraph.checkpoint.postgres import PostgresSaver

        with PostgresSaver.from_conn_string(url) as saver:
            saver.setup()
            yield saver
    else:
        from langgraph.checkpoint.sqlite import SqliteSaver

        with SqliteSaver.from_conn_string(str(root / "checkpoints.sqlite3")) as saver:
            saver.setup()
            yield saver


class Runtime:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = Store(settings)

    def create(self, spec: Campaign) -> str:
        validate_campaign(spec, self.settings)
        return self.store.create_run(spec.model_dump(mode="json"))

    @contextmanager
    def session(self, run_id: str):
        run = self.store.run(run_id)
        saved = Settings.model_validate(run["config"])
        with try_exclusive(self.store.root / f"{run_id}.lock") as acquired:
            if not acquired:
                raise ValueError("Another process is advancing this campaign")
            with checkpoint(saved, self.store.root) as saver:
                graph = Workflow(saved, self.store).graph(saver)
                yield graph, {"configurable": {"thread_id": run_id}, "recursion_limit": 1000}

    def advance(self, run_id: str, response: dict | None = None):
        with self.session(run_id) as (graph, config):
            snapshot = graph.get_state(config)
            if not snapshot.values:
                run = self.store.run(run_id)
                graph.invoke({"run_id": run_id, "spec": run["spec"]}, config)
            else:
                pending = [item for task in snapshot.tasks for item in task.interrupts]
                if pending:
                    kind = pending[0].value["type"]
                    if kind == "job":
                        if response is not None:
                            raise ValueError("Release responses are only accepted at review")
                        job = self.store.job(pending[0].value["job_id"])
                        if job["status"] not in TERMINAL:
                            return self.describe(snapshot)
                    elif response is None and not self.store.run(run_id)["cancelled"]:
                        return self.describe(snapshot)
                    graph.invoke(
                        Command(resume=response if response is not None else {"action": "poll"}),
                        config,
                    )
                elif snapshot.next:
                    graph.invoke(None, config)
            return self.describe(graph.get_state(config))

    def status(self, run_id: str):
        with self.session(run_id) as (graph, config):
            return self.describe(graph.get_state(config))

    def describe(self, snapshot):
        result = {
            "state": dict(snapshot.values),
            "pending": [
                copy.deepcopy(item.value) for task in snapshot.tasks for item in task.interrupts
            ],
            "next": list(snapshot.next),
            "errors": [str(task.error) for task in snapshot.tasks if task.error],
        }
        for item in result["pending"]:
            if item["type"] == "job":
                job = self.store.job(item["job_id"])
                item["job_status"] = job["status"]
                if job["status"] == "uncertain":
                    result["operator_action_required"] = [job["id"]]
        return result
