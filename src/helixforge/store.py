"""Transactional job queue and append-only application audit events."""

import hashlib
import json
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import (
    JSON,
    Column,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    insert,
    select,
    update,
)

from helixforge.models import Budget, Settings

metadata = MetaData()
runs = Table(
    "hf_runs",
    metadata,
    Column("id", String, primary_key=True),
    Column("spec", JSON, nullable=False),
    Column("config", JSON, nullable=False),
    Column("cancelled", Integer, nullable=False, default=0),
    Column("created", Float, nullable=False),
)
jobs = Table(
    "hf_jobs",
    metadata,
    Column("id", String, primary_key=True),
    Column("run_id", String, nullable=False, index=True),
    Column("key", String, nullable=False, unique=True),
    Column("tool", String, nullable=False),
    Column("payload", JSON, nullable=False),
    Column("status", String, nullable=False),
    Column("attempt", Integer, nullable=False),
    Column("gpu_id", String),
    Column("created", Float, nullable=False),
    Column("started", Float),
    Column("updated", Float, nullable=False),
    Column("result", JSON),
    Column("error", String),
)
events = Table(
    "hf_events",
    metadata,
    Column("id", String, primary_key=True),
    Column("run_id", String, nullable=False, index=True),
    Column("kind", String, nullable=False),
    Column("payload", JSON, nullable=False),
    Column("created", Float, nullable=False),
)
candidate_records = Table(
    "hf_candidates",
    metadata,
    Column("id", String, primary_key=True),
    Column("run_id", String, nullable=False, index=True),
    Column("sequence_hash", String, nullable=False, index=True),
    Column("selected", Integer, nullable=False),
    Column("data", JSON, nullable=False),
    Column("updated", Float, nullable=False),
)
evaluation_cache = Table(
    "hf_evaluation_cache",
    metadata,
    Column("key", String, primary_key=True),
    Column("data", JSON, nullable=False),
    Column("created", Float, nullable=False),
    Column("expires", Float, nullable=False, index=True),
)
job_status_index = Index("ix_hf_jobs_status", jobs.c.status)
locks = Table("hf_locks", metadata, Column("id", Integer, primary_key=True))
ACTIVE = ("starting", "running", "uncertain")
TERMINAL = ("succeeded", "failed", "cancelled")


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Store:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = Path(settings.data_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        url = os.environ.get(settings.database_url_env, f"sqlite:///{self.root / 'state.sqlite3'}")
        if url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+psycopg://", 1)
        self.engine = create_engine(url)
        metadata.create_all(self.engine)
        job_status_index.create(self.engine, checkfirst=True)
        with self.engine.begin() as conn:
            # A fixed row serializes reservations and claims across worker processes.
            if self.engine.dialect.name == "postgresql":
                from sqlalchemy.dialects.postgresql import insert as pg_insert

                conn.execute(pg_insert(locks).values(id=1).on_conflict_do_nothing())
            else:
                conn.exec_driver_sql("INSERT OR IGNORE INTO hf_locks (id) VALUES (1)")

    @contextmanager
    def transaction(self):
        with self.engine.connect() as conn:
            if self.engine.dialect.name == "sqlite":
                conn.exec_driver_sql("BEGIN IMMEDIATE")
            else:
                conn.begin()
                conn.execute(select(locks).where(locks.c.id == 1).with_for_update())
            try:
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

    def create_run(self, spec: dict) -> str:
        run_id = uuid.uuid4().hex
        with self.transaction() as conn:
            conn.execute(
                insert(runs).values(
                    id=run_id,
                    spec=spec,
                    config=self.settings.model_dump(mode="json"),
                    cancelled=0,
                    created=time.time(),
                )
            )
        self.event(run_id, "run_created", {"spec_hash": digest(spec)})
        return run_id

    def run(self, run_id: str) -> dict:
        with self.engine.connect() as conn:
            row = conn.execute(select(runs).where(runs.c.id == run_id)).mappings().one()
            return dict(row)

    def event(self, run_id: str, kind: str, payload: dict):
        with self.engine.begin() as conn:
            conn.execute(
                insert(events).values(
                    id=uuid.uuid4().hex,
                    run_id=run_id,
                    kind=kind,
                    payload=payload,
                    created=time.time(),
                )
            )

    def audit(self, run_id: str) -> list[dict]:
        with self.engine.connect() as conn:
            return [
                dict(row)
                for row in conn.execute(
                    select(events).where(events.c.run_id == run_id).order_by(events.c.created)
                ).mappings()
            ]

    def save_candidates(self, run_id: str, candidates: list[dict], selected: list[str]):
        with self.transaction() as conn:
            for candidate in candidates:
                values = {
                    "run_id": run_id,
                    "sequence_hash": digest(candidate["sequence"]),
                    "selected": int(candidate["id"] in selected),
                    "data": candidate,
                    "updated": time.time(),
                }
                existing = conn.execute(
                    select(candidate_records.c.id).where(
                        candidate_records.c.id == candidate["id"],
                    )
                ).first()
                if existing:
                    conn.execute(
                        update(candidate_records)
                        .where(
                            candidate_records.c.id == candidate["id"],
                        )
                        .values(**values)
                    )
                else:
                    conn.execute(insert(candidate_records).values(id=candidate["id"], **values))

    def candidates(self, run_id: str) -> list[dict]:
        with self.engine.connect() as conn:
            return [
                dict(row)
                for row in conn.execute(
                    select(candidate_records)
                    .where(candidate_records.c.run_id == run_id)
                    .order_by(candidate_records.c.id)
                ).mappings()
            ]

    def list_jobs(self, run_id: str | None = None) -> list[dict]:
        statement = select(jobs).order_by(jobs.c.created)
        if run_id:
            statement = statement.where(jobs.c.run_id == run_id)
        with self.engine.connect() as conn:
            return [dict(row) for row in conn.execute(statement).mappings()]

    def active_jobs(self) -> list[dict]:
        columns = [column for column in jobs.c if column.name not in ("payload", "result")]
        with self.engine.connect() as conn:
            return [
                dict(row)
                for row in conn.execute(
                    select(*columns).where(jobs.c.status.in_(ACTIVE)).order_by(jobs.c.created),
                ).mappings()
            ]

    def job(self, job_id: str) -> dict:
        with self.engine.connect() as conn:
            return dict(conn.execute(select(jobs).where(jobs.c.id == job_id)).mappings().one())

    def cached_evaluation(self, key: str) -> dict | None:
        with self.engine.connect() as conn:
            row = (
                conn.execute(
                    select(evaluation_cache).where(
                        evaluation_cache.c.key == key,
                        evaluation_cache.c.expires > time.time(),
                    )
                )
                .mappings()
                .first()
            )
            return row["data"] if row else None

    def cache_evaluation(self, key: str, data: dict, ttl_seconds: int):
        values = {"data": data, "created": time.time(), "expires": time.time() + ttl_seconds}
        with self.transaction() as conn:
            existing = conn.execute(
                select(evaluation_cache.c.key).where(
                    evaluation_cache.c.key == key,
                )
            ).first()
            if existing:
                conn.execute(
                    update(evaluation_cache).where(evaluation_cache.c.key == key).values(**values)
                )
            else:
                conn.execute(insert(evaluation_cache).values(key=key, **values))

    def budget_status(self, run_id: str, tools: list[str], budget: Budget) -> dict:
        run = self.run(run_id)
        previous = self.list_jobs(run_id)
        return self._budget_status(run, previous, tools, budget)

    @staticmethod
    def _budget_status(run: dict, previous: list, tools: list[str], budget: Budget) -> dict:
        registry = run["config"]["tools"]
        consumed_seconds = sum(
            registry[job["tool"]]["timeout_seconds"] * registry[job["tool"]]["max_attempts"]
            for job in previous
        )
        consumed_external = sum(
            registry[job["tool"]]["kind"] == "alphafold_http" for job in previous
        )
        remaining = {
            "jobs": budget.max_jobs - len(previous),
            "reserved_seconds": budget.max_reserved_seconds - consumed_seconds,
            "external_jobs": budget.max_external_jobs - consumed_external,
        }
        required = {
            "jobs": len(tools),
            "reserved_seconds": sum(
                registry[name]["timeout_seconds"] * registry[name]["max_attempts"] for name in tools
            ),
            "external_jobs": sum(registry[name]["kind"] == "alphafold_http" for name in tools),
        }
        return {
            "remaining": remaining,
            "required": required,
            "affordable": all(required[key] <= remaining[key] for key in required),
            "cancelled": bool(run["cancelled"]),
        }

    def enqueue(self, run_id: str, key: str, tool: str, payload: dict, budget: Budget) -> str:
        with self.transaction() as conn:
            existing = conn.execute(select(jobs).where(jobs.c.key == key)).mappings().first()
            if existing:
                if existing["payload"] != payload or existing["tool"] != tool:
                    raise ValueError("Idempotency key reused with different inputs")
                return existing["id"]
            run = conn.execute(select(runs).where(runs.c.id == run_id)).mappings().one()
            if run["cancelled"]:
                raise ValueError("Campaign is cancelled")
            previous = conn.execute(select(jobs).where(jobs.c.run_id == run_id)).mappings().all()
            status = self._budget_status(run, previous, [tool], budget)
            if status["required"]["external_jobs"] > status["remaining"]["external_jobs"]:
                raise ValueError("External prediction job budget exhausted")
            if not status["affordable"]:
                raise ValueError("Job count or reserved execution time budget exhausted")
            job_id = uuid.uuid4().hex
            conn.execute(
                insert(jobs).values(
                    id=job_id,
                    run_id=run_id,
                    key=key,
                    tool=tool,
                    payload=payload,
                    status="queued",
                    attempt=0,
                    created=time.time(),
                    updated=time.time(),
                )
            )
        self.event(run_id, "job_queued", {"job_id": job_id, "tool": tool})
        return job_id

    def claim(self, free_gpu_memory: dict[str, int] | None = None) -> dict | None:
        with self.transaction() as conn:
            active = conn.execute(select(jobs).where(jobs.c.status.in_(ACTIVE))).mappings().all()
            queued = (
                conn.execute(select(jobs).where(jobs.c.status == "queued").order_by(jobs.c.created))
                .mappings()
                .all()
            )
            run_ids = {row["run_id"] for row in [*active, *queued]}
            campaigns = {
                row["id"]: row
                for row in conn.execute(
                    select(runs).where(runs.c.id.in_(run_ids)),
                ).mappings()
            }
            # Retried remote submissions may still be executing during local backoff.
            reserved = {row["id"]: row for row in active}
            reserved.update(
                {
                    row["id"]: row
                    for row in queued
                    if row["attempt"] > 0
                    and campaigns[row["run_id"]]["config"]["tools"][row["tool"]]["kind"]
                    == "alphafold_http"
                }
            )
            for row in queued:
                run = campaigns[row["run_id"]]
                if run["cancelled"]:
                    values = self.cancelled_job_values(
                        run["config"]["tools"][row["tool"]], row["attempt"]
                    )
                    conn.execute(
                        update(jobs)
                        .where(jobs.c.id == row["id"])
                        .values(
                            **values,
                            updated=time.time(),
                        )
                    )
                    if values["status"] == "uncertain":
                        reserved[row["id"]] = dict(row) | values
                    continue
                if row["attempt"] and time.time() - row["updated"] < min(60, 2 ** row["attempt"]):
                    continue
                if len(reserved) >= self.settings.max_concurrent_jobs and row["id"] not in reserved:
                    continue
                tool = run["config"]["tools"][row["tool"]]
                gpu_id = None
                if tool["gpu_memory_mb"]:
                    for gpu in self.settings.gpus:
                        occupied = sum(
                            campaigns[job["run_id"]]["config"]["tools"][job["tool"]][
                                "gpu_memory_mb"
                            ]
                            for job in reserved.values()
                            if job["gpu_id"] == gpu.id
                        )
                        if occupied + tool["gpu_memory_mb"] <= gpu.capacity_mb:
                            if free_gpu_memory is not None and (
                                occupied + tool["gpu_memory_mb"] > free_gpu_memory.get(gpu.id, 0)
                            ):
                                continue
                            gpu_id = gpu.id
                            break
                    if gpu_id is None:
                        continue
                values = {
                    "status": "starting",
                    "attempt": row["attempt"] + 1,
                    "gpu_id": gpu_id,
                    "started": time.time(),
                    "updated": time.time(),
                }
                conn.execute(update(jobs).where(jobs.c.id == row["id"]).values(**values))
                return dict(row) | values
        return None

    def set_job(self, job_id: str, **values):
        with self.transaction() as conn:
            conn.execute(
                update(jobs)
                .where(jobs.c.id == job_id)
                .values(
                    **values,
                    updated=time.time(),
                )
            )

    @staticmethod
    def cancelled_job_values(tool: dict, attempt: int) -> dict:
        if tool["kind"] == "alphafold_http" and attempt > 0:
            return {
                "status": "uncertain",
                "error": "Remote execution may still be active; confirm cancellation before reconciliation.",
            }
        return {"status": "cancelled"}

    def cancel(self, run_id: str):
        with self.transaction() as conn:
            conn.execute(update(runs).where(runs.c.id == run_id).values(cancelled=1))
            run = conn.execute(select(runs).where(runs.c.id == run_id)).mappings().one()
            queued = (
                conn.execute(
                    select(jobs).where(
                        jobs.c.run_id == run_id,
                        jobs.c.status == "queued",
                    )
                )
                .mappings()
                .all()
            )
            for job in queued:
                values = self.cancelled_job_values(
                    run["config"]["tools"][job["tool"]], job["attempt"]
                )
                conn.execute(
                    update(jobs)
                    .where(jobs.c.id == job["id"])
                    .values(
                        **values,
                        updated=time.time(),
                    )
                )
        self.event(run_id, "cancel_requested", {})

    def job_dir(self, job_id: str) -> Path:
        folder = self.root / "jobs" / job_id
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def resolve(self, job_id: str, reason: str, execution_stopped: bool):
        from helixforge.files import process_identity, read_json

        if not execution_stopped or not reason.strip():
            raise ValueError("Confirm execution is stopped and provide a reconciliation reason")
        with self.transaction() as conn:
            job = dict(conn.execute(select(jobs).where(jobs.c.id == job_id)).mappings().one())
            if job["status"] != "uncertain":
                raise ValueError("Only uncertain jobs require manual reconciliation")
            for name in ("supervisor.json", "child.json"):
                path = self.job_dir(job_id) / name
                if path.exists():
                    record = read_json(path)
                    if (
                        record.get("identity") is not None
                        and process_identity(record["pid"]) == record["identity"]
                    ):
                        raise ValueError("A recorded execution process is still alive")
            conn.execute(
                update(jobs)
                .where(jobs.c.id == job_id)
                .values(
                    status="failed",
                    error=f"Manually reconciled: {reason}",
                    updated=time.time(),
                )
            )
        self.event(job["run_id"], "execution_reconciled", {"job_id": job_id, "reason": reason})
