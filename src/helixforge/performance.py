"""Observed orchestration costs and funnel counts, without invented biological success rates."""

import time
from collections import Counter, defaultdict

from helixforge.search import route_statistics
from helixforge.store import Store


def performance_report(store: Store, run_id: str) -> dict:
    run = store.run(run_id)
    jobs = store.list_jobs(run_id)
    attempts, cache_hits, stages, summaries = {}, {}, {}, {}
    ended = None
    cancelled_at = None
    for event in store.audit(run_id):
        data = event["payload"]
        if event["kind"] == "job_attempt_finished":
            attempts[(data["job_id"], data["attempt"])] = data
        elif event["kind"] == "evaluation_cache_hit":
            cache_hits[(data["round"], data["stage"])] = data
        elif event["kind"] == "stage_screened":
            stages[(data["round"], data.get("stage_index"), data["stage"])] = data
        elif event["kind"] == "candidates_assessed" and data.get("summary"):
            summaries[data["round"]] = data["summary"]
        elif event["kind"] in ("export_created", "export_recovered", "release_rejected"):
            ended = event["created"]
        elif event["kind"] == "cancel_requested":
            cancelled_at = event["created"]
    if run["cancelled"] and not any(
        job["status"] not in ("succeeded", "failed", "cancelled") for job in jobs
    ):
        ended = max([cancelled_at or run["created"]] + [job["updated"] for job in jobs])
    tool_costs = defaultdict(lambda: {"attempts": 0, "observed_seconds": 0.0, "timed_attempts": 0})
    job_tools = {job["id"]: job["tool"] for job in jobs}
    for attempt in attempts.values():
        name = job_tools.get(attempt["job_id"])
        if name is None:
            continue
        tool_costs[name]["attempts"] += 1
        if attempt.get("elapsed_seconds") is not None:
            tool_costs[name]["observed_seconds"] += attempt["elapsed_seconds"]
            tool_costs[name]["timed_attempts"] += 1
    registry = run["config"]["tools"]
    route_costs = [
        sum(
            registry[name]["timeout_seconds"] * registry[name]["max_attempts"]
            for name in route + run["spec"]["evaluators"]
        )
        for route in run["spec"]["routes"]
    ]
    return {
        "run_id": run_id,
        "elapsed_wall_seconds": max(0, (ended or time.time()) - run["created"]),
        "job_statuses": dict(Counter(job["status"] for job in jobs)),
        "reserved_execution_seconds": sum(
            registry[job["tool"]]["timeout_seconds"] * registry[job["tool"]]["max_attempts"]
            for job in jobs
        ),
        "observed_completed_attempt_seconds": sum(
            item.get("elapsed_seconds") or 0 for item in attempts.values()
        ),
        "tools": dict(tool_costs),
        "cache": {
            "reused_candidate_evaluations": sum(item["hits"] for item in cache_hits.values()),
            "avoided_evaluator_jobs": sum(
                bool(item.get("fully_cached")) for item in cache_hits.values()
            ),
        },
        "screening_funnel": list(stages.values()),
        "rounds": list(summaries.values()),
        "route_statistics": route_statistics(list(summaries.values()), route_costs),
        "limitations": [
            "Observed times cover completed supervised attempts, not GPU kernel utilization.",
            "Reserved execution time is a configured upper bound, not observed runtime.",
            "Computational selection rates are not wet-lab binding success rates.",
        ],
    }
