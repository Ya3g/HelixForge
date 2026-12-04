"""Per-target review workflow. The model can only choose between eligible actions."""

from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from helixforge.artifact_review.evidence import load_materials
from helixforge.artifact_review.supervisor import decide


class ReviewState(TypedDict, total=False):
    target: dict
    store: Path
    archive: Path
    legacy_digest: str | None
    cap: int
    prompt: str
    use_model: bool
    materials: dict
    context: dict
    allowed: list[str]
    decision: dict
    status: str
    pending: list[str]


def _decision_context(materials, cap):
    complete = sum(rec["evidence_state"] == "complete" for rec in materials["records"])
    count = len(materials["records"])
    context = {
        "inventory_state": materials["inventory_state"],
        "record_count": count,
        "complete_count": complete,
        "incomplete_count": count - complete,
        "review_cap": cap,
        "issue_count": len(materials["issues"])
        + sum(len(r["issues"]) for r in materials["records"]),
    }
    if materials["inventory_state"] == "invalid":
        allowed = ["request_evidence"]
    elif not count:
        allowed = ["request_materials"]
    elif not complete or cap == 0:
        allowed = ["request_evidence"]
    else:
        allowed = ["send_for_review", "request_evidence"]
    return context, allowed


def inspect_files(state):
    materials = load_materials(
        state["store"],
        state["target"]["sequence_sha256"],
        state["archive"],
        legacy_file_sha256=state["legacy_digest"],
    )
    context, allowed = _decision_context(materials, state["cap"])
    return {"materials": materials, "context": context, "allowed": allowed}


def supervise(state):
    use_model = state["use_model"] and (state["cap"] > 0 or not state["materials"]["records"])
    decision = decide(state["context"], state["allowed"], state["prompt"], use_model=use_model)
    return {"decision": decision}


def queue_for_review(state):
    eligible = [
        r["candidate_id"]
        for r in state["materials"]["records"]
        if r["evidence_state"] == "complete"
    ]
    return {"status": "review_required", "pending": eligible[: state["cap"]]}


def hold(state):
    mats = state["materials"]
    if state["cap"] == 0 and mats["records"] and mats["inventory_state"] != "invalid":
        status = "retained_only"
    elif state["decision"]["action"] == "request_materials":
        status = "awaiting_candidates"
    else:
        status = "awaiting_evidence"
    return {"status": status, "pending": []}


def build_graph():
    graph = StateGraph(ReviewState)
    for fn in (inspect_files, supervise, queue_for_review, hold):
        graph.add_node(fn.__name__, fn)
    graph.add_edge(START, "inspect_files")
    graph.add_edge("inspect_files", "supervise")
    graph.add_conditional_edges(
        "supervise",
        lambda s: s["decision"]["action"],
        {
            "send_for_review": "queue_for_review",
            "request_materials": "hold",
            "request_evidence": "hold",
        },
    )
    graph.add_edge("queue_for_review", END)
    graph.add_edge("hold", END)
    return graph.compile()
