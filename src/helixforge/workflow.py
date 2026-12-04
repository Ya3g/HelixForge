"""Checkpointed design workflow with bounded decisions and mandatory release review."""

import copy
from collections import Counter
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from helixforge import llm
from helixforge.evaluation_cache import EvaluationMemo
from helixforge.files import write_json
from helixforge.models import Campaign, Candidate, Decision, Settings, ToolResult
from helixforge.release import publish_export
from helixforge.science import (
    annotate_sequence,
    assess,
    basic_rejections,
    prepare_target,
    threshold_rejections,
)
from helixforge.search import preferred_route, stagnant
from helixforge.store import TERMINAL, Store, digest


class State(TypedDict, total=False):
    run_id: str
    spec: dict
    target_report: dict
    round: int
    route: int
    phase: str
    index: int
    job_id: str
    job_status: str
    round_candidates: list[dict]
    round_rejected: list[dict]
    screening_rejections: dict[str, list[str]]
    round_summaries: list[dict]
    round_cache_hits: int
    evaluation_cached: list[dict]
    evaluation_misses: list[dict] | None
    evaluation_cache_keys: dict[str, str]
    assessment_issue: str | None
    round_artifacts: dict
    candidates: list[dict]
    selected: list[str]
    errors: list[str]
    next: str
    decision: dict
    approval: dict
    export_dir: str
    status: str


def validate_campaign(spec: Campaign, settings: Settings):
    for route in spec.routes:
        for index, name in enumerate(route):
            if name not in settings.tools:
                raise ValueError(f"Unknown tool: {name}")
            tool = settings.tools[name]
            expected = "generate" if index == 0 else "transform"
            if tool.role != expected:
                raise ValueError(f"Tool {name} must have role {expected} in this route")
    for name in spec.evaluators:
        if name not in settings.tools or settings.tools[name].role != "evaluate":
            raise ValueError(f"Unknown or non-evaluator tool: {name}")
    if len(set(spec.evaluators)) != len(spec.evaluators):
        raise ValueError(
            "Evaluator names must be unique; register distinct names for repeat stages"
        )
    if set(spec.evaluation_gates) - set(spec.evaluators):
        raise ValueError("Evaluation gates must reference configured evaluator stages")
    used = {name for route in spec.routes for name in route} | set(spec.evaluators)
    if set(spec.parameters) - used:
        raise ValueError(
            f"Parameters reference unused tools: {sorted(set(spec.parameters) - used)}"
        )
    for name in used:
        tool = settings.tools[name]
        if spec.modality not in tool.modalities:
            raise ValueError(f"Tool {name} does not declare support for {spec.modality}")
        if tool.gpu_memory_mb and not any(
            gpu.capacity_mb >= tool.gpu_memory_mb for gpu in settings.gpus
        ):
            raise ValueError(f"No configured GPU can fit {name}")
        if tool.cwd and not Path(tool.cwd).is_dir():
            raise ValueError(f"Tool {name} working directory does not exist")
        if tool.kind == "bindcraft2" and not spec.target.structure:
            raise ValueError("BindCraft2 requires target.structure")


class Workflow:
    def __init__(self, settings: Settings, store: Store):
        self.settings, self.store = settings, store

    def graph(self, checkpointer):
        graph = StateGraph(State)
        for name in (
            "prepare",
            "dispatch",
            "memo",
            "wait",
            "collect",
            "prefilter",
            "assess",
            "decide",
            "review",
            "export",
        ):
            graph.add_node(name, getattr(self, name))
        graph.add_edge(START, "prepare")
        graph.add_conditional_edges(
            "prepare",
            lambda state: state["next"],
            {
                "dispatch": "dispatch",
                "wait": "wait",
                "stop": END,
            },
        )
        graph.add_conditional_edges(
            "memo",
            lambda state: state["next"],
            {
                "dispatch": "dispatch",
                "wait": "wait",
                "stop": END,
            },
        )
        graph.add_conditional_edges(
            "dispatch",
            lambda state: state["next"],
            {
                "wait": "wait",
                "review": "review",
                "stop": END,
                "prefilter": "prefilter",
            },
        )
        graph.add_conditional_edges(
            "wait",
            lambda state: state["next"],
            {
                "wait": "wait",
                "collect": "collect",
            },
        )
        graph.add_conditional_edges(
            "collect",
            lambda state: state["next"],
            {
                "dispatch": "dispatch",
                "assess": "assess",
                "decide": "decide",
                "review": "review",
                "prefilter": "prefilter",
                "wait": "wait",
                "stop": END,
            },
        )
        graph.add_conditional_edges(
            "prefilter",
            lambda state: state["next"],
            {
                "dispatch": "dispatch",
                "assess": "assess",
                "wait": "wait",
                "stop": END,
                "memo": "memo",
            },
        )
        graph.add_edge("assess", "decide")
        graph.add_conditional_edges(
            "decide",
            lambda state: state["next"],
            {
                "dispatch": "dispatch",
                "review": "review",
                "wait": "wait",
                "stop": END,
            },
        )
        graph.add_conditional_edges(
            "review",
            lambda state: state["next"],
            {
                "export": "export",
                "stop": END,
                "review": "review",
                "wait": "wait",
            },
        )
        graph.add_edge("export", END)
        return graph.compile(checkpointer=checkpointer)

    def cancellation(self, state: State) -> dict | None:
        if not self.store.run(state["run_id"])["cancelled"]:
            return None
        unsettled = [
            job for job in self.store.list_jobs(state["run_id"]) if job["status"] not in TERMINAL
        ]
        if unsettled:
            return {
                "job_id": unsettled[0]["id"],
                "status": "cancelling",
                "next": "wait",
            }
        return {"status": "cancelled", "next": "stop"}

    def prepare(self, state: State):
        if cancelled := self.cancellation(state):
            return cancelled
        spec = Campaign.model_validate(state["spec"])
        validate_campaign(spec, self.settings)
        folder = self.store.root / "runs" / state["run_id"]
        folder.mkdir(parents=True, exist_ok=True)
        report = prepare_target(spec, folder)
        write_json(folder / "campaign.json", state["spec"])
        write_json(folder / "tools.json", self.settings.model_dump(mode="json"))
        self.store.event(
            state["run_id"],
            "inputs_prepared",
            {
                "target_hash": digest(report),
                "limitations": report["warnings"],
            },
        )
        return {
            "target_report": report,
            "round": 1,
            "route": 0,
            "phase": "generate",
            "index": 0,
            "round_candidates": [],
            "round_rejected": [],
            "screening_rejections": {},
            "round_summaries": [],
            "round_cache_hits": 0,
            "evaluation_cached": [],
            "evaluation_misses": None,
            "evaluation_cache_keys": {},
            "assessment_issue": None,
            "round_artifacts": {},
            "candidates": [],
            "selected": [],
            "errors": [],
            "status": "executing",
            "next": "dispatch",
        }

    def payload(self, state: State, spec: Campaign, tool_name: str) -> dict:
        campaign = spec.model_dump(mode="json")
        if state["target_report"].get("structure"):
            campaign["target"]["structure"] = state["target_report"]["structure"]
        seed = spec.seed + state["round"] - 1
        if self.settings.tools[tool_name].kind == "rfdiffusion":
            designs = spec.parameters.get(tool_name, {}).get("num_designs", 10)
            if not isinstance(designs, int) or not 1 <= designs <= 10000:
                raise ValueError("RFdiffusion num_designs must be in 1..10000")
            # RFdiffusion seeds each design by index, so batches must not overlap.
            seed = spec.seed + (state["round"] - 1) * designs
        return {
            "campaign": campaign,
            "parameters": spec.parameters.get(tool_name, {}),
            "seed": seed,
            "candidates": state["round_candidates"],
            "artifacts": state["round_artifacts"],
            "target_report": state["target_report"],
        }

    def memo(self, state: State):
        if cancelled := self.cancellation(state):
            return cancelled
        spec = Campaign.model_validate(state["spec"])
        name = spec.evaluators[state["index"]]
        hits, misses, keys = EvaluationMemo(self.store, name, self.settings.tools[name]).lookup(
            self.payload(state, spec, name),
        )
        # Freeze the admission plan before enqueue, so recovery cannot change job inputs.
        return {
            "evaluation_cached": hits,
            "evaluation_misses": misses,
            "evaluation_cache_keys": keys,
            "next": "dispatch",
        }

    def dispatch(self, state: State):
        if cancelled := self.cancellation(state):
            return cancelled
        spec = Campaign.model_validate(state["spec"])
        tool_name = (
            spec.routes[state["route"]][state["index"]]
            if state["phase"] == "generate"
            else spec.evaluators[state["index"]]
        )
        try:
            payload = self.payload(state, spec, tool_name)
        except ValueError as error:
            return {
                "errors": state["errors"] + [str(error)],
                "next": "review",
                "status": "review_required",
            }
        cache_only = False
        if state["phase"] == "evaluate" and state.get("evaluation_misses") is not None:
            memo = EvaluationMemo(self.store, tool_name, self.settings.tools[tool_name])
            if not memo.valid_hits(state.get("evaluation_cached", [])) or (
                memo.keys(payload) != state.get("evaluation_cache_keys", {})
            ):
                return {
                    "errors": state["errors"] + ["Evaluation cache plan expired or inputs changed"],
                    "next": "review",
                    "status": "review_required",
                }
            payload["candidates"] = state["evaluation_misses"]
            cache_only = not payload["candidates"] and bool(state.get("evaluation_cached"))
        key = f"{state['run_id']}:{state['round']}:{state['phase']}:{state['index']}"
        remaining_tools = (
            spec.routes[state["route"]][state["index"] :] + spec.evaluators
            if state["phase"] == "generate"
            else spec.evaluators[state["index"] :]
        )
        if cache_only or any(job["key"] == key for job in self.store.list_jobs(state["run_id"])):
            remaining_tools = remaining_tools[1:]
        budget = self.store.budget_status(state["run_id"], remaining_tools, spec.budget)
        if not budget["affordable"]:
            return {
                "errors": state["errors"] + ["Remaining pipeline budget exhausted"],
                "next": "review",
                "status": "review_required",
            }
        if cache_only:
            return self.collect_evaluation(state, ToolResult(), tool_name, None)
        try:
            job_id = self.store.enqueue(state["run_id"], key, tool_name, payload, spec.budget)
        except ValueError as error:
            return {
                "errors": state["errors"] + [str(error)],
                "next": "review",
                "status": "review_required",
            }
        return {"job_id": job_id, "next": "wait", "status": "waiting_for_tool"}

    def wait(self, state: State):
        interrupt({"type": "job", "job_id": state["job_id"], "run_id": state["run_id"]})
        job = self.store.job(state["job_id"])
        return {
            "job_status": job["status"],
            "next": "collect" if job["status"] in TERMINAL else "wait",
        }

    def collect(self, state: State):
        if cancelled := self.cancellation(state):
            return cancelled
        job = self.store.job(state["job_id"])
        if job["status"] != "succeeded":
            errors = state["errors"] + [
                f"Round {state['round']} tool {job['tool']}: {job['status']}: {job['error']}"
            ]
            return {
                "errors": errors,
                "next": "review",
                "status": "review_required",
            }
        result = ToolResult.model_validate(job["result"])
        spec = Campaign.model_validate(state["spec"])
        candidates = [candidate.model_dump(mode="json") for candidate in result.candidates]
        artifacts = state["round_artifacts"] | result.artifacts
        if state["phase"] == "generate":
            if state["index"] + 1 < len(spec.routes[state["route"]]):
                return {
                    "round_candidates": candidates,
                    "round_artifacts": artifacts,
                    "index": state["index"] + 1,
                    "next": "dispatch",
                }
            return {
                "round_candidates": candidates,
                "round_artifacts": artifacts,
                "phase": "evaluate",
                "index": 0,
                "next": "prefilter",
            }
        return self.collect_evaluation(state, result, job["tool"], job["id"])

    def collect_evaluation(
        self, state: State, result: ToolResult, tool_name: str, job_id: str | None
    ):
        cached = state.get("evaluation_cached", [])
        if not EvaluationMemo.valid_hits(cached):
            return {
                "errors": state["errors"]
                + ["Cached evaluation artifacts expired during execution"],
                "next": "review",
                "status": "review_required",
            }
        if state.get("evaluation_cache_keys"):
            spec = Campaign.model_validate(state["spec"])
            memo = EvaluationMemo(self.store, tool_name, self.settings.tools[tool_name])
            if memo.keys(self.payload(state, spec, tool_name)) != state["evaluation_cache_keys"]:
                return {
                    "errors": state["errors"] + ["Evaluation inputs changed during execution"],
                    "next": "review",
                    "status": "review_required",
                }
        cached_ids = {candidate["id"] for candidate in cached}
        candidates = [candidate.model_dump(mode="json") for candidate in result.candidates] + cached
        artifacts = state["round_artifacts"] | result.artifacts
        originals = {
            candidate["id"]: copy.deepcopy(candidate) for candidate in state["round_candidates"]
        }
        invalid = []
        if len({candidate["id"] for candidate in candidates}) != len(candidates):
            invalid.append("Evaluator returned duplicate candidate IDs")
        for candidate in candidates:
            original = originals.get(candidate["id"])
            if original is None or original["sequence"] != candidate["sequence"]:
                invalid.append("Evaluator returned unknown ID or changed candidate sequence")
                continue
            old_parent = original.get("parent_id")
            history = original["provenance"].get("evaluations")
            if not isinstance(history, list):
                history = []
                original["provenance"]["evaluations"] = history
            history.append(
                {
                    "job_id": candidate["provenance"]["cache_reuse"]["job_id"]
                    if candidate["id"] in cached_ids
                    else job_id,
                    "tool": tool_name,
                    "metrics": candidate["metrics"],
                    "metric_sources": candidate["metric_sources"],
                    "cache_hit": candidate["id"] in cached_ids,
                    "cache_key": candidate["provenance"]["cache_reuse"]["key"]
                    if candidate["id"] in cached_ids
                    else None,
                }
            )
            original["metrics"].update(candidate["metrics"])
            original["metric_sources"].update(candidate["metric_sources"])
            original["structure"] = candidate["structure"] or original.get("structure")
            original["cdr_sequence"] = candidate["cdr_sequence"] or original.get("cdr_sequence")
            original["parent_id"] = old_parent
            original["warnings"] += candidate["warnings"]
            original["rejection_reasons"] += candidate["rejection_reasons"]
        if invalid:
            return {
                "errors": state["errors"] + invalid,
                "next": "review",
                "status": "review_required",
            }
        missing = set(originals) - {candidate["id"] for candidate in candidates}
        if missing:
            return {
                "errors": state["errors"] + [f"Evaluator omitted candidates: {sorted(missing)}"],
                "next": "review",
                "status": "review_required",
            }
        if job_id:
            EvaluationMemo(self.store, tool_name, self.settings.tools[tool_name]).remember(
                state.get("evaluation_cache_keys", {}),
                self.store.job(job_id)["payload"]["candidates"],
                result,
                job_id,
            )
        if cached:
            self.store.event(
                state["run_id"],
                "evaluation_cache_hit",
                {
                    "round": state["round"],
                    "stage": tool_name,
                    "hits": len(cached),
                    "fully_cached": job_id is None,
                },
            )
        return {
            "round_candidates": list(originals.values()),
            "round_artifacts": artifacts,
            "index": state["index"] + 1,
            "next": "prefilter",
            "round_cache_hits": state.get("round_cache_hits", 0) + len(cached),
        }

    def prefilter(self, state: State):
        if cancelled := self.cancellation(state):
            return cancelled
        spec = Campaign.model_validate(state["spec"])
        before_evaluation = state["index"] == 0
        stage = "generation" if before_evaluation else spec.evaluators[state["index"] - 1]
        gates = (
            spec.policy.prefilter_thresholds
            if before_evaluation
            else spec.evaluation_gates.get(stage, [])
        )
        seen = (
            {candidate["sequence"] for candidate in state["candidates"]}
            if before_evaluation and spec.policy.deduplicate_before_evaluation
            else set()
        )
        survivors, rejected = [], list(state.get("round_rejected", []))
        screening = copy.deepcopy(state.get("screening_rejections", {}))
        for data in state["round_candidates"]:
            candidate = Candidate.model_validate(data)
            if (
                before_evaluation
                and spec.modality == "VHH"
                and (
                    "vhh_format_valid" in candidate.metrics
                    and candidate.metric_sources.get("vhh_format_valid", "").partition("@")[0]
                    not in spec.evaluators
                )
            ):
                candidate.provenance["unverified_vhh_format"] = {
                    "value": candidate.metrics.pop("vhh_format_valid"),
                    "source": candidate.metric_sources.pop("vhh_format_valid", None),
                }
            annotate_sequence(candidate)
            reasons = (
                list(candidate.rejection_reasons)
                + basic_rejections(candidate, spec)
                + threshold_rejections(candidate, gates)
            )
            if before_evaluation and spec.policy.deduplicate_before_evaluation:
                if candidate.sequence in seen:
                    reasons.append("Exact duplicate screened before evaluation")
                if not reasons:
                    seen.add(candidate.sequence)
            if reasons:
                screening[candidate.id] = list(dict.fromkeys(reasons))
                rejected.append(candidate.model_dump(mode="json"))
            else:
                survivors.append(candidate.model_dump(mode="json"))
        self.store.event(
            state["run_id"],
            "stage_screened",
            {
                "round": state["round"],
                "stage": stage,
                "stage_index": -1 if before_evaluation else state["index"] - 1,
                "retained": len(survivors),
                "rejected": len(state["round_candidates"]) - len(survivors),
            },
        )
        has_next = bool(survivors) and state["index"] < len(spec.evaluators)
        next_node = "assess"
        if has_next:
            next_tool = self.settings.tools[spec.evaluators[state["index"]]]
            next_node = "memo" if next_tool.cache.enabled else "dispatch"
        return {
            "round_candidates": survivors,
            "round_rejected": rejected,
            "screening_rejections": screening,
            "assessment_issue": (
                f"No candidates have required screening evidence after {stage}"
                if state["round_candidates"]
                and not survivors
                and all(
                    any(
                        reason.startswith("Missing required evidence:")
                        for reason in screening[data["id"]]
                    )
                    for data in state["round_candidates"]
                )
                else state.get("assessment_issue")
            ),
            "evaluation_cached": [],
            "evaluation_misses": None,
            "evaluation_cache_keys": {},
            "next": next_node,
        }

    def assess(self, state: State):
        spec = Campaign.model_validate(state["spec"])
        combined = {candidate["id"]: candidate for candidate in state["candidates"]}
        current = state.get("round_rejected", []) + state["round_candidates"]
        combined.update({candidate["id"]: candidate for candidate in current})
        candidates, selected = assess(
            list(combined.values()),
            spec,
            state.get("screening_rejections"),
        )
        self.store.save_candidates(state["run_id"], candidates, selected)
        folder = self.store.root / "runs" / state["run_id"]
        write_json(folder / "candidates.json", candidates)
        counts = dict(
            Counter(reason for candidate in candidates for reason in candidate["rejection_reasons"])
        )
        current_ids = {candidate["id"] for candidate in current}
        evaluated_ids = {candidate["id"] for candidate in state["round_candidates"]}
        evaluated = [candidate for candidate in candidates if candidate["id"] in evaluated_ids]
        issue = state.get("assessment_issue")
        if evaluated and all(
            any(
                reason.startswith("Missing ") or reason.startswith("VHH numbering/")
                for reason in candidate["rejection_reasons"]
            )
            for candidate in evaluated
        ):
            issue = "Every evaluated candidate is missing required evidence; inspect the evaluator contract"
        summary = {
            "round": state["round"],
            "route": state["route"],
            "generated": len(current),
            "evaluated_survivors": len(state["round_candidates"]),
            "selected_total": len(selected),
            "cache_hits": state.get("round_cache_hits", 0),
            "rejection_counts": dict(
                Counter(
                    reason
                    for candidate in candidates
                    if candidate["id"] in current_ids
                    for reason in candidate["rejection_reasons"]
                )
            ),
        }
        previous = {candidate["id"]: candidate for candidate in state["candidates"]}
        current_selected = {
            candidate["id"]: candidate for candidate in candidates if candidate["id"] in selected
        }
        old_sequences = {
            previous[key]["cdr_sequence"] if spec.modality == "VHH" else previous[key]["sequence"]
            for key in state["selected"]
            if key in previous
        }
        new_sequences = {
            candidate["cdr_sequence"] if spec.modality == "VHH" else candidate["sequence"]
            for candidate in current_selected.values()
        }
        summary["new_unique_selected"] = len(new_sequences - old_sequences)
        summary["ranking_improved"] = False
        if spec.policy.rank_metric and current_selected:
            metric = spec.policy.rank_metric
            choose = max if spec.policy.rank_higher else min
            old_scores = [
                previous[key]["metrics"][metric] for key in state["selected"] if key in previous
            ]
            new_best = choose(
                candidate["metrics"][metric] for candidate in current_selected.values()
            )
            if old_scores:
                gain = (
                    new_best - choose(old_scores)
                    if spec.policy.rank_higher
                    else choose(old_scores) - new_best
                )
                summary["ranking_improved"] = gain > spec.search.rank_improvement_epsilon
        self.store.event(
            state["run_id"],
            "candidates_assessed",
            {
                "round": state["round"],
                "total": len(candidates),
                "selected": selected,
                "rejection_counts": counts,
                "summary": summary,
            },
        )
        return {
            "candidates": candidates,
            "selected": selected,
            "round_summaries": state.get("round_summaries", []) + [summary],
            "assessment_issue": issue,
        }

    def decide(self, state: State):
        if cancelled := self.cancellation(state):
            return cancelled
        spec = Campaign.model_validate(state["spec"])
        allowed = ["finish", "review"]
        route_budgets = [
            self.store.budget_status(state["run_id"], route + spec.evaluators, spec.budget)
            for route in spec.routes
        ]
        affordable_routes = [
            index for index, budget in enumerate(route_budgets) if budget["affordable"]
        ]
        alternatives = [
            (state["route"] + offset) % len(spec.routes)
            for offset in range(1, len(spec.routes))
            if (state["route"] + offset) % len(spec.routes) in affordable_routes
        ]
        costs = [budget["required"]["reserved_seconds"] for budget in route_budgets]
        preferred, route_stats = preferred_route(
            spec,
            state["route"],
            affordable_routes,
            state.get("round_summaries", []),
            costs,
        )
        if spec.search.route_selection == "cost_aware" and preferred is not None:
            alternatives = (
                [preferred] + [route for route in alternatives if route != preferred]
                if preferred != state["route"]
                else alternatives
            )
        if state["round"] < spec.budget.max_rounds:
            if state["route"] in affordable_routes:
                allowed.append("continue")
            if alternatives:
                allowed.append("switch")
        if state.get("assessment_issue"):
            decision = Decision(action="review", reason=state["assessment_issue"])
        elif stagnant(
            state.get("round_summaries", []),
            spec.search.max_stagnant_rounds,
        ):
            decision = Decision(
                action="finish"
                if len(state["selected"]) >= spec.policy.min_candidates
                else "review",
                reason="Configured search stagnation limit reached",
            )
        elif spec.decision_mode == "llm":
            try:
                decision = llm.decide(
                    self.settings.llm,
                    {
                        "allowed_actions": allowed,
                        "round": state["round"],
                        "route": state["route"],
                        "accepted_candidates": len(state["selected"]),
                        "desired_candidates": spec.policy.min_candidates,
                        "total_candidates": len(state["candidates"]),
                        "errors": state["errors"],
                        "budget": spec.budget.model_dump(mode="json"),
                        "jobs_used": len(self.store.list_jobs(state["run_id"])),
                        "route_budgets": route_budgets,
                        "recent_rounds": state.get("round_summaries", [])[-5:],
                        "route_statistics": route_stats,
                        "preferred_route": preferred,
                    },
                )
                if decision.action not in allowed:
                    raise ValueError("Model action is not currently allowed")
            except Exception as error:
                # Model/provider failures must never silently change execution policy.
                decision = Decision(
                    action="review", reason=f"Model decision failed: {type(error).__name__}"
                )
        elif len(state["selected"]) >= spec.policy.min_candidates:
            decision = Decision(action="finish", reason="Requested candidate count reached")
        elif "continue" in allowed or "switch" in allowed:
            decision = Decision(
                action=(
                    "continue"
                    if spec.search.route_selection == "cost_aware"
                    and preferred == state["route"]
                    and "continue" in allowed
                    else "switch"
                    if "switch" in allowed
                    else "continue"
                ),
                reason="Insufficient eligible candidates; use the next authorized round",
            )
        else:
            decision = Decision(
                action="review",
                reason="Round limit reached"
                if state["round"] >= spec.budget.max_rounds
                else "No complete generation/evaluation route fits the remaining budget",
            )
        self.store.event(state["run_id"], "workflow_decision", decision.model_dump())
        if decision.action in ("continue", "switch"):
            route = alternatives[0] if decision.action == "switch" else state["route"]
            return {
                "decision": decision.model_dump(),
                "round": state["round"] + 1,
                "route": route,
                "phase": "generate",
                "index": 0,
                "round_candidates": [],
                "round_rejected": [],
                "assessment_issue": None,
                "round_artifacts": {},
                "round_cache_hits": 0,
                "evaluation_cached": [],
                "evaluation_misses": None,
                "evaluation_cache_keys": {},
                "next": "dispatch",
            }
        return {
            "decision": decision.model_dump(),
            "next": "review",
            "status": "review_required",
        }

    def review(self, state: State):
        if cancelled := self.cancellation(state):
            return cancelled
        blocking_jobs = [
            job["id"]
            for job in self.store.list_jobs(state["run_id"])
            if job["status"] not in TERMINAL
        ]
        response = interrupt(
            {
                "type": "review",
                "run_id": state["run_id"],
                "selected": state["selected"],
                "errors": state["errors"],
                "assessment_issue": state.get("assessment_issue"),
                "target_warnings": state["target_report"]["warnings"],
                "blocking_jobs": blocking_jobs,
                "requirements": [
                    "construct",
                    "novelty",
                    "biological_access",
                    "computational_limitations",
                ],
            }
        )
        if isinstance(response, dict) and response.get("approved") is False:
            self.store.event(state["run_id"], "release_rejected", {"response": response})
            return {"status": "rejected", "next": "stop"}
        if not isinstance(response, dict) or response.get("approved") is not True:
            self.store.event(state["run_id"], "approval_invalid", {"response": response})
            return {"status": "review_required", "next": "review"}
        selected = response.get("candidate_ids", state["selected"])
        spec = Campaign.model_validate(state["spec"])
        requirements = {"construct", "novelty", "biological_access", "computational_limitations"}
        attestations = response.get("attestations", {})
        valid = (
            isinstance(selected, list)
            and all(isinstance(item, str) for item in selected)
            and bool(selected)
            and len(selected) == len(set(selected))
            and len(selected) <= spec.policy.selection_limit
            and set(selected) <= set(state["selected"])
            and isinstance(attestations, dict)
            and all(attestations.get(key) is True for key in requirements)
            and isinstance(response.get("reviewer"), str)
            and bool(response["reviewer"].strip())
            and not self.store.run(state["run_id"])["cancelled"]
            and not blocking_jobs
        )
        if not valid:
            self.store.event(state["run_id"], "approval_invalid", {"response": response})
            return {"status": "review_required", "next": "review"}
        self.store.event(state["run_id"], "release_approved", response)
        return {"approval": response, "selected": selected, "next": "export"}

    def export(self, state: State):
        folder = publish_export(self.store, state)
        return (
            {"export_dir": str(folder), "status": "exported"} if folder else {"status": "cancelled"}
        )
