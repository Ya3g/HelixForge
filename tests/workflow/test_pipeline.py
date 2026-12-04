import time
from pathlib import Path

import pytest

from helixforge.files import read_json
from helixforge.models import Decision
from helixforge.runtime import Runtime
from helixforge.worker import Worker


def drive(runtime, run_id, worker=None):
    worker = worker or Worker(runtime.settings, runtime.store)
    deadline = time.monotonic() + 30
    result = runtime.advance(run_id)
    while result["next"] and not any(item["type"] == "review" for item in result["pending"]):
        assert time.monotonic() < deadline, result
        worker.tick()
        time.sleep(0.1)
        result = runtime.advance(run_id)
    for process in worker.children:
        process.wait(timeout=5)
    return result


def approval(**updates):
    return {
        "approved": True,
        "reviewer": "fixture",
        "attestations": {
            "construct": True,
            "novelty": True,
            "biological_access": True,
            "computational_limitations": True,
        },
    } | updates


def test_persistent_end_to_end_and_human_export(settings, campaign):
    first = Runtime(settings)
    run_id = first.create(campaign)
    started = first.advance(run_id)
    assert started["pending"][0]["type"] == "job"
    job_id = started["state"]["job_id"]
    restarted = Runtime(settings)
    assert restarted.advance(run_id)["state"]["job_id"] == job_id
    result = drive(restarted, run_id)
    assert result["pending"][0]["type"] == "review"
    assert len(result["state"]["selected"]) == 1
    assert len(restarted.store.list_jobs(run_id)) == 2
    assert len(restarted.store.candidates(run_id)) == 1
    assert not (restarted.store.root / "runs" / run_id / "export").exists()
    invalid = restarted.advance(run_id, approval(attestations={}))
    assert invalid["pending"][0]["type"] == "review"
    exported = restarted.advance(run_id, approval())
    assert exported["state"]["status"] == "exported"
    folder = Path(exported["state"]["export_dir"])
    evidence = read_json(folder / "evidence.json")
    assert evidence["selected"][0]["metric_sources"]["synthetic_score"] == "evaluator@fixture"
    assert set(read_json(folder / "manifest.json")) == {
        "sequences.csv",
        "evidence.json",
        "design-summary.md",
    }
    restarted.advance(run_id)
    assert len(restarted.store.list_jobs(run_id)) == 2


def test_route_switch_and_round_limit(settings, campaign):
    settings.tools["generator"].argv[2] = "empty"
    campaign.routes = [["generator"], ["generator"]]
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert result["state"]["round"] == 2
    assert result["state"]["route"] == 1
    assert result["state"]["selected"] == []
    assert len(runtime.store.list_jobs(run_id)) == 2
    assert runtime.advance(run_id, approval())["pending"][0]["type"] == "review"


def test_evaluator_cannot_change_sequence(settings, campaign):
    settings.tools["evaluator"].argv[2] = "mutate"
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert result["state"]["errors"]
    assert not result["state"]["selected"]


def test_execution_failure_is_not_scientific_success(settings, campaign):
    settings.tools["generator"].argv[2] = "fail"
    campaign.budget.max_rounds = 1
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert "code 7" in result["state"]["errors"][0]
    assert not result["state"]["selected"]


def test_budget_blocks_jobs_and_requires_review(settings, campaign):
    campaign.budget.max_jobs = 1
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert len(runtime.store.list_jobs(run_id)) == 0
    assert "budget exhausted" in result["state"]["errors"][-1]
    assert not result["state"]["selected"]


def test_llm_cannot_expand_action_space(settings, campaign, monkeypatch):
    campaign.decision_mode = "llm"
    campaign.budget.max_rounds = 1
    monkeypatch.setattr(
        "helixforge.llm.decide",
        lambda *args: Decision(action="continue", reason="Unauthorized continuation"),
    )
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert result["state"]["decision"]["action"] == "review"
    assert len(runtime.store.list_jobs(run_id)) == 2


def test_run_config_is_snapshotted(settings, campaign):
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    settings.tools["generator"].argv[2] = "fail"
    result = drive(Runtime(settings), run_id)
    assert len(result["state"]["selected"]) == 1


def test_cancel_blocks_export(settings, campaign):
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    drive(runtime, run_id)
    runtime.store.cancel(run_id)
    result = runtime.advance(run_id, approval())
    assert result["state"]["status"] == "cancelled"
    assert not result["pending"]


def test_release_rejection_is_terminal(settings, campaign):
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    drive(runtime, run_id)
    result = runtime.advance(run_id, {"approved": False})
    assert result["state"]["status"] == "rejected"
    assert not result["next"]


def test_idle_polling_preserves_the_checkpoint(settings, campaign):
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    runtime.advance(run_id)
    with runtime.session(run_id) as (graph, config):
        checkpoint_id = graph.get_state(config).config["configurable"]["checkpoint_id"]
    for _ in range(5):
        result = runtime.advance(run_id)
        assert result["pending"][0]["job_status"] == "queued"
    with runtime.session(run_id) as (graph, config):
        assert graph.get_state(config).config["configurable"]["checkpoint_id"] == checkpoint_id
    with pytest.raises(ValueError, match="only accepted at review"):
        runtime.advance(run_id, approval())


def test_exhausted_tool_retries_do_not_restart_design(settings, campaign):
    settings.tools["generator"].argv[2] = "fail"
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert result["state"]["status"] == "review_required"
    assert result["state"]["round"] == 1
    assert len(runtime.store.list_jobs(run_id)) == 1


def test_invalid_sequences_are_archived_without_expensive_evaluation(settings, campaign):
    settings.tools["generator"].argv[2] = "invalid"
    campaign.budget.max_rounds = 1
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert len(runtime.store.list_jobs(run_id)) == 1
    assert (
        "Sequence length outside campaign limits"
        in result["state"]["candidates"][0]["rejection_reasons"]
    )
    assert len(runtime.store.candidates(run_id)) == 1


def test_duplicates_are_removed_before_evaluation(settings, campaign):
    settings.tools["generator"].argv[2] = "duplicates"
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    jobs = runtime.store.list_jobs(run_id)
    assert len(jobs) == 2
    assert len(jobs[1]["payload"]["candidates"]) == 1
    assert len(result["state"]["candidates"]) == 2
    assert len(result["state"]["selected"]) == 1
    assert any(
        "Exact duplicate screened before evaluation" in candidate["rejection_reasons"]
        for candidate in result["state"]["candidates"]
    )


def test_duplicates_from_prior_rounds_do_not_repeat_external_work(settings, campaign):
    campaign.policy.min_candidates = 2
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert len(runtime.store.list_jobs(run_id)) == 3
    assert len(result["state"]["selected"]) == 1
    assert result["state"]["round_summaries"][-1]["evaluated_survivors"] == 0


def test_stage_gate_prevents_later_evaluation_and_preserves_rejection(settings, campaign):
    settings.tools["evaluator"].argv[2] = "low"
    settings.tools["expensive"] = settings.tools["evaluator"].model_copy(deep=True)
    settings.tools["expensive"].argv[2] = "evaluate"
    campaign.evaluators = ["evaluator", "expensive"]
    campaign.evaluation_gates = {
        "evaluator": [
            {
                "metric": "synthetic_score",
                "minimum": 0.5,
            }
        ]
    }
    campaign.policy.thresholds = []
    campaign.policy.rank_metric = None
    campaign.budget.max_rounds = 1
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert len(runtime.store.list_jobs(run_id)) == 2
    assert not result["state"]["selected"]
    assert (
        "Failed threshold: synthetic_score" in result["state"]["candidates"][0]["rejection_reasons"]
    )


def test_missing_stage_evidence_requires_review_not_another_round(settings, campaign):
    campaign.evaluation_gates = {"evaluator": [{"metric": "absent", "minimum": 0.5}]}
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert result["state"]["assessment_issue"]
    assert result["state"]["decision"]["action"] == "review"
    assert len(runtime.store.list_jobs(run_id)) == 2


def test_missing_final_evidence_does_not_repeat_an_unreachable_pipeline(settings, campaign):
    settings.tools["evaluator"].argv[2] = "missing"
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert "missing required evidence" in result["state"]["assessment_issue"]
    assert len(runtime.store.list_jobs(run_id)) == 2


def test_prefilter_thresholds_support_sequence_metrics(settings, campaign):
    campaign.policy.prefilter_thresholds = [
        {
            "metric": "sequence_cysteine_count",
            "maximum": 0,
        }
    ]
    campaign.budget.max_rounds = 1
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert len(runtime.store.list_jobs(run_id)) == 1
    assert not result["state"]["selected"]


def test_rule_decision_skips_unaffordable_alternative_routes(settings, campaign):
    settings.tools["generator"].argv[2] = "empty"
    settings.tools["expensive"] = settings.tools["generator"].model_copy(deep=True)
    settings.tools["expensive"].timeout_seconds = 290
    campaign.routes = [["generator"], ["expensive"], ["generator"]]
    campaign.budget.max_reserved_seconds = 50
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert result["state"]["route"] == 2
    assert [job["tool"] for job in runtime.store.list_jobs(run_id)] == ["generator", "generator"]


def test_llm_cannot_choose_a_round_that_exceeds_remaining_budget(settings, campaign, monkeypatch):
    campaign.decision_mode = "llm"
    campaign.budget.max_jobs = 2
    campaign.policy.min_candidates = 2
    summaries = []

    def decide(config, summary):
        summaries.append(summary)
        return Decision(action="continue", reason="Unauthorized continuation")

    monkeypatch.setattr("helixforge.llm.decide", decide)
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert "continue" not in summaries[0]["allowed_actions"]
    assert "recent_rounds" in summaries[0]
    assert result["state"]["decision"]["action"] == "review"
    assert len(runtime.store.list_jobs(run_id)) == 2


def test_rfdiffusion_design_index_batches_do_not_overlap(settings, campaign):
    from helixforge.workflow import Workflow

    settings.tools["generator"].kind = "rfdiffusion"
    campaign.parameters = {"generator": {"num_designs": 10}}
    runtime = Runtime(settings)
    run_id = runtime.store.create_run(campaign.model_dump(mode="json"))
    workflow = Workflow(settings, runtime.store)
    state = {
        "run_id": run_id,
        "spec": campaign.model_dump(mode="json"),
        "target_report": {},
        "route": 0,
        "phase": "generate",
        "index": 0,
        "round_candidates": [],
        "round_artifacts": {},
        "errors": [],
    }
    first = workflow.dispatch(state | {"round": 1})
    second = workflow.dispatch(state | {"round": 2})
    first_seed = runtime.store.job(first["job_id"])["payload"]["seed"]
    second_seed = runtime.store.job(second["job_id"])["payload"]["seed"]
    assert second_seed == first_seed + 10


def test_cancel_before_start_terminates_without_preparing_inputs(settings, campaign):
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    runtime.store.cancel(run_id)
    result = runtime.advance(run_id)
    assert result["state"]["status"] == "cancelled"
    assert not result["next"]
    assert not runtime.store.list_jobs(run_id)
    assert not (runtime.store.root / "runs" / run_id).exists()


def test_cancel_queued_wait_terminates_without_human_release_review(settings, campaign):
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    runtime.advance(run_id)
    runtime.store.cancel(run_id)
    result = runtime.advance(run_id)
    assert result["state"]["status"] == "cancelled"
    assert not result["next"]


def test_uncertain_job_is_reported_without_advancing_or_relaunching(settings, campaign):
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    job_id = runtime.advance(run_id)["state"]["job_id"]
    runtime.store.set_job(job_id, status="uncertain")
    result = runtime.advance(run_id)
    assert result["operator_action_required"] == [job_id]
    assert result["pending"][0]["job_status"] == "uncertain"
    assert len(runtime.store.list_jobs(run_id)) == 1


def test_explicit_evaluator_rejection_cannot_be_overridden_by_high_scores(settings, campaign):
    settings.tools["evaluator"].argv[2] = "reject"
    campaign.budget.max_rounds = 1
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert not result["state"]["selected"]
    assert (
        "Evaluator rejected the binding pose"
        in result["state"]["candidates"][0]["rejection_reasons"]
    )


def test_review_cannot_release_while_other_jobs_are_unsettled(settings, campaign):
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    drive(runtime, run_id)
    job_id = runtime.store.enqueue(run_id, "extra", "generator", {}, campaign.budget)
    result = runtime.advance(run_id, approval())
    assert result["pending"][0]["blocking_jobs"] == [job_id]
    assert not (runtime.store.root / "runs" / run_id / "export").exists()


def test_duplicate_screening_can_be_disabled_for_independent_reprediction(settings, campaign):
    campaign.policy.min_candidates = 2
    campaign.policy.deduplicate_before_evaluation = False
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert len(runtime.store.list_jobs(run_id)) == 4
    assert len(result["state"]["selected"]) == 1


def test_partial_export_is_not_published_and_can_be_resumed(settings, campaign, monkeypatch):
    from helixforge import release

    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    drive(runtime, run_id)
    original_write = release.write_json

    def fail_manifest(path, data):
        if path.name == "manifest.json":
            raise OSError("Synthetic interrupted export")
        return original_write(path, data)

    with monkeypatch.context() as patch:
        patch.setattr(release, "write_json", fail_manifest)
        with pytest.raises(OSError, match="interrupted export"):
            runtime.advance(run_id, approval())
    assert not (runtime.store.root / "runs" / run_id / "export").exists()
    result = Runtime(settings).advance(run_id)
    assert result["state"]["status"] == "exported"
    assert (Path(result["state"]["export_dir"]) / "manifest.json").is_file()
    assert len(runtime.store.list_jobs(run_id)) == 2


def test_export_recovery_verifies_and_never_overwrites_an_existing_bundle(settings, campaign):
    from helixforge.release import publish_export

    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    drive(runtime, run_id)
    state = runtime.advance(run_id, approval())["state"]
    folder = Path(state["export_dir"])
    hashes = read_json(folder / "manifest.json")
    assert publish_export(runtime.store, state) == folder
    assert read_json(folder / "manifest.json") == hashes
    (folder / "sequences.csv").write_text("Modified outside the workflow")
    with pytest.raises(ValueError, match="invalid checksums"):
        publish_export(runtime.store, state)
    assert (folder / "sequences.csv").read_text() == "Modified outside the workflow"


def test_repeated_campaign_reuses_evaluation_without_new_prediction_job(settings, campaign):
    from helixforge.performance import performance_report

    settings.tools["evaluator"].cache.enabled = True
    runtime = Runtime(settings)
    first = runtime.create(campaign)
    drive(runtime, first)
    second = runtime.create(campaign)
    result = drive(runtime, second)
    assert len(runtime.store.list_jobs(first)) == 2
    assert len(runtime.store.list_jobs(second)) == 1
    assert result["state"]["round_summaries"][0]["cache_hits"] == 1
    assert len(result["state"]["selected"]) == 1
    history = result["state"]["candidates"][0]["provenance"]["evaluations"]
    assert history[0]["job_id"] == runtime.store.list_jobs(first)[1]["id"]
    assert history[0]["cache_hit"] is True
    report = performance_report(runtime.store, second)
    assert report["cache"]["reused_candidate_evaluations"] == 1
    assert report["cache"]["avoided_evaluator_jobs"] == 1


def test_partial_hits_send_only_missing_candidates_to_the_evaluator(settings, campaign):
    settings.tools["evaluator"].cache.enabled = True
    runtime = Runtime(settings)
    first = runtime.create(campaign)
    drive(runtime, first)
    settings.tools["generator"].argv[2] = "mixed"
    runtime = Runtime(settings)
    second = runtime.create(campaign)
    result = drive(runtime, second)
    jobs = runtime.store.list_jobs(second)
    assert len(jobs) == 2
    assert len(jobs[1]["payload"]["candidates"]) == 1
    assert jobs[1]["payload"]["candidates"][0]["sequence"] == "G" * 60
    assert result["state"]["round_summaries"][0]["cache_hits"] == 1
    assert len(result["state"]["selected"]) == 2


def test_stagnation_guard_stops_unproductive_search_before_round_budget(settings, campaign):
    settings.tools["generator"].argv[2] = "empty"
    campaign.budget.max_rounds = 5
    campaign.search.max_stagnant_rounds = 2
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    result = drive(runtime, run_id)
    assert result["state"]["round"] == 2
    assert "stagnation" in result["state"]["decision"]["reason"]
    assert len(runtime.store.list_jobs(run_id)) == 2


def test_performance_report_uses_observed_time_and_screening_funnel(settings, campaign):
    from helixforge.performance import performance_report

    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    drive(runtime, run_id)
    report = performance_report(runtime.store, run_id)
    assert report["job_statuses"] == {"succeeded": 2}
    assert report["observed_completed_attempt_seconds"] > 0
    assert report["tools"]["evaluator"]["timed_attempts"] == 1
    assert report["screening_funnel"][0]["stage"] == "generation"
    assert report["rounds"][0]["new_unique_selected"] == 1


def test_frozen_cache_plan_does_not_change_after_input_mutation(settings, campaign, tmp_path):
    from helixforge.models import Candidate
    from helixforge.workflow import Workflow

    settings.tools["evaluator"].cache.enabled = True
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    structure = tmp_path / "input.cif"
    structure.write_text("original")
    candidate = Candidate(id="input", sequence="A" * 60, structure=str(structure))
    state = {
        "run_id": run_id,
        "spec": campaign.model_dump(mode="json"),
        "round": 1,
        "route": 0,
        "phase": "evaluate",
        "index": 0,
        "target_report": {},
        "round_candidates": [candidate.model_dump(mode="json")],
        "round_artifacts": {},
        "errors": [],
    }
    workflow = Workflow(settings, runtime.store)
    state.update(workflow.memo(state))
    structure.write_text("changed")
    result = workflow.dispatch(state)
    assert result["next"] == "review"
    assert "inputs changed" in result["errors"][0]
    assert not runtime.store.list_jobs(run_id)


def test_search_stagnation_is_a_hard_guard_for_llm_continuation(settings, campaign, monkeypatch):
    from helixforge.workflow import Workflow

    campaign.decision_mode = "llm"
    campaign.search.max_stagnant_rounds = 2
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    state = {
        "run_id": run_id,
        "spec": campaign.model_dump(mode="json"),
        "round": 2,
        "route": 0,
        "selected": ["eligible"],
        "assessment_issue": None,
        "round_summaries": [
            {"route": 0, "new_unique_selected": 0, "ranking_improved": False},
            {"route": 0, "new_unique_selected": 0, "ranking_improved": False},
        ],
    }

    def forbidden(*args):
        raise AssertionError("The LLM must not override a configured hard stop")

    monkeypatch.setattr("helixforge.llm.decide", forbidden)
    result = Workflow(settings, runtime.store).decide(state)
    assert result["decision"]["action"] == "finish"
    assert "stagnation" in result["decision"]["reason"]


def test_score_noise_does_not_reset_a_configured_stagnation_window(settings, campaign):
    from helixforge.models import Candidate
    from helixforge.workflow import Workflow

    campaign.search.rank_improvement_epsilon = 0.001
    runtime = Runtime(settings)
    run_id = runtime.create(campaign)
    (runtime.store.root / "runs" / run_id).mkdir(parents=True)
    old = Candidate(
        id="old",
        sequence="A" * 60,
        metrics={"synthetic_score": 0.9},
        metric_sources={"synthetic_score": "evaluator@fixture"},
    ).model_dump(mode="json")
    new = old | {"id": "new", "metrics": {"synthetic_score": 0.9000001}}
    state = {
        "run_id": run_id,
        "spec": campaign.model_dump(mode="json"),
        "round": 2,
        "route": 0,
        "candidates": [old],
        "selected": ["old"],
        "round_candidates": [new],
        "round_rejected": [],
        "round_summaries": [],
        "assessment_issue": None,
    }
    summary = Workflow(settings, runtime.store).assess(state)["round_summaries"][0]
    assert summary["new_unique_selected"] == 0
    assert summary["ranking_improved"] is False
