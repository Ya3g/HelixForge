from helixforge.performance import performance_report
from helixforge.store import Store


def test_replayed_attempt_and_cache_events_are_not_double_counted(settings, campaign):
    store = Store(settings)
    run_id = store.create_run(campaign.model_dump(mode="json"))
    job = store.enqueue(run_id, "fixture", "generator", {}, campaign.budget)
    store.set_job(job, status="succeeded", result={"candidates": []})
    for elapsed in (1, 2):
        store.event(
            run_id,
            "job_attempt_finished",
            {
                "job_id": job,
                "attempt": 1,
                "elapsed_seconds": elapsed,
            },
        )
        store.event(
            run_id,
            "evaluation_cache_hit",
            {
                "round": 1,
                "stage": "evaluator",
                "hits": 1,
                "fully_cached": True,
            },
        )
    report = performance_report(store, run_id)
    assert report["observed_completed_attempt_seconds"] == 2
    assert report["tools"]["generator"]["attempts"] == 1
    assert report["cache"]["reused_candidate_evaluations"] == 1
    assert report["cache"]["avoided_evaluator_jobs"] == 1


def test_legacy_untimed_attempts_do_not_receive_fake_runtime_estimates(settings, campaign):
    store = Store(settings)
    run_id = store.create_run(campaign.model_dump(mode="json"))
    job = store.enqueue(run_id, "fixture", "generator", {}, campaign.budget)
    store.event(run_id, "job_attempt_finished", {"job_id": job, "attempt": 1})
    report = performance_report(store, run_id)
    assert report["observed_completed_attempt_seconds"] == 0
    assert report["tools"]["generator"]["timed_attempts"] == 0
    assert report["reserved_execution_seconds"] == 10


def test_screening_report_disambiguates_generation_from_an_evaluator_with_the_same_name(
    settings, campaign
):
    store = Store(settings)
    run_id = store.create_run(campaign.model_dump(mode="json"))
    for index in (-1, 0):
        store.event(
            run_id,
            "stage_screened",
            {
                "round": 1,
                "stage": "generation",
                "stage_index": index,
                "retained": 1,
                "rejected": 0,
            },
        )
    assert len(performance_report(store, run_id)["screening_funnel"]) == 2


def test_performance_cli_does_not_require_model_credentials(settings, campaign, tmp_path, capsys):
    import json

    from helixforge.cli import main
    from helixforge.files import write_json

    store = Store(settings)
    run_id = store.create_run(campaign.model_dump(mode="json"))
    config = tmp_path / "settings.json"
    write_json(config, settings.model_dump(mode="json"))
    assert main(["--config", str(config), "performance", run_id]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["run_id"] == run_id
    assert report["cache"]["avoided_evaluator_jobs"] == 0
