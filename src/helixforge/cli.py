"""Command-line entry point for operators and reviewers."""

import argparse
import json
import sys
import time
from pathlib import Path

from helixforge.files import write_json
from helixforge.llm import interpret_request
from helixforge.performance import performance_report
from helixforge.runtime import Runtime, load_campaign, load_settings
from helixforge.worker import Worker


def main(argv=None):
    parser = argparse.ArgumentParser(prog="helixforge")
    parser.add_argument("--config", required=True, help="Operator settings JSON")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("campaign")
    start = commands.add_parser("start")
    start.add_argument("campaign")
    for name in (
        "status",
        "advance",
        "cancel",
        "audit",
        "jobs",
        "candidates",
        "performance",
        "drive",
    ):
        command = commands.add_parser(name)
        command.add_argument("run_id")
    review = commands.add_parser("review")
    review.add_argument("run_id")
    review.add_argument("response", help="Approval/rejection JSON file")
    worker = commands.add_parser("worker")
    worker.add_argument("--once", action="store_true")
    worker.add_argument("--interval", type=float, default=1)
    draft = commands.add_parser("draft")
    draft.add_argument("template")
    draft.add_argument("--request", required=True)
    draft.add_argument("--output", required=True)
    resolve = commands.add_parser("resolve-job")
    resolve.add_argument("job_id")
    resolve.add_argument("--reason", required=True)
    resolve.add_argument("--execution-stopped", action="store_true")
    args = parser.parse_args(argv)
    try:
        settings = load_settings(args.config)
        runtime = Runtime(settings)
        command = args.command
        if command == "validate":
            from helixforge.workflow import validate_campaign

            spec = load_campaign(args.campaign)
            validate_campaign(spec, settings)
            result = {"valid": True, "campaign": spec.model_dump(mode="json")}
        elif command == "draft":
            spec = interpret_request(settings.llm, args.request, load_campaign(args.template))
            write_json(Path(args.output), spec.model_dump(mode="json"))
            result = {"draft": args.output, "requires_review": True}
        elif command == "start":
            run_id = runtime.create(load_campaign(args.campaign))
            result = {"run_id": run_id, **runtime.advance(run_id)}
        elif command == "worker":
            if args.interval <= 0:
                raise ValueError("Worker interval must be positive")
            worker = Worker(settings, runtime.store)
            if args.once:
                worker.tick()
            else:
                worker.serve(args.interval)
            return
        elif command == "status":
            result = runtime.status(args.run_id)
        elif command == "advance":
            result = runtime.advance(args.run_id)
        elif command == "review":
            pending = runtime.status(args.run_id)["pending"]
            if not pending or pending[0]["type"] != "review":
                raise ValueError("Campaign is not awaiting release review")
            result = runtime.advance(args.run_id, json.loads(Path(args.response).read_text()))
        elif command == "cancel":
            runtime.store.cancel(args.run_id)
            result = {"cancel_requested": True, "worker_required": True}
        elif command == "resolve-job":
            runtime.store.resolve(args.job_id, args.reason, args.execution_stopped)
            result = {"resolved": args.job_id}
        elif command == "audit":
            result = runtime.store.audit(args.run_id)
        elif command == "jobs":
            result = runtime.store.list_jobs(args.run_id)
        elif command == "candidates":
            result = runtime.store.candidates(args.run_id)
        elif command == "performance":
            result = performance_report(runtime.store, args.run_id)
        else:
            # Convenience driver: production can run the worker and graph client separately.
            worker = Worker(settings, runtime.store)
            while True:
                worker.tick()
                result = runtime.advance(args.run_id)
                if not result["next"] or any(
                    item["type"] == "review" for item in result["pending"]
                ):
                    break
                if result.get("operator_action_required"):
                    break
                time.sleep(0.5)
        print(json.dumps(result, indent=2))
    except KeyboardInterrupt:
        print("Client stopped. Submitted jobs remain supervised.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
