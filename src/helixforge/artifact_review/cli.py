"""Review existing candidate artifacts and apply a bounded documentary handoff."""

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

GPU_TYPES = ("RTX-3090", "A100-40G", "R2080", "cpu")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _write(path, data):
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(path)


def _json(path, data):
    _write(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _targets(raw):
    input_digest = _sha(raw)
    records = []
    header = None
    chunks = []

    def finish():
        seq = "".join(chunks)
        if not seq:
            raise ValueError(f"Empty FASTA sequence in record {len(records) + 1}")
        records.append(
            {
                "id": f"record-{len(records) + 1:03d}",
                "header": header,
                "length": len(seq),
                "sequence_sha256": _sha(seq.encode("ascii")),
                "fasta_sha256": input_digest,
            }
        )

    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header is not None:
                finish()
            header, chunks = line[1:].strip(), []
            if not header or any(ord(c) < 32 for c in header):
                raise ValueError(f"Invalid FASTA header at line {number}")
        else:
            residues = "".join(line.split())
            if header is None or not re.fullmatch("[A-Za-z]+", residues):
                raise ValueError(f"Expected protein FASTA letters after a header at line {number}")
            chunks.append(residues.upper())
    if header is None:
        raise ValueError("No FASTA records found")
    finish()
    return records


def load_request(config_path):
    config_path = Path(config_path).resolve(strict=True)
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    fields = {
        "target_file",
        "prompt",
        "mode",
        "generation_count",
        "review_target_count",
        "gpu_type",
    }
    if not isinstance(cfg, dict) or set(cfg) - fields:
        raise ValueError("Unexpected field in review configuration")
    cfg.setdefault("mode", "normal")
    if cfg["mode"] != "normal":
        raise ValueError("Expected mode=normal")
    for field in ("target_file", "prompt"):
        if not isinstance(cfg.get(field), str) or not cfg[field].strip() or "\0" in cfg[field]:
            raise ValueError(f"Missing or invalid {field}")
    cfg["prompt"] = cfg["prompt"].strip()
    if len(cfg["prompt"]) > 2000:
        raise ValueError("Expected a prompt of up to 2000 characters")
    cfg.setdefault("generation_count", 5)
    cfg.setdefault("review_target_count", 3)
    cfg.setdefault("gpu_type", "cpu")
    for field, minimum in (("generation_count", 1), ("review_target_count", 0)):
        if type(cfg[field]) is not int or cfg[field] < minimum:
            raise ValueError(f"Expected {field} to be an integer >= {minimum}")
    if cfg["gpu_type"] not in GPU_TYPES:
        raise ValueError("gpu_type must be one of: " + ", ".join(GPU_TYPES))
    path = (config_path.parent / Path(cfg["target_file"]).expanduser()).resolve(strict=True)
    cfg["target_file"] = str(path)
    raw = path.read_bytes()
    return cfg, raw, _targets(raw)


def _escape(value):
    return re.sub(r"([\\`*_|#<>\[\]])", r"\\\1", " ".join(str(value).splitlines()))


def _report(result, views):
    lines = [
        "# HelixForge review",
        "",
        f"Status: `{result['status']}`",
        f"Records inspected: {result['existing_candidate_count']}. Queued for human review: {result['pending_count']}.",
    ]
    for view in views:
        lines.extend(
            [
                "",
                "## " + _escape(view["target"]["header"]),
                "",
                f"Decision: `{view['decision']['action']}` ({view['decision']['source']}).",
                _escape(view["decision"]["reason"]),
            ]
        )
        lines.extend("- " + _escape(issue) for issue in view["issues"])
        for row in view["records"]:
            queued = row["candidate_id"] in view["pending_ids"]
            lines.append(
                f"- {_escape(row['candidate_id'])} · {row['evidence_state']} · {'queued' if queued else 'retained'}"
            )
            lines.extend("  - " + _escape(issue) for issue in row["issues"])
    return "\n".join(lines) + "\n"


def run_review(run_dir, cfg, targets, store, *, use_model=True):
    """Review each distinct input once, preserving original target order and audit paths."""
    from helixforge.artifact_review.graph import build_graph

    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    if any(run.iterdir()):
        raise FileExistsError("Choose an empty output directory for this run")
    with (run / "review-started").open("x", encoding="utf-8") as handle:
        handle.write("HelixForge review\n")
    result = {
        "status": "running",
        "run_id": run.name,
        "input_record_count": len(targets),
        "existing_candidate_count": 0,
        "generated_count": 0,
        "scientifically_evaluated_count": 0,
        "pending_count": 0,
        "human_approved_count": None,
        "delivery_scope": "not_exported",
        "review_cap_per_target": cfg["review_target_count"],
        "target_outcomes": [],
        "supervisor_sources": {},
        "live_kimi_attempts": 0,
    }
    _json(run / "result.json", result)
    trace, views = [], []
    try:
        groups = {}
        for target in targets:
            groups.setdefault(target["sequence_sha256"], []).append(target)
        graph = build_graph()
        for group in groups.values():
            target = group[0]
            archive = "materials/" + target["id"]
            state = graph.invoke(
                {
                    "target": target,
                    "store": Path(store),
                    "archive": run / archive,
                    "legacy_digest": target["fasta_sha256"] if len(targets) == 1 else None,
                    "cap": cfg["review_target_count"],
                    "prompt": cfg["prompt"],
                    "use_model": use_model,
                }
            )
            mats = state["materials"]
            decision, status, pending = state["decision"], state["status"], state["pending"]
            outcome = {
                "target_id": target["id"],
                "sequence_sha256": target["sequence_sha256"],
                "inventory_state": mats["inventory_state"],
                "status": status,
                "pending_ids": pending,
            }
            views.append(
                {
                    **mats,
                    "target": target,
                    "aliases": group[1:],
                    "status": status,
                    "pending_ids": pending,
                    "archive_directory": archive if mats["inventory_file"] else None,
                    "decision": decision,
                }
            )
            trace.append(
                {
                    "target_id": target["id"],
                    "sequence_sha256": target["sequence_sha256"],
                    "steps": [
                        "validate_fasta",
                        "inspect_archived_materials",
                        "supervisor_decision",
                        status,
                    ],
                    "context": state["context"],
                    "allowed_actions": decision["allowed_actions"],
                    "decision": decision,
                    "applied_status": status,
                    "pending_ids": pending,
                }
            )
            result["target_outcomes"].append(outcome)
            result["existing_candidate_count"] += len(mats["records"])
            result["pending_count"] += len(pending)
            result["live_kimi_attempts"] += decision["attempts"]

        states = {v["status"] for v in views}
        if len(states) == 1:
            result["status"] = states.pop()
        elif result["pending_count"]:
            result["status"] = "partial_review_ready"
        else:
            result["status"] = "multiple_target_states"
        result["unique_target_count"] = len(groups)
        result["supervisor_sources"] = dict(Counter(v["decision"]["source"] for v in views))
        _json(run / "candidates.json", {"scope": "existing_team_materials", "targets": views})
        _json(
            run / "handoff.json",
            {
                "run_id": run.name,
                "targets": result["target_outcomes"],
                "human_approval": "pending",
                "external_submission": "not_exported",
            },
        )
        _write(run / "report.md", _report(result, views))
    except Exception as exc:
        result.update(status="failed", error=str(exc))
        raise
    finally:
        _json(run / "trace.json", trace)
        _json(run / "result.json", result)
    return result


def main():
    import argparse
    import os
    from tempfile import mkdtemp

    example = Path("examples/artifact-review")
    parser = argparse.ArgumentParser(description="Review archived HelixForge candidate evidence.")
    parser.add_argument("--config", type=Path, default=example / "review.queue.json")
    parser.add_argument(
        "--store",
        type=Path,
        help="Evidence store (default: HF_EVIDENCE_STORE or examples/artifact-review/evidence)",
    )
    parser.add_argument(
        "--out", type=Path, help="Empty output directory (default: a new directory under runs/)"
    )
    parser.add_argument(
        "--live", action="store_true", help="Enable the Kimi supervisor using MOONSHOT_API_KEY"
    )
    args = parser.parse_args()
    try:
        if args.live and not os.environ.get("MOONSHOT_API_KEY", "").strip():
            raise ValueError("--live requires MOONSHOT_API_KEY")
        cfg, _, targets = load_request(args.config)
        folder = args.out
        if folder is None:
            runs = Path("runs")
            runs.mkdir(exist_ok=True)
            folder = Path(mkdtemp(prefix="review-", dir=runs))
        store = args.store or Path(os.environ.get("HF_EVIDENCE_STORE") or example / "evidence")
        result = run_review(folder, cfg, targets, store.expanduser(), use_model=args.live)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Review failed: {exc}\n")
    print(f"{result['status']} | {result['pending_count']} queued | {folder / 'report.md'}")


if __name__ == "__main__":
    main()
