"""Publish complete, approved export bundles atomically and recover them idempotently."""

import csv
import io
import json
from pathlib import Path

from helixforge.files import file_hash, read_json, write_json
from helixforge.models import Campaign, Candidate
from helixforge.store import TERMINAL, Store, digest

EXPORT_FILES = {"sequences.csv", "evidence.json", "design-summary.md"}


def _existing_export(folder: Path, state: dict, selected: list[dict]):
    manifest = read_json(folder / "manifest.json")
    if (
        not isinstance(manifest, dict)
        or set(manifest) != EXPORT_FILES
        or any(file_hash(folder / name) != checksum for name, checksum in manifest.items())
    ):
        raise ValueError("Existing export has invalid checksums; refusing to overwrite it")
    evidence = read_json(folder / "evidence.json")
    if (
        evidence["campaign"] != state["spec"]
        or evidence["approval"] != state["approval"]
        or evidence["selected"] != selected
    ):
        raise ValueError("Existing export does not match the approved workflow snapshot")


def _ready(store: Store, run_id: str) -> bool:
    if store.run(run_id)["cancelled"]:
        return False
    if any(job["status"] not in TERMINAL for job in store.list_jobs(run_id)):
        raise ValueError("Cannot export while campaign jobs remain unsettled")
    return True


def publish_export(store: Store, state: dict) -> Path | None:
    run_id = state["run_id"]
    if not _ready(store, run_id):
        return None
    if state.get("approval", {}).get("approved") is not True:
        raise ValueError("Cannot export without explicit human approval")
    spec = Campaign.model_validate(state["spec"])
    candidates = {item["id"]: Candidate.model_validate(item) for item in state["candidates"]}
    selected = [candidates[key].model_dump(mode="json") for key in state["selected"]]
    if (
        not selected
        or len(selected) > spec.policy.selection_limit
        or len(state["selected"]) != len(set(state["selected"]))
        or any(candidate["rejection_reasons"] for candidate in selected)
    ):
        raise ValueError("Approved export must contain eligible candidates")
    folder = store.root / "runs" / run_id / "export"
    if folder.exists():
        _existing_export(folder, state, selected)
        store.event(run_id, "export_recovered", {"folder": str(folder)})
        return folder
    staging = folder.with_name(f".export-{digest(state['approval'])[:16]}")
    staging.mkdir(parents=True, exist_ok=True)
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(["sequence_id", "sequence"])
    for candidate in selected:
        writer.writerow([candidate["id"], candidate["sequence"]])
    # The final directory is invisible until the complete bundle is ready.
    (staging / "sequences.csv").write_text(stream.getvalue())
    write_json(
        staging / "evidence.json",
        {
            "campaign": state["spec"],
            "approval": state["approval"],
            "target": state["target_report"],
            "selected": selected,
            "all_candidates": state["candidates"],
            "jobs": store.list_jobs(run_id),
            "audit": store.audit(run_id),
        },
    )
    (staging / "design-summary.md").write_text(
        f"# Design Summary\n\n{spec.methodology}\n\n"
        f"Campaign: {spec.name}; label: {spec.label}; modality: {spec.modality}.\n\n"
        "Computational scores are not measured affinities. Validate any destination-specific "
        "format and policy before using the exported shortlist.\n\n"
        f"Workflow issues:\n{json.dumps(state['errors'], indent=2)}\n"
    )
    write_json(
        staging / "manifest.json",
        {name: file_hash(staging / name) for name in sorted(EXPORT_FILES)},
    )
    # Serialize publication against cancellation and queue mutation.
    with store.transaction():
        if not _ready(store, run_id):
            return None
        staging.rename(folder)
    store.event(run_id, "export_created", {"folder": str(folder)})
    return folder
