# Existing-Artifact Review

`demo.fasta` is a five-letter synthetic fixture. The two archive records are invented. HF-001 includes a text attachment and a matching job receipt. HF-002 lacks a receipt. Both are preserved in the report, and only HF-001 is eligible for the human queue under `review.queue.json`. With `review.pause.json`, the evidence is unchanged, but the missing receipt pauses the entire handoff.

## Review Request

[`review.queue.json`](review.queue.json) is a runnable request:

```json
{
  "target_file": "demo.fasta",
  "prompt": "[queue-complete]",
  "review_target_count": 2
}
```

- `target_file` resolves relative to the request file. The CLI normalizes target records and reviews aliases with identical sequences only once.
- `prompt` can use `[queue-complete]` to hand off complete records, `[pause-on-gaps]` to hold when a gap is detected, or `[hold]` to pause handoff.
- `review_target_count` is the maximum number of records queued per target. Set it to `0` to keep records out of the queue.

## Evidence Archive

Review only outputs that already exist. For each distinct target, the normalized inventory lives at `STORE/<sequence_sha256>/inventory.json` alongside the referenced files. The directory key is the SHA-256 digest of the normalized target letters: remove whitespace, uppercase the letters and exclude the FASTA header.

Each version-1 inventory declares `target_sequence_sha256` and a `candidates` list. A candidate row has `candidate_id`, `source`, `job_id` and an `evidence` list. Each attachment declares a `kind`, a path relative to the inventory directory and the SHA-256 of the file bytes. A record requires a verified `candidate_file` and `job_receipt` to be complete. The receipt must contain the same `candidate_id`, `job_id` and `target_sequence_sha256` as the record. Use the existing [example inventory](evidence/3c9140fc38f7bd4b0b5e1b12959f307aad436800f42405a36177792cfaf3a3bf/inventory.json) as a reference. Keep original IDs and receipts; do not manufacture a receipt for a missing job.

## Run and Inspect

From the repository root, after installing the dependencies:

```shell
helixforge-artifact-review --config examples/artifact-review/review.queue.json \
  --store examples/artifact-review/evidence
helixforge-artifact-review --config examples/artifact-review/review.pause.json \
  --store examples/artifact-review/evidence
```

For your own records, replace the two paths with your request and evidence root. The CLI prints the path to the report. Check `report.md` for missing evidence, `handoff.json` for pending IDs and `candidates.json` for archived file references. `trace.json` remains a machine-readable audit record. These steps check documentary provenance. They do not execute or re-score the upstream scientific tools.
