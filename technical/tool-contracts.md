# Tool Contracts

## Local Tool Interface

`kind=command` accepts an argv array. `{input}`, `{output}` and `{workdir}` are replaced literally, without a shell. `cwd` is relative to the operator settings file. Other relative command arguments are relative to that working directory. `environment` accepts literal values or `env:VARIABLE_NAME` references. Use the latter for credentials so secret values do not enter configuration snapshots. Tool definitions are trusted operator configuration and grant code execution.

The input JSON contains:

```json
{
  "campaign": {},
  "parameters": {},
  "seed": 42,
  "candidates": [],
  "artifacts": {},
  "target_report": {}
}
```

Write this schema to `{output}` and exit zero:

```json
{
  "candidates": [
    {
      "id": "candidate-id",
      "sequence": "ACDEFGHIKLMNPQRSTVWY",
      "parent_id": null,
      "structure": null,
      "cdr_sequence": null,
      "metrics": {"example_metric": 0.8},
      "provenance": {},
      "warnings": []
    }
  ],
  "artifacts": {"report": "/absolute/path/report.json"},
  "notes": []
}
```

This example sequence is shorter than most configured binder length ranges. Tool output is schema-checked independently of campaign length filtering. Non-finite metrics and duplicate candidate IDs are invalid. Use absolute artifact paths.

Generator/transformer candidate IDs receive a job namespace. Evaluators must return every input ID unchanged, with the exact input sequence; they may add metrics, structures, CDR annotations and warnings. Omitted or mutated sequences require human review. Evaluators may not silently discard failed candidates.

Metric sources are stamped by the supervisor as `TOOL_NAME@VERSION`, not accepted from the tool. A threshold can require that exact provider. Evaluations are kept in candidate provenance; later values update the current metric view with their provider recorded. Give semantically distinct measurements distinct names. Unchanged input scores echoed by an evaluator retain their original provider; use evaluator-specific metric names for independent measurements, including ones that happen to have identical numerical values.

## Built-in Native Adapters

### BindCraft2

`argv` is the console executable prefix, for example `["/srv/envs/bindcraft/bin/bindcraft"]`. The adapter appends `design` and a generated campaign file. `cwd` must be the BC2 repository so shipped presets can resolve. The adapter supplies targets, modality, lengths, seed, output directory and worker limits. Campaign parameters cannot override those protected fields.

`max_trajectories` defaults to 20 and must be positive. Results are parsed from `3_Ranked/!_Ranked.csv`; BC2 metadata and intermediate output remain in the job folder. Only finite numerical CSV cells become metrics. No ranked candidates is an empty scientific outcome, not a successful binder claim.

### RFdiffusion

`argv` is an inference prefix, such as `["/srv/envs/rfdiffusion/bin/python", "scripts/run_inference.py"]`. Parameters require `contigs`; `num_designs` defaults to 10. The adapter supplies the PDB input, isolated output prefix, deterministic mode, design start index and hotspots. Generated PDBs become `backbone:ID` artifacts; they are not yet sequence candidates. Configure ProteinMPNN as the next route stage.

### ProteinMPNN

`argv` is the official `protein_mpnn_run.py` prefix. `binder_chain` is mandatory: the adapter never guesses which RFdiffusion chain should be redesigned. `num_seq_per_target` defaults to 2, `sampling_temp` to 0.1 and batch size to 1. Each backbone is processed separately under the same supervised task deadline. The native FASTA entry is excluded; designed entries become candidates with backbone lineage. Their structures are explicitly labeled unvalidated backbones.

These adapters target the official CLI contracts. Pin and test your exact tool revisions before a production campaign.

## External AlphaFold Interface

The built-in adapter targets an explicit asynchronous job contract, not every vendor's native API. Paths are configurable:

| Operation | Default request | Response |
|---|---|---|
| Submit | `POST /jobs` with the input JSON above | `{"job_id":"remote-id"}` |
| Poll | `GET /jobs/{job_id}` | `{"status":"queued"}` |
| Collect | `GET /jobs/{job_id}/result` | ToolResult schema above |
| Cancel | `POST /jobs/{job_id}/cancel` | Successful HTTP response |

Supported states are `queued`, `running`, `succeeded`, `failed`, `cancelled`. Provider cancellation must mean the job is stopped, not merely that the request was received. Add a provider-specific adapter if its semantics differ.

The server must honor `Idempotency-Key` on submissions and return the same remote job for repeat submissions with the same key. This is necessary to recover a network failure after the remote service accepted a request. The remote job ID is persisted, so later attempts continue polling rather than resubmitting.

The supervisor persists `submission.json` before the first POST so a lost response does not erase evidence of a possible remote submission. Cancellation before an initial submission creates no remote job. Cancellation of an already attempted remote retry, including one in backoff, retains `uncertain` until remote shutdown is confirmed. Missing or revoked credentials do not prove that a remote job stopped. Retries keep their concurrency reservation during backoff.

Authentication is an optional bearer token resolved from `api_key_env`. Redirects are disabled, TLS verification is enabled, and credentials are not written into job manifests. Transport errors, HTTP 429 and 5xx are retryable only within the configured attempt budget. Unconfirmed remote execution/cancellation requires manual reconciliation rather than pretending the job stopped.

No undocumented conversion from AF3 confidence to affinity or to a project-specific ranking metric occurs. If an endpoint returns structures and PAE but no ipSAE, add a real local scoring tool as a subsequent evaluator.

## Evaluation Evidence

Campaign thresholds use `metric`, optional `provider`, and a `minimum` and/or `maximum`. Missing required evidence rejects the candidate. A configured rank metric must also exist with the expected provider.

Use separate screening and final thresholds when evaluation is expensive:

```json
{
  "policy": {
    "prefilter_thresholds": [
      {"metric": "sequence_cysteine_count", "maximum": 2}
    ],
    "thresholds": [
      {"metric": "af3_ipSAE", "minimum": 0.6}
    ],
    "deduplicate_before_evaluation": true
  },
  "evaluators": ["local_interface", "alphafold"],
  "evaluation_gates": {
    "local_interface": [
      {"metric": "interface_sanity", "minimum": 1}
    ]
  }
}
```

These are schema examples, not scientifically calibrated recommendations. Prefilter thresholds run before the first evaluator; stage gates run immediately after their named evaluator; final thresholds run only after all surviving candidates complete the evaluation pipeline. Evaluator names must be unique. Do not put metrics into an early gate when its producing tool has not run yet. Sequence hydrophobic fraction and cysteine count are available in the prefilter.

Tools may populate candidate `rejection_reasons` to explicitly reject a design. The workflow records those rejections and prevents later scores from resurrecting the candidate. Return the candidate rather than silently omitting its ID.

The only built-in developability-related measurements are explicitly named sequence proxies: hydrophobic fraction and cysteine count. They do not establish solubility, aggregation, exposed hydrophobic surface or expression.

VHH selection requires a nonempty `cdr_sequence` and `vhh_format_valid=1` from a configured trusted evaluator. Supply a validated numbering/format tool and optionally enforce its provider in thresholds. Sequence diversity uses CDRs for VHH and full sequences for minibinders. It is a project-local diversity procedure, not a certification of external novelty. Generator-only VHH validity labels are retained as unverified provenance and removed from evaluator inputs, so they cannot impersonate numbering evidence or mask a fresh evaluator's identical boolean result.
