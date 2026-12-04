# HelixForge

HelixForge is an auditable, durable agent for configurable protein-design campaigns. It observes campaign state, selects among authorized actions, coordinates candidate generation and computational evaluation, recovers from tool failures and pauses for human approval before exporting evidence.

See the [project website](docs/index.html).

The repository contains a tool-using agent runtime with persistent state, job supervision, GPU reservations, retries, cancellation, uncertainty handling, candidate provenance, selection and review/export.

BindCraft2, RFdiffusion, ProteinMPNN, AlphaFold and external prediction services run in their own environments. HelixForge does not install or validate their environments or weights, does not infer affinity from an execution receipt and does not submit results to an external service.

## Agent Model

HelixForge is agentic because it receives a goal, maintains context, chooses among permitted tools and transitions, reacts to observed results and continues until a stopping condition. The goal and policy come from campaign configuration; the agent cannot invent a target, tool command or budget.

The runtime is a deterministic LangGraph workflow. That workflow is the agent's control substrate, not a separate product category. Tool workers provide the acting side, the state store provides memory, evidence gates constrain selection and human review constrains release.

## Agentic Application Requirements

| Requirement | HelixForge Implementation |
| --- | --- |
| Emerging agentic framework | LangGraph `StateGraph`, durable checkpoints and interrupts. |
| Goal-directed behavior | A campaign defines the target, authorized routes, budgets, evaluator evidence and stopping policy. |
| Multi-step loop | Prepare, dispatch, observe, screen, assess, decide and repeat or release. |
| Tool use | BindCraft2, RFdiffusion, ProteinMPNN, local evaluator processes and asynchronous AlphaFold HTTP. |
| Memory and recovery | SQL run/job/event state plus LangGraph checkpoints; restart-safe workers and explicit uncertain-job reconciliation. |
| Adaptive decisions | Rule-based or constrained LLM selection among affordable routes and currently permitted actions. |
| Perception and feedback | Schema-checked tool results, metric-provider provenance, evidence gates, stagnation detection and candidate rejection reasons. |
| Human oversight | Named release approval, required attestations, durable review interrupt and atomic checksummed export. |
| Application surfaces | Installable `helixforge` CLI and artifact review command. |

The offline synthetic campaign demonstrates the complete agent loop without a model key. When enabled, the LLM is an AI decision layer over the same tools and policy; it cannot execute arbitrary shell text or widen its authority.

## Architecture

```text
Prepare -> Dispatch -> Wait -> Collect -> Prefilter -> Assess -> Decide -> Review -> Export
              ^                    |          |                   |
              +-- Next Transform --+          |                   |
              +-- Next Evaluator -------------+                   |
              +-- Affordable Next Round --------------------------+
```

The deterministic graph owns steps, branches and stopping rules. Campaign configuration owns scientific parameters and allowed routes. Workers execute tools outside the graph, so a waiting or restarted client does not hold a GPU process.

```text
HelixForge Agent Runtime
  |-- Campaign + Settings + Budgets
  |-- LangGraph Checkpoints
  |-- SQL Job/Event Store
  |-- Worker -> Per-Job Supervisor
  |              |-- BindCraft2
  |              |-- RFdiffusion -> ProteinMPNN
  |              |-- Local Evaluator
  |              `-- AlphaFold HTTP
  `-- Human Review -> Atomic Export
```

See [Architecture and Operational Boundaries](technical/architecture.md), [Tool Contracts](technical/tool-contracts.md) and [Performance Modules](technical/performance.md) for the detailed contracts.

## Repository Layout

```text
src/helixforge/                  Agent runtime, state, tools and CLI
src/helixforge/artifact_review/  Existing-artifact review subpackage
examples/workflow/               Complete synthetic workflow examples
examples/artifact-review/        Existing-file review fixtures
tests/workflow/                  Orchestration and tool integration tests
tests/artifact_review/           Evidence review tests
technical/                       Architecture and tool contracts
external/BindCraft2/             Pinned generation and screening submodule
external/RFdiffusion/            Pinned backbone-generation submodule
external/ProteinMPNN/            Pinned sequence-redesign submodule
```

## Install

Use Python 3.12 or later. The full execution layer is designed for a persistent Linux server. Windows is supported for development and synthetic agent tests; scientific tools should use their documented Linux environments.

```shell
git clone --recurse-submodules https://github.com/Ya3g/HelixForge.git
cd HelixForge
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
pytest -q
```

On PowerShell, activate with `.venv\Scripts\Activate.ps1`. The orchestration package does not import JAX or load model weights.

The `external/BindCraft2/` submodule pins the upstream source to a known revision. Initialize it later with `git submodule update --init --recursive`. Install BindCraft2's own environment and model assets by following its upstream instructions; the submodule does not install those dependencies automatically.

RFdiffusion and ProteinMPNN are also pinned as submodules under `external/`. Their Python environments, CUDA dependencies and model assets remain separate from HelixForge. This keeps the adapter integration and its tests reproducible without treating the upstream tool repositories as part of the orchestration package.

## Offline Integration Demo

The synthetic demo exercises the real agent loop, job queue, worker, result validation, selection, interrupt, approval and export. Its sequences and metric are artificial.

```shell
helixforge --config examples/workflow/settings.demo.json validate examples/workflow/campaign.demo.json
helixforge --config examples/workflow/settings.demo.json start examples/workflow/campaign.demo.json
```

`start` prints a run ID and stops at a durable job wait. Use that ID:

```shell
helixforge --config examples/workflow/settings.demo.json drive RUN_ID
helixforge --config examples/workflow/settings.demo.json status RUN_ID
helixforge --config examples/workflow/settings.demo.json jobs RUN_ID
helixforge --config examples/workflow/settings.demo.json candidates RUN_ID
```

After reviewing the candidates, edit a copy of [`examples/workflow/review.approval.json`](examples/workflow/review.approval.json), set `approved` appropriately, name the reviewer and complete every attestation. Approval requires explicit confirmation of construct identity, novelty, biological access and computational limitations.

```shell
helixforge --config examples/workflow/settings.demo.json review RUN_ID approval.json
```

An approved run writes `runs/<run-id>/export/` beneath the configured data directory with `sequences.csv`, `evidence.json`, `design-summary.md` and `manifest.json`.

## Configure Scientific Tools

Start from [`examples/workflow/settings.server.json`](examples/workflow/settings.server.json). Paths are operator-controlled argv arrays; HelixForge never asks a model to compose a shell command. Use absolute executable paths and separate Conda or virtual environments for each tool.

### BindCraft2

Install and verify [BindCraft2](https://github.com/PacesaLab/BindCraft2) separately. Configure the console executable, repository working directory, pinned version, GPU reservation and timeout:

```json
{
  "bindcraft2": {
    "kind": "bindcraft2",
    "role": "generate",
    "modalities": ["minibinder", "VHH"],
    "argv": ["/srv/envs/bindcraft/bin/bindcraft"],
    "cwd": "/srv/HelixForge/external/BindCraft2",
    "gpu_memory_mb": 20000,
    "timeout_seconds": 14400,
    "version": "PINNED_COMMIT_OR_RELEASE"
  }
}
```

The adapter writes a generated campaign, protects target, output, seed, modality and worker fields, and imports accepted candidates from BindCraft2's ranked output. Review the upstream license and install instructions before deployment.

### ProteinMPNN and RFdiffusion

An alternative minibinder route can generate backbones with RFdiffusion, then redesign them with ProteinMPNN:

```json
{
  "rfdiffusion": {
    "kind": "rfdiffusion",
    "role": "generate",
    "modalities": ["minibinder"],
    "argv": ["/srv/envs/rfdiffusion/bin/python", "scripts/run_inference.py"],
    "cwd": "/srv/HelixForge/external/RFdiffusion",
    "gpu_memory_mb": 20000,
    "timeout_seconds": 14400,
    "version": "PINNED_COMMIT"
  },
  "proteinmpnn": {
    "kind": "proteinmpnn",
    "role": "transform",
    "modalities": ["minibinder"],
    "argv": ["/srv/envs/proteinmpnn/bin/python", "protein_mpnn_run.py"],
    "cwd": "/srv/HelixForge/external/ProteinMPNN",
    "gpu_memory_mb": 4000,
    "timeout_seconds": 3600,
    "version": "PINNED_COMMIT"
  }
}
```

The campaign must provide an explicit RFdiffusion `contigs` string and ProteinMPNN `binder_chain`. See [Tool Contracts](technical/tool-contracts.md) for the complete parameter and artifact contract.

### AlphaFold Evaluation

The built-in AlphaFold adapter is an asynchronous HTTP client, not a wrapper around one vendor's native API. Configure:

```json
{
  "alphafold": {
    "kind": "alphafold_http",
    "role": "evaluate",
    "modalities": ["minibinder", "VHH"],
    "base_url": "https://YOUR_PROVIDER_ENDPOINT",
    "api_key_env": "ALPHAFOLD_API_KEY",
    "timeout_seconds": 3600,
    "request_timeout_seconds": 60,
    "poll_seconds": 10,
    "max_attempts": 2,
    "version": "PROVIDER_MODEL_VERSION"
  }
}
```

The service must implement the submit, poll, result and cancel routes and honor `Idempotency-Key`. Its result must follow the evaluator output schema. If your provider uses a different API, implement an adapter rather than putting provider-specific assumptions into the workflow. See [the exact HTTP contract](technical/tool-contracts.md#external-alphafold-interface).

Credentials are read from environment variables named in settings. Do not place secrets in campaign files. `.env` files are not loaded automatically.

### Custom Local Evaluators

Register any executable-producing evaluator with `kind: "command"`. The tool reads a JSON input path and writes a JSON result path; no shell interpolation occurs. This is the extension point for interface metrics, ipSAE/ipTM calculation, VHH numbering or project-specific quality gates. Metric sources are stamped as `TOOL_NAME@VERSION`, and missing evidence rejects a candidate rather than receiving a placeholder score.

## Define a Campaign

Every target is supplied by the operator. There is no fixed target registry.

```json
{
  "name": "example-campaign",
  "label": "my-target",
  "modality": "minibinder",
  "lengths": [40, 100],
  "target": {
    "name": "TARGET_NAME",
    "accession": "OPTIONAL_ACCESSION",
    "start": 1,
    "end": 120,
    "sequence": "EXACT_ONE_LETTER_TARGET_SEQUENCE",
    "structure": "relative/or/absolute/target.pdb",
    "chains": ["A"],
    "hotspots": ["A45", "A46"]
  },
  "routes": [["bindcraft2"], ["rfdiffusion", "proteinmpnn"]],
  "evaluators": ["alphafold"],
  "parameters": {
    "bindcraft2": {"max_trajectories": 100},
    "rfdiffusion": {"contigs": "A1-120/0 60-80", "num_designs": 10},
    "proteinmpnn": {"binder_chain": "B", "num_seq_per_target": 2, "sampling_temp": 0.1}
  },
  "policy": {
    "thresholds": [
      {"metric": "af3_ipSAE", "minimum": 0.6, "provider": "alphafold@PROVIDER_MODEL_VERSION"}
    ],
    "rank_metric": "af3_ipSAE",
    "rank_provider": "alphafold@PROVIDER_MODEL_VERSION",
    "min_candidates": 5,
    "selection_limit": 20,
    "max_identity": 0.85
  },
  "budget": {
    "max_rounds": 2,
    "max_jobs": 12,
    "max_reserved_seconds": 86400,
    "max_external_jobs": 4
  },
  "search": {
    "route_selection": "cost_aware",
    "max_stagnant_rounds": 2
  },
  "methodology": "Describe the intended construct, route and computational limitations.",
  "novelty_attestation": false
}
```

The example coefficients and parameters are schema illustrations, not recommendations. Supply an actual target sequence and structure, verify construct numbering, and choose thresholds appropriate to your evaluator. `selection_limit` is the maximum exported shortlist size, not a claim of experimental validity.

Validate before creating a run:

```shell
helixforge --config settings.json validate campaign.json
```

## Run and Operate

Start the campaign:

```shell
helixforge --config settings.json start campaign.json
```

For production, run the worker and graph client separately:

```shell
helixforge --config settings.json worker
helixforge --config settings.json advance RUN_ID
```

`advance` returns when a job is waiting, a release review is required or an operator must reconcile an uncertain job. `status` is read-only. Exiting a client or worker does not stop independent job supervisors.

Useful operations:

```shell
helixforge --config settings.json status RUN_ID
helixforge --config settings.json jobs RUN_ID
helixforge --config settings.json audit RUN_ID
helixforge --config settings.json performance RUN_ID
helixforge --config settings.json cancel RUN_ID
```

Set both `HELIXFORGE_DATABASE_URL` and `HELIXFORGE_CHECKPOINT_URL` to use PostgreSQL. Without them, a development run uses SQLite under `data_dir`. All clients and workers must share the persistent data directory and database.

The current execution model is one Linux host with a shared artifact directory. It is not a distributed scheduler. Do not place production runtime storage on an intermittent network-synchronized folder. Back up the database, checkpoints and artifacts together.

## Review and Recovery

Candidate selection applies length checks, duplicate screening, explicit tool rejections, stage evidence gates, final thresholds, provider checks and diversity selection. Rejected candidates remain in the evidence bundle with reasons.

Nothing is exported until a named reviewer approves the run. If any job is unsettled, approval is refused. The export is staged and published atomically, with checksums and an evidence snapshot.

A job becomes `uncertain` when HelixForge cannot prove that local descendants or a remote request stopped. Do not relaunch it. Inspect the job logs and provider state, stop any live work, then reconcile explicitly:

```shell
helixforge --config settings.json resolve-job JOB_ID \
  --execution-stopped \
  --reason "Verified remote job stopped and no local process is alive"
```

Reconciliation marks the job failed; it does not submit a replacement prediction.

## Optional Existing-Artifact Review

The repository also retains a standalone documentary reviewer for teams that already have candidate files, receipts and an inventory. It checks file hashes and receipt identity, then produces a review queue, report and machine-readable audit trace. It does not generate candidates or replace the scientific agent runtime.

```shell
helixforge-artifact-review --config examples/artifact-review/review.queue.json \
  --store examples/artifact-review/evidence
```

See [the evidence review guide](examples/artifact-review/README.md) for the review outputs.

## Optional Model Assistance

The agent runs without an LLM. To enable a model, set an exact identifier in `settings.llm`. `helixforge draft` can produce a restricted campaign draft that preserves the template target and tools. With `decision_mode: "llm"`, the model may choose only one of the currently authorized actions. Invalid output or provider failure requires review and cannot silently change policy.

## Verification Status

The automated suite covers generic configuration, orchestration, worker persistence, retries, cancellation, uncertainty, target mapping, selection, human approval, export, local tool adapters and a mocked AlphaFold HTTP contract. The offline integration demo uses synthetic executables.

Real GPU inference with specific BindCraft2, RFdiffusion, ProteinMPNN and AlphaFold deployments requires server-side integration testing. Computational scores are screening evidence, not measured affinity. Experimental claims require independent wet-lab validation.
