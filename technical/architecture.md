# Agent Architecture and Operational Boundaries

HelixForge is a tool-using protein-design agent. Its goal, available tools, revision limits and release policy are configured. It observes job results and evidence, chooses only among authorized transitions and stops at a completed, exhausted or human-review state. The deterministic graph described below is the agent's execution and policy substrate.

## Workflow

```text
Prepare -> Dispatch -> Wait -> Collect -> Prefilter -> Assess -> Decide -> Review -> Export
              ^                    |          |                   |
              +-- Next Transform --+          |                   |
              +-- Next Evaluator -------------+                   |
              +-- Affordable Next Round --------------------------+
```

The graph has explicit conditional edges. Tool waits and human review use LangGraph interrupts, backed by durable checkpoints. No graph node holds a GPU process while waiting. The run ID is the LangGraph thread ID.

Idle client polls read job status without advancing the graph or writing a new checkpoint. Uncertain execution is exposed as an operator action, not silently retried. Cancellation drains active work and ends as `cancelled`; it does not leave an impossible-to-approve release review.

Before dispatch, a conservative preflight checks whether the complete remaining pipeline fits the job, retry-time and external-call budgets. Next-round decisions consider only affordable routes. Transactional per-job admission is still the final authority. Optional LLM decisions receive recent round rejection summaries and route budget calculations, not just candidate counts.

Length and sequence-proxy checks happen before the first evaluator. Exact duplicate sequences within a batch or from earlier rounds are not evaluated again by default; disable `policy.deduplicate_before_evaluation` for deliberate independent re-prediction. This is project-local screening, not a statement about external novelty databases. Rejected candidates remain in the candidate library with permanent workflow screening reasons.

`policy.prefilter_thresholds` can check existing generation or sequence metrics.`evaluation_gates` maps evaluator names to thresholds applied immediately after that stage. Only survivors reach later evaluators. Missing required evidence for every candidate is treated as an evaluator/configuration issue requiring review, not an invitation to repeat an unreachable pipeline. Explicit tool rejections are preserved even when other scores are high.

An exhausted execution failure goes to review after the worker's bounded retries; only completed scientific outcomes can trigger another design round. RFdiffusion design-start indices advance by the batch size, preventing neighboring rounds from regenerating overlapping deterministic sample intervals.

An opt-in `memo` node can sit between prescreening and dispatch. It checkpoints per-candidate evaluation cache decisions before queue admission, preventing a restart from silently changing the inputs behind an idempotency key. Independent cache hits bypass prediction jobs, not gates or release review. See [Performance Modules](performance.md) for its input contract, cost-aware route selection, hard stagnation limits and observed timing reports.

The workflow is executable without an LLM. Optional model calls either produce a restricted configuration draft or a validated action enum. They cannot emit shell commands, change thresholds or increase execution budgets. Natural-language requests do not autonomously choose or fabricate a target sequence.

## Persistence

SQLAlchemy stores immutable run/configuration snapshots, jobs and application audit events. LangGraph stores workflow checkpoints separately. Production uses PostgreSQL for both; development defaults to separate SQLite databases. Environment variable names are stored, not resolved credentials.

Each run also contains target mappings, an input structure snapshot, campaign configuration, all assessed candidates and any approved export. Each job contains launch input, supervisor/child identities, logs, manifests, normalized output and a terminal record. Configured weight hashes are checked before execution; empty hash configuration is not equivalent to verified weights.

Run snapshots prevent later edits to operator tool definitions from changing an existing run. Worker scheduling capacities may change, but each queued job uses the tool definition captured at run creation.

Audit records are append-only through the application API, not tamper-proof against a database administrator. Backups and access controls are operational responsibilities.

## Job Lifecycle

```text
Queued -> Starting -> Running -> Succeeded
                         |  +-> Failed
                         |  +-> Cancelled
                         +----> Uncertain -> Operator Reconciliation -> Failed
```

Transactional claims serialize global concurrency and GPU reservation checks. Workers launch per-job supervisor processes and can exit independently. Supervisors write atomic terminal artifacts, allowing another worker to collect results after a restart. Local compute processes run in their own process groups so timeouts and cancellation can terminate descendants.

There is deliberately no promise of automatic exactly-once execution across every crash window. If a worker dies between recording a claim and confirming a supervisor, the job becomes uncertain, reserves its slot and is not relaunched. This trades automatic liveness for avoiding duplicate expensive computation.

For infrastructure retries, only configured local exit codes or transient HTTP failures qualify. Attempts have a bounded exponential dispatch delay; their maximum time is reserved when the job is first queued. Scientific rejections do not trigger infrastructure retries. New design rounds are separately budgeted.

The production resource model is one Linux host with one shared artifact directory. Native file locks serialize worker reconciliation and per-run graph clients; the same lock layer uses Windows file locking for local development. PostgreSQL supports durable state but does not turn this into a distributed execution system.

## Selection and Release

Campaigns supply target names, optional accessions, residue ranges, sequences, structures and hotspots; there is no built-in target registry. A reviewer must verify the intended construct. Target chain sequences are aligned to the supplied sequence, producing input-residue mapping. Unmapped hotspots and sequence mismatches fail. Repeated motifs, missing loops, glycosylation and biological assemblies still need inspection; a successful alignment is not biological validation.

Candidate selection first checks length and required evidence, then ranks by the configured metric/provider and greedily selects diverse sequences using a global alignment identity measure. The operator configures the export limit.

No scientific evaluator is invented when a dependency is absent. A generic local evaluator may supply additional evidence. Even successful tool execution is not proof of binding. Release always pauses for a named reviewer and explicit attestations. Approval is blocked while any campaign job is unsettled. An approved export is a local artifact, not an online submission. Export files are prepared under a staging directory and published by an atomic directory rename, serialized against cancellation and queue mutation. Recovery verifies an existing bundle against its checksums and approved snapshot instead of overwriting it.

## Deployment Checklist

1. Pin scientific tool commits and weights, verify licenses, install separate environments.
2. Configure absolute tool paths, persistent local storage, GPU limits and PostgreSQL.
3. Implement/test the external provider contract, including idempotency and cancellation.
4. Configure the exact model ID and endpoint; verify structured output support.
5. Verify target construct sequence, residue mapping, chains, assembly and epitope access.
6. Configure real metrics, provider-qualified thresholds and a numbering tool for VHH.
7. Run a small real-tool integration campaign before increasing budgets.
8. Test supervisor/worker restart and backup recovery on the actual server.
9. Review all candidate evidence and destination-specific requirements before release.
