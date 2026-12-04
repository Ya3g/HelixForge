# Performance Modules

These modules optimize computational throughput and search allocation. They do not demonstrate improved measured KD or wet-lab binding success. All new behavior is opt-in except recording completed-attempt timing.

## Independent Evaluation Cache

Configure an evaluator in operator settings:

```json
{
  "cache": {
    "enabled": true,
    "revision": "independent-evaluator-contract-1",
    "ttl_seconds": 86400,
    "input_kind": "structure"
  }
}
```

Only evaluation tools can cache. Enabling this is an operator assertion that:

- Each candidate is evaluated independently of batch size, membership and order.
- IDs, parent lineage, provenance, warnings and incoming rejection labels do not affect returned evidence.
- The tool depends on campaign/target configuration, target report, parameters, seed, candidate sequence, CDR annotation, current metrics and metric providers.
- For `input_kind=structure`, candidate structure content is an additional input.
- For `input_kind=sequence`, candidate structure is deliberately ignored.
- The evaluator does not depend on other incoming artifact paths or hidden mutable state. Provider/model changes require updating `version` or cache `revision`.

Do not enable caching for aggregate scorers, batch-dependent models, deliberate unseeded stochastic replicates, or tools that use undeclared files.

The fingerprint includes the tool definition, local executable/script hashes when available, configured verified weight hashes, resolved environment fingerprints, complete campaign configuration, target content, target report, parameters and seed. Candidate identity is remapped on reuse; scientific inputs are not. Target and structure paths are content-addressed. Full campaign metadata remains in the key, so changing a name, policy or budget can conservatively cause a miss. Credentials contribute only an opaque fingerprint; their values are not stored in cache entries. An unchanged version string cannot detect a remote provider silently replacing its weights.

Only successful, identity-validated evaluator results enter the cache. Explicit scientific rejections can be cached; infrastructure failures cannot. Echoed input metrics do not become new provider evidence. Results with provider-specific auxiliary artifacts are not cached, except the supervisor's execution manifest. New output structures must be locally readable and retain their content hash. Missing, modified, expired or malformed evidence is a miss.

The graph checkpoints the hit/miss plan before enqueueing. Only misses are sent to the tool, and a fully cached stage creates no prediction job. Original job IDs and metric sources are retained. Gates, final evidence checks and release review still run. If a suspended plan expires or files change before use, the workflow requests review instead of silently changing an already planned request. Generation admission still requires capacity for an uncached complete pipeline: the planner cannot assume that not-yet-generated candidates will be cache hits.

File hash memoization is bounded and keyed by file revision metadata; changes to size, mtime or ctime invalidate it. This avoids rereading unchanged model files for every stage in a long-lived client. Cache rows are lazily expired; automatic database compaction or cache artifact retention management is not implemented. Executable resolution follows the tool's working directory and effective PATH, including declared overrides. Inherited PATH/PYTHONPATH changes invalidate reuse. Relative executables or weights that cannot be resolved without a job-specific directory are not cached.

## Cost-Aware Search and Stagnation

Configure the campaign:

```json
{
  "search": {
    "route_selection": "cost_aware",
    "minimum_observations": 2,
    "max_stagnant_rounds": 3,
    "rank_improvement_epsilon": 0.001
  }
}
```

The default remains `round_robin`; the default stagnation limit is disabled.

The selector first explores affordable routes with too few observations. Once they meet the minimum, it prefers smoothed new unique shortlisted sequences per reserved execution second. Costs include the entire generation/evaluation route and configured retries. They are conservative configured bounds, not measured GPU latency. Budget admission remains authoritative.

Repeated selection of the same sequence does not count as new sequence progress. For VHH, CDR identity is used. Improvement in the declared final ranking metric also resets the stagnation window. It does not imply improved physical affinity. Historical gains are a heuristic, not a statistically calibrated predictor. `rank_improvement_epsilon` defaults to zero and can exclude numerical score noise from progress. Choose it for the declared metric's resolution, not as a KD cutoff. Legacy rounds without progress measurements are unknown, not zero-yield evidence.

A stagnation limit stops additional rounds when the configured window shows no new unique shortlist sequence and no ranking improvement. If enough candidates exist, the graph finishes to human review; otherwise it requests review. The limit also constrains LLM-driven continuation. Rare-success design campaigns may need a longer window or no stagnation limit.

Use distinct tool registrations for routes with different parameter sets. No policy here changes epitopes, model parameters, thresholds or budgets. The agent only chooses among authorized routes.

## Performance Report

```bash
conda activate bindcraft
helixforge --config CONFIG performance RUN_ID
```

The JSON report includes:

- Job states and configured reserved execution time.
- Observed completed-attempt seconds and timing coverage by tool.
- Reused candidate evaluations and fully avoided evaluator jobs.
- Per-stage retained/rejected counts.
- Per-round new unique shortlist sequences, ranking improvement and cache hits.

Reports distinguish observed runtime from configured upper bounds. Attempt times come from supervisor start/end records, include initialization and do not measure GPU kernel utilization. Legacy events without timing remain untimed rather than receiving estimated timings. Audit replay is deduplicated by attempt/stage keys. Use these measurements before tuning batch sizes, GPU packing or route budgets. Execution reservations use configured timeouts and retry limits; shutdown grace and remote cancellation cleanup are not a hard campaign wall-clock deadline.

The automated tests use synthetic processes and mocked interfaces. Real-tool speedups, cache compatibility and search-policy value need server-side profiling. Worker reconciliation polls only indexed active-job metadata rather than loading historical job payloads and prediction results on every tick.
