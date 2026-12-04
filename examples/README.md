# Examples

The examples are split by purpose:

- [`workflow/`](workflow/): complete synthetic CLI workflow, server tool settings and human approval template.
- [`artifact-review/`](artifact-review/): documentary review of existing candidate files, receipts and inventories.

Run workflow commands from the repository root after `python -m pip install -e '.[dev]'`:

```shell
helixforge --config examples/workflow/settings.demo.json validate examples/workflow/campaign.demo.json
helixforge --config examples/workflow/settings.demo.json start examples/workflow/campaign.demo.json
```

Run the existing-artifact reviewer from the repository root:

```shell
helixforge-artifact-review --config examples/artifact-review/review.queue.json \
  --store examples/artifact-review/evidence
```

All bundled targets, sequences, metrics and receipts are synthetic. Neither example establishes biological performance.
