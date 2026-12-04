"""Opt-in caching for independent, pure per-candidate evaluator evidence."""

import os
import time
from functools import lru_cache
from pathlib import Path

from helixforge.files import command_environment, executable_path, file_hash
from helixforge.models import Candidate, Tool, ToolResult
from helixforge.store import Store, digest


@lru_cache(maxsize=256)
def _hash_at_revision(path: str, inode: int, size: int, mtime: int, ctime: int) -> str:
    return file_hash(Path(path))


def _content_hash(path: Path) -> str:
    path = path.resolve()
    for _ in range(2):
        before = path.stat()
        result = _hash_at_revision(
            str(path),
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
            before.st_ctime_ns,
        )
        after = path.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) == (
            after.st_ino,
            after.st_size,
            after.st_mtime_ns,
            after.st_ctime_ns,
        ):
            return result
    raise OSError("File changed while computing cache fingerprint")


def _file_reference(value: str | None) -> dict | None:
    if value is None:
        return None
    path = Path(value)
    if not path.is_file():
        raise ValueError("Cache requires immutable, locally readable input/output files")
    return {"sha256": _content_hash(path)}


class EvaluationMemo:
    def __init__(self, store: Store, name: str, tool: Tool):
        self.store, self.name, self.tool = store, name, tool

    def keys(self, payload: dict) -> dict[str, str]:
        if not self.tool.cache.enabled:
            return {}
        try:
            fingerprint = self.tool.model_dump(mode="json")
            resolved_environment = command_environment(self.tool.environment)
            implementation = {}
            for index, value in enumerate(self.tool.argv):
                path = Path(value)
                if index == 0:
                    resolved = executable_path(value, self.tool.cwd, resolved_environment)
                    if resolved is None:
                        return {}
                    path = Path(resolved)
                elif not path.is_absolute():
                    if self.tool.cwd is None:
                        if path.suffix in (".py", ".sh", ".js", ".pl") or "/" in value:
                            return {}
                        continue
                    path = Path(self.tool.cwd) / path
                if path.is_file():
                    implementation[str(index)] = _content_hash(path)
            for value, expected in self.tool.weight_hashes.items():
                path = Path(value)
                if not path.is_absolute():
                    if self.tool.cwd is None:
                        return {}
                    path = Path(self.tool.cwd) / path
                if _content_hash(path) != expected:
                    return {}
            fingerprint["implementation"] = implementation
            # Credential changes and environment-driven model changes invalidate reuse.
            environment = {name: resolved_environment[name] for name in self.tool.environment}
            environment.update(
                {name: resolved_environment.get(name) for name in ("PATH", "PYTHONPATH")}
            )
            if self.tool.api_key_env:
                environment["api_key"] = os.environ[self.tool.api_key_env]
            fingerprint["environment"] = digest(environment)
            campaign = dict(payload["campaign"])
            target = dict(campaign["target"])
            target["structure"] = _file_reference(target.get("structure"))
            campaign["target"] = target
            report = dict(payload.get("target_report", {}))
            if report.get("structure"):
                report["structure"] = _file_reference(report["structure"])
            context = {
                "schema": 1,
                "tool": self.name,
                "config": fingerprint,
                "campaign": campaign,
                "parameters": payload["parameters"],
                "seed": payload["seed"],
                "target_report": report,
            }
            keys = {}
            for value in payload["candidates"]:
                candidate = Candidate.model_validate(value)
                inputs = {
                    "sequence": candidate.sequence,
                    "cdr_sequence": candidate.cdr_sequence,
                    "metrics": candidate.metrics,
                    "metric_sources": candidate.metric_sources,
                }
                if self.tool.cache.input_kind == "structure":
                    inputs["structure"] = _file_reference(candidate.structure)
                keys[candidate.id] = digest({"context": context, "candidate": inputs})
            return keys
        except (OSError, KeyError, ValueError):
            # Unsupported or unverifiable inputs are misses, never weakened keys.
            return {}

    def lookup(self, payload: dict) -> tuple[list[dict], list[dict], dict[str, str]]:
        keys = self.keys(payload)
        hits, misses = [], []
        for candidate in payload["candidates"]:
            key = keys.get(candidate["id"])
            record = self.store.cached_evaluation(key) if key else None
            valid = record is not None
            if valid:
                try:
                    for path, expected in record["files"].items():
                        if _content_hash(Path(path)) != expected:
                            valid = False
                            break
                    result = Candidate.model_validate(record["candidate"])
                    if result.sequence != candidate["sequence"] or not isinstance(
                        record["job_id"], str
                    ):
                        valid = False
                    if record["expires_at"] <= time.time():
                        valid = False
                except (OSError, KeyError, ValueError, TypeError):
                    valid = False
            if not valid:
                misses.append(candidate)
                continue
            result.id = candidate["id"]
            result.sequence = candidate["sequence"]
            result.provenance = {
                "cache_reuse": {
                    "key": key,
                    "job_id": record["job_id"],
                    "files": record["files"],
                    "expires_at": record["expires_at"],
                },
            }
            hits.append(result.model_dump(mode="json"))
        return hits, misses, keys

    @staticmethod
    def valid_hits(hits: list[dict]) -> bool:
        try:
            for candidate in hits:
                record = candidate["provenance"]["cache_reuse"]
                if record["expires_at"] <= time.time():
                    return False
                if any(
                    _content_hash(Path(path)) != expected
                    for path, expected in record["files"].items()
                ):
                    return False
            return True
        except (OSError, KeyError, ValueError, TypeError):
            return False

    def remember(self, keys: dict[str, str], inputs: list[dict], result: ToolResult, job_id: str):
        if not self.tool.cache.enabled or any(
            name != "execution_manifest" for name in result.artifacts
        ):
            return
        originals = {candidate["id"]: candidate for candidate in inputs}
        provider = f"{self.name}@{self.tool.version}"
        for output in result.candidates:
            key = keys.get(output.id)
            original = originals.get(output.id)
            if not key or not original or original["sequence"] != output.sequence:
                continue
            evidence = output.model_copy(deep=True)
            evidence.metrics = {
                metric: value
                for metric, value in output.metrics.items()
                if output.metric_sources.get(metric) == provider
            }
            evidence.metric_sources = {metric: provider for metric in evidence.metrics}
            evidence.parent_id = None
            evidence.provenance = {}
            files = {}
            if evidence.structure == original.get("structure"):
                evidence.structure = None
            if evidence.structure:
                try:
                    files[evidence.structure] = _file_reference(evidence.structure)["sha256"]
                except (OSError, ValueError):
                    continue
            if not (
                evidence.metrics
                or evidence.rejection_reasons
                or evidence.structure
                or evidence.cdr_sequence != original.get("cdr_sequence")
            ):
                continue
            self.store.cache_evaluation(
                key,
                {
                    "candidate": evidence.model_dump(mode="json"),
                    "files": files,
                    "job_id": job_id,
                    "expires_at": time.time() + self.tool.cache.ttl_seconds,
                },
                self.tool.cache.ttl_seconds,
            )
