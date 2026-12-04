"""Validated configuration and tool contracts."""

import re
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, allow_inf_nan=False)


class Target(Model):
    name: str
    accession: str | None = None
    start: int = Field(ge=1)
    end: int = Field(ge=1)
    sequence: str = Field(pattern=r"^[ACDEFGHIKLMNPQRSTVWY]+$")
    structure: str | None = None
    chains: list[str] = Field(default_factory=list)
    hotspots: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def length_matches(self):
        if self.end - self.start + 1 != len(self.sequence):
            raise ValueError("Target sequence must match the declared inclusive residue range")
        if self.structure and not self.chains:
            raise ValueError("Structure inputs require explicit chain selections")
        return self


class Threshold(Model):
    metric: str
    minimum: float | None = None
    maximum: float | None = None
    provider: str | None = None

    @model_validator(mode="after")
    def bounds(self):
        if self.minimum is None and self.maximum is None:
            raise ValueError("A threshold requires a bound")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("Threshold bounds are reversed")
        return self


class Policy(Model):
    thresholds: list[Threshold] = Field(default_factory=list)
    prefilter_thresholds: list[Threshold] = Field(default_factory=list)
    rank_metric: str | None = None
    rank_provider: str | None = None
    rank_higher: bool = True
    max_identity: float = Field(default=0.85, ge=0, le=1)
    max_sequence_hydrophobic_fraction: float | None = Field(default=None, ge=0, le=1)
    min_candidates: int = Field(default=1, ge=1, le=20)
    selection_limit: int = Field(
        default=20,
        ge=1,
        le=20,
        validation_alias=AliasChoices("selection_limit", "submission_limit"),
    )
    deduplicate_before_evaluation: bool = True

    @model_validator(mode="after")
    def enough_slots(self):
        if self.min_candidates > self.selection_limit:
            raise ValueError("min_candidates cannot exceed selection_limit")
        return self


class Budget(Model):
    max_rounds: int = Field(default=2, ge=1, le=100)
    max_jobs: int = Field(default=10, ge=1)
    max_reserved_seconds: int = Field(default=86400, ge=1)
    max_external_jobs: int = Field(default=20, ge=0)


class SearchPolicy(Model):
    route_selection: Literal["round_robin", "cost_aware"] = "round_robin"
    max_stagnant_rounds: int | None = Field(default=None, ge=1)
    minimum_observations: int = Field(default=2, ge=1)
    rank_improvement_epsilon: float = Field(default=0, ge=0)


class Campaign(Model):
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
    target: Target
    label: str = Field(
        default="generic",
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$",
        validation_alias=AliasChoices("label", "track"),
    )
    modality: Literal["minibinder", "VHH"]
    lengths: tuple[int, int]
    routes: list[list[str]] = Field(min_length=1)
    evaluators: list[str] = Field(default_factory=list)
    evaluation_gates: dict[str, list[Threshold]] = Field(default_factory=dict)
    parameters: dict[str, dict[str, Any]] = Field(default_factory=dict)
    policy: Policy = Field(default_factory=Policy)
    budget: Budget = Field(default_factory=Budget)
    search: SearchPolicy = Field(default_factory=SearchPolicy)
    decision_mode: Literal["rules", "llm"] = "rules"
    seed: int = Field(default=42, ge=0)
    methodology: str = Field(min_length=1)
    novelty_attestation: bool = False

    @model_validator(mode="after")
    def campaign_constraints(self):
        low, high = self.lengths
        if not 1 <= low <= high <= 5000:
            raise ValueError("Allowed length interval must satisfy 1 <= minimum <= maximum <= 5000")
        if any(not route for route in self.routes):
            raise ValueError("Every generation route must contain a tool")
        return self


class EvaluationCache(Model):
    enabled: bool = False
    revision: str = Field(default="1", min_length=1)
    ttl_seconds: int = Field(default=86400, ge=1)
    input_kind: Literal["sequence", "structure"] = "structure"


class Tool(Model):
    kind: Literal["command", "bindcraft2", "rfdiffusion", "proteinmpnn", "alphafold_http"]
    role: Literal["generate", "transform", "evaluate"]
    modalities: list[Literal["minibinder", "VHH"]] = Field(min_length=1)
    argv: list[str] = Field(default_factory=list)
    cwd: str | None = None
    environment: dict[str, str] = Field(default_factory=dict)
    timeout_seconds: int = Field(default=3600, ge=1)
    max_attempts: int = Field(default=1, ge=1, le=5)
    retry_exit_codes: list[int] = Field(default_factory=list)
    gpu_memory_mb: int = Field(default=0, ge=0)
    version: str = Field(min_length=1)
    weight_hashes: dict[str, str] = Field(default_factory=dict)
    base_url: str | None = None
    api_key_env: str | None = None
    submit_path: str = "/jobs"
    status_path: str = "/jobs/{job_id}"
    result_path: str = "/jobs/{job_id}/result"
    cancel_path: str = "/jobs/{job_id}/cancel"
    request_timeout_seconds: int = Field(default=30, ge=1)
    poll_seconds: float = Field(default=5, gt=0)
    cache: EvaluationCache = Field(default_factory=EvaluationCache)

    @model_validator(mode="after")
    def tool_contract(self):
        if self.kind == "alphafold_http":
            if self.role != "evaluate" or not self.base_url:
                raise ValueError("AlphaFold HTTP tools require evaluate role and base_url")
            if not re.match(r"^https?://", self.base_url):
                raise ValueError("base_url must use HTTP or HTTPS")
        elif not self.argv:
            raise ValueError("Local tools require an argv executable prefix")
        if self.kind == "bindcraft2" and self.role != "generate":
            raise ValueError("BindCraft2 adapters generate candidates")
        if self.kind == "rfdiffusion" and (
            self.role != "generate" or self.modalities != ["minibinder"]
        ):
            raise ValueError("The RFdiffusion adapter supports minibinder backbone generation")
        if self.kind == "proteinmpnn" and (
            self.role != "transform" or self.modalities != ["minibinder"]
        ):
            raise ValueError("The ProteinMPNN adapter transforms minibinder backbones")
        if self.cache.enabled and self.role != "evaluate":
            raise ValueError("Only independent evaluators can enable result caching")
        return self


class GPU(Model):
    id: str
    capacity_mb: int = Field(gt=0)


class LLMConfig(Model):
    model: str = ""
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    api: Literal["responses", "chat_completions"] = "responses"
    timeout_seconds: int = Field(default=90, ge=1)
    max_retries: int = Field(default=2, ge=0, le=5)
    reasoning_effort: str | None = None


class Settings(Model):
    data_dir: str = ".helixforge"
    database_url_env: str = "HELIXFORGE_DATABASE_URL"
    checkpoint_url_env: str = "HELIXFORGE_CHECKPOINT_URL"
    max_concurrent_jobs: int = Field(default=1, ge=1)
    probe_gpu_memory: bool = True
    gpus: list[GPU] = Field(default_factory=list)
    tools: dict[str, Tool] = Field(default_factory=dict)
    llm: LLMConfig = Field(default_factory=LLMConfig)

    @model_validator(mode="after")
    def unique_gpu_ids(self):
        if len({gpu.id for gpu in self.gpus}) != len(self.gpus):
            raise ValueError("GPU IDs must be unique")
        if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", key) for key in self.tools):
            raise ValueError("Tool names must be safe identifiers")
        return self


class Candidate(Model):
    id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    sequence: str = Field(pattern=r"^[ACDEFGHIKLMNPQRSTVWY]+$")
    parent_id: str | None = None
    structure: str | None = None
    cdr_sequence: str | None = Field(default=None, pattern=r"^[ACDEFGHIKLMNPQRSTVWY]+$")
    metrics: dict[str, float] = Field(default_factory=dict)
    metric_sources: dict[str, str] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    rejection_reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ToolResult(Model):
    candidates: list[Candidate] = Field(default_factory=list)
    artifacts: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def unique_candidates(self):
        ids = [candidate.id for candidate in self.candidates]
        if len(set(ids)) != len(ids):
            raise ValueError("Tool results must have unique candidate IDs")
        return self


class Decision(Model):
    action: Literal["finish", "continue", "switch", "review"]
    reason: str = Field(min_length=1)


def load_json(path: str | Path, schema):
    return schema.model_validate_json(Path(path).read_text())
