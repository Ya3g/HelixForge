import shutil
import sys
from pathlib import Path

import pytest

from helixforge.models import Campaign, Settings, Tool


@pytest.fixture(autouse=True)
def isolate_database_environment(monkeypatch):
    monkeypatch.delenv("HELIXFORGE_DATABASE_URL", raising=False)
    monkeypatch.delenv("HELIXFORGE_CHECKPOINT_URL", raising=False)


@pytest.fixture
def campaign():
    return Campaign(
        name="synthetic-test",
        track="IL7RA",
        modality="minibinder",
        lengths=(40, 100),
        target={
            "name": "SYNTHETIC_NOT_IL7RA",
            "accession": "P16871-1",
            "start": 1,
            "end": 236,
            "sequence": "A" * 236,
        },
        routes=[["generator"]],
        evaluators=["evaluator"],
        policy={
            "thresholds": [{"metric": "synthetic_score", "minimum": 0.5}],
            "rank_metric": "synthetic_score",
            "rank_provider": "evaluator@fixture",
        },
        budget={"max_rounds": 2, "max_jobs": 8, "max_reserved_seconds": 300},
        methodology="Synthetic orchestration test only; no scientific inference.",
    )


@pytest.fixture
def settings(tmp_path):
    # Keep executable test inputs independent of live workspace edits and synchronization.
    helper = tmp_path / "tool.py"
    shutil.copyfile(Path(__file__).parent / "fixtures" / "tool.py", helper)
    return Settings(
        data_dir=str(tmp_path / "data"),
        tools={
            name: Tool(
                kind="command",
                role=role,
                modalities=["minibinder"],
                argv=[sys.executable, str(helper), mode, "{input}", "{output}"],
                version="fixture",
                timeout_seconds=10,
            )
            for name, role, mode in [
                ("generator", "generate", "generate"),
                ("evaluator", "evaluate", "evaluate"),
            ]
        },
    )
