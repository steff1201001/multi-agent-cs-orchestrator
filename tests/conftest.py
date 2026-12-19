from __future__ import annotations

from pathlib import Path

import pytest

from cs_orchestrator.config import REPO_ROOT, Settings
from cs_orchestrator.runtime import Orchestrator


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        repo_root=REPO_ROOT,
        data_dir=REPO_ROOT / "data",
        runtime_dir=tmp_path / "runtime",
        audit_log_path=tmp_path / "audit.jsonl",
        use_llm=False,
    )


@pytest.fixture
def orchestrator(settings: Settings) -> Orchestrator:
    return Orchestrator(settings)
