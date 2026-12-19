"""Runtime configuration and filesystem paths."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    repo_root: Path = REPO_ROOT
    data_dir: Path = REPO_ROOT / "data"
    runtime_dir: Path = REPO_ROOT / "data" / "runtime"
    audit_log_path: Path = REPO_ROOT / "logs" / "audit.jsonl"
    confidence_threshold: float = 0.60
    high_risk_dispute_amount: float = 500.00
    tool_retry_limit: int = 1
    use_llm: bool = False
    openai_model: str = "gpt-4o-mini"

    @classmethod
    def from_env(
        cls,
        *,
        data_dir: Path | None = None,
        runtime_dir: Path | None = None,
        audit_log_path: Path | None = None,
    ) -> "Settings":
        repo_root = REPO_ROOT
        resolved_data = Path(data_dir) if data_dir else repo_root / "data"
        resolved_runtime = Path(runtime_dir) if runtime_dir else resolved_data / "runtime"
        resolved_audit = Path(audit_log_path) if audit_log_path else repo_root / "logs" / "audit.jsonl"
        llm_requested = _env_flag("CS_ORCHESTRATOR_USE_LLM", default=False)
        has_key = bool(os.getenv("OPENAI_API_KEY"))
        return cls(
            repo_root=repo_root,
            data_dir=resolved_data,
            runtime_dir=resolved_runtime,
            audit_log_path=resolved_audit,
            use_llm=llm_requested and has_key,
            openai_model=os.getenv("CS_ORCHESTRATOR_OPENAI_MODEL", "gpt-4o-mini"),
        )
