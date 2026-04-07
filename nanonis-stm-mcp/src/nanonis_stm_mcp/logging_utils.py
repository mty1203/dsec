"""Structured logging utilities. Logs go to stderr only (never stdout for MCP stdio)."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


def setup_stderr_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure a logger that writes only to stderr."""
    logger = logging.getLogger("nanonis_stm_mcp")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


class AuditLogger:
    """Append-only JSONL audit log for every tool invocation."""

    def __init__(self, log_path: Optional[Path] = None) -> None:
        self._path = log_path or Path("logs/audit.jsonl")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._entries: list[dict[str, Any]] = []

    def log(
        self,
        *,
        actor: str = "ai",
        tool_name: str,
        args: dict[str, Any] | None = None,
        dry_run: bool = False,
        pre_state: str = "",
        post_state: str = "",
        allowed: bool = True,
        adapter_result: Any = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "actor": actor,
            "tool_name": tool_name,
            "args": args or {},
            "dry_run": dry_run,
            "pre_state": pre_state,
            "post_state": post_state,
            "allowed": allowed,
            "adapter_result": str(adapter_result) if adapter_result is not None else None,
            "error": error,
        }
        self._entries.append(entry)
        with open(self._path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._entries[-limit:]
