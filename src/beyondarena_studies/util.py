"""Small helpers shared by the steps: timestamped log lines and JSON-lines files."""

from __future__ import annotations

import json
import time
from pathlib import Path


def log(message: str) -> None:
    """Print one progress line with the local time, flushed so a redirected log stays current."""
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}", flush=True)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def short_name(dataset: str) -> str:
    """``kick-57821d387256`` becomes ``kick``: the Data Foundry name without its hash."""
    return dataset.rsplit("-", 1)[0]
