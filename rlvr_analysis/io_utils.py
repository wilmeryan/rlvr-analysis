"""Shared JSON / JSONL (optionally gzipped) helpers and rollout-dump file discovery."""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any, Protocol, TextIO, cast

from rlvr_analysis.constants import GZIP_SUFFIX, JSONL_GZ_SUFFIX, JSONL_SUFFIX, TEXT_ENCODING

JsonRow = dict[str, Any]


class SupportsToRow(Protocol):
    """Anything that serializes itself to a JSON row (every `rlvr_analysis.schemas.Record`)."""

    def to_row(self) -> JsonRow: ...


def to_json_row(row: SupportsToRow | JsonRow) -> JsonRow:
    return row if isinstance(row, dict) else row.to_row()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding=TEXT_ENCODING))


def read_json_or_empty(path: Path) -> JsonRow:
    """Read a JSON object, returning `{}` when the file is absent."""
    return read_json(path) if path.exists() else {}


def dumps_pretty(payload: Any) -> str:
    return json.dumps(payload, indent=2)


def write_json(path: Path, payload: Any) -> None:
    """Write indented JSON with a trailing newline (the format of every summary artifact)."""
    path.write_text(dumps_pretty(payload) + "\n", encoding=TEXT_ENCODING)


def _open_text(path: Path, mode: str) -> TextIO:
    opener = gzip.open if path.suffix == GZIP_SUFFIX else open
    return cast(TextIO, opener(path, mode + "t", encoding=TEXT_ENCODING))


def iter_jsonl(path: Path, *, skip_invalid: bool = False) -> Iterator[JsonRow]:
    """Yield one JSON object per non-blank line of a `.jsonl` or `.jsonl.gz` file."""
    with _open_text(path, "r") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if not skip_invalid:
                    raise


def read_jsonl(path: Path, *, skip_invalid: bool = False) -> list[JsonRow]:
    return list(iter_jsonl(path, skip_invalid=skip_invalid))


def write_jsonl(
    path: Path, rows: Iterable[SupportsToRow | JsonRow], *, append: bool = False
) -> None:
    """Write (or append) one JSON object per line, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", encoding=TEXT_ENCODING) as fh:
        for row in rows:
            fh.write(json.dumps(to_json_row(row)) + "\n")


def _rollout_stem(path: Path) -> str:
    return path.name.removesuffix(JSONL_GZ_SUFFIX).removesuffix(JSONL_SUFFIX)


def rollout_file_step(path: Path) -> int | None:
    """Parse the step number embedded in a rollout dump filename (`12.jsonl`, `step_0012.jsonl.gz`)."""
    stem = _rollout_stem(path)
    digits = "".join(ch for ch in stem if ch.isdigit())
    return int(digits) if digits else None


def list_rollout_files(rollout_dir: Path, *, include_gzipped: bool = True) -> list[Path]:
    """List rollout dumps sorted numerically by step, deduplicating `.jsonl` vs `.jsonl.gz`."""
    if not rollout_dir.exists():
        return []
    if not include_gzipped:
        return sorted(
            rollout_dir.glob(f"*{JSONL_SUFFIX}"),
            key=lambda p: (rollout_file_step(p) or 0, p.name),
        )

    by_stem: dict[str, Path] = {}
    for path in rollout_dir.glob(f"*{JSONL_SUFFIX}"):
        by_stem[_rollout_stem(path)] = path
    for path in rollout_dir.glob(f"*{JSONL_GZ_SUFFIX}"):
        # Prefer the finalized `.jsonl.gz` archive if both plain and gzipped copies exist.
        by_stem[_rollout_stem(path)] = path
    return sorted(by_stem.values(), key=lambda p: (rollout_file_step(p) or 0, p.name))
