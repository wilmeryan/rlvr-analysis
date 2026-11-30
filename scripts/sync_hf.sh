#!/usr/bin/env bash
# Thin wrapper delegating to the typed Typer CLI (`rlvr sync`; `.env` loaded via EnvSettings).
set -euo pipefail

MODE="${1:-push}"
SUBPATH="${2:-}"
if [[ -n "$SUBPATH" ]]; then
  exec python3 -m rlvr_analysis.cli sync --mode "$MODE" --subpath "$SUBPATH"
else
  exec python3 -m rlvr_analysis.cli sync --mode "$MODE"
fi
