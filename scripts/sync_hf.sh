#!/usr/bin/env bash
# Thin wrapper delegating to the typed Typer CLI (`rlvr sync`).
set -euo pipefail

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

MODE="${1:-push}"
SUBPATH="${2:-}"
if [[ -n "$SUBPATH" ]]; then
  exec python3 -m rlvr_analysis.cli sync --mode "$MODE" --subpath "$SUBPATH"
else
  exec python3 -m rlvr_analysis.cli sync --mode "$MODE"
fi
