#!/usr/bin/env bash
# Thin wrapper delegating to the typed Typer CLI (`rlvr sweep`).
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <sweep.yaml> <phase: killswitch|lr_sweep|matrix> [infra=h100_1gpu]"
  exit 1
fi

exec python3 -m rlvr_analysis.cli sweep --file "$1" --phase "$2" --infra "${3:-h100_1gpu}"
