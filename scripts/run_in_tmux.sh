#!/usr/bin/env bash
# Thin wrapper delegating to the typed Typer CLI (`rlvr tmux`).
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 <session_name> <command>"
  exit 1
fi

exec python3 -m rlvr_analysis.cli tmux --name "$1" --cmd "$2"
