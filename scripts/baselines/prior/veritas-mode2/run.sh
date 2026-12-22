#!/usr/bin/env bash
# Run veritas-mode2 through the shared runner (pinning, logs, CSV); see ../README.md.
exec bash "$(dirname "${BASH_SOURCE[0]}")/../run.sh" veritas-mode2 "$@"
