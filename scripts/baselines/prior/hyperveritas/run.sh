#!/usr/bin/env bash
# Run hyperveritas through the shared runner (pinning, logs, CSV); see ../README.md.
exec bash "$(dirname "${BASH_SOURCE[0]}")/../run.sh" hyperveritas "$@"
