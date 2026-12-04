#!/bin/sh
# Stop the user account's local model server, whichever deployment's it is, with whatever it is serving, and
# return once it is dead. A run still going starts another when it next needs one.
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
echo "current timestamp: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exec "$ROOT/../.venv/bin/python" -P -c 'from locus.analysis.mlx.lifecycle import stop; stop()'
