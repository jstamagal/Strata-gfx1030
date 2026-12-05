#!/bin/sh
# Serve the two-pass Flash-Next adapter with the dual-V620 IQ4_XS profile.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$here/.."
exec "$here/.venv/bin/python" "$here/serve/server.py" --engine strata --config "$here/strata-looped-qwen.json" "$@"
