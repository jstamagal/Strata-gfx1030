#!/bin/bash
# Engine-only profile wrapper. Called by the A/B server only inside the queued window.
set -euo pipefail
: "${TWOCARD_PROFILE_DIR:?profile output directory required}"
: "${TWOCARD_PROFILE_ENGINE:?engine required}"
mkdir -p "$TWOCARD_PROFILE_DIR"
export STRATA_TWOCARD_ROCTX=1
exec /opt/rocm/bin/rocprofv3 --hip-trace --kernel-trace --memory-copy-trace --marker-trace \
    --output-format csv --output-directory "$TWOCARD_PROFILE_DIR" --output-file trace -- "$TWOCARD_PROFILE_ENGINE" "$@"
