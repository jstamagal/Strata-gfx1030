"""Read only explicitly named engine logs. Summary lines cannot recover original prefix cuts or HTTP routes."""
import argparse
import hashlib
import json
from pathlib import Path
import re

PATTERN = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read .*?, (\d+) generated .*?, (\d+) checkpoints")


def scan(path):
    text = path.read_text(errors="replace")
    rows = [tuple(map(int, match)) for match in PATTERN.findall(text)]
    long = [r for r in rows if r[0] >= 20000]
    # Not a classification of branches: interleaved conversations and restarts can also shorten a request.
    shorter = [(a, b) for a, b in zip(rows, rows[1:]) if b[0] < a[0] and b[1] > 0]
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "requests": len(rows), "requests_ge_20k": len(long),
            "adjacent_shorter_shared_requests": len(shorter),
            "routes": {route: text.count("POST " + route) for route in
                       ("/v1/responses", "/v1/messages", "/v1/chat/completions")},
            "original_prefix_cut_recorded": False,
            "checkpoint_positions_recorded": "strata trace: checkpoint at " in text,
            "conclusion": "cannot determine older-than-six cuts or counterfactual spread coverage from these summaries"}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("logs", nargs="+", type=Path)
    a = ap.parse_args()
    print(json.dumps([scan(p) for p in a.logs], indent=2))
