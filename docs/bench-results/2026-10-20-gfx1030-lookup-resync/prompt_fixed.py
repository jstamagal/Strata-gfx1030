"""Diagnostic: same benchmark prompts and sampled seed in each fresh server."""
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import strata_bench as b
nonce = os.environ.get('STRATA_BENCH_NONCE', '1792480000')
b.Suite.tag = lambda self, *parts: '-'.join([*map(str, parts), nonce])
print(f'Diagnostic fixed nonce={nonce}, sampling seed=7', flush=True)
original_chat = b.chat
def fixed_chat(*args, **kwargs):
    b.SAMPLING['seed'] = 7
    return original_chat(*args, **kwargs)
b.chat = fixed_chat
raise SystemExit(b.main())
