"""tools/gguf_dq.py - dequantize GGUF row blocks of any ggml type to float32 (the pinned gguf-py's numpy dequantizers;
Q2_0 = type 42 here, which gguf-py does not cover)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _paths import add_gguf_py  # noqa: E402
add_gguf_py()
from gguf import quants as _q  # noqa: E402
from gguf.constants import GGMLQuantizationType as _QT  # noqa: E402


def dq_q2_0(blocks: np.ndarray, n: int) -> np.ndarray:
    b = np.asarray(blocks).reshape(-1, 18)
    d = b[:, :2].copy().view(np.float16).astype(np.float32)
    qs = b[:, 2:]
    codes = np.stack([(qs >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(-1, 64).astype(np.float32)
    return ((codes - 1.0) * d).reshape(-1, n)


def dequant(t: int, rows: np.ndarray, n: int) -> np.ndarray:
    """rows: uint8 [r, row_bytes] of ggml type t -> float32 [r, n]"""
    if int(t) == 42:
        return dq_q2_0(rows, n)
    return _q.dequantize(np.asarray(rows), _QT(int(t))).reshape(-1, n).astype(np.float32)
