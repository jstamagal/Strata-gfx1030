"""split a capture dir by request: split_cap.py SRC OUT_A OUT_B reqsA(comma) -> records/tokens of reqsA to OUT_A, rest to OUT_B"""
import sys
from pathlib import Path
import numpy as np
src, oa, ob = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ra = {int(x) for x in sys.argv[4].split(",")}
rb = 71936
raw = np.memmap(src / "steps.bin", dtype=np.uint8, mode="r")
n = raw.size // rb
recs = raw[: n * rb].reshape(n, rb)
seq = np.ascontiguousarray(recs[:, 8:12]).view(np.int32)[:, 0].astype(np.int64)
dt = np.dtype([("cell", "<i8"), ("tok", "<i4"), ("req", "<i4")])
toks = np.fromfile(src / "tokens.bin", dtype=dt)
starts = sorted((int(t["tok"]), int(t["req"])) for t in toks[toks["cell"] == -1])
req = np.full(n, -1, np.int64)
for s0, r in starts:
    req[seq >= s0] = r
for out, want in ((oa, lambda r: r in ra), (ob, lambda r: r not in ra)):
    out.mkdir(parents=True, exist_ok=True)
    sel = np.array([want(int(r)) for r in req])
    with open(out / "steps.bin", "wb") as f:
        for i0 in range(0, n, 512):
            idx = np.nonzero(sel[i0: i0 + 512])[0] + i0
            if len(idx):
                f.write(np.asarray(recs[idx]).tobytes())
    tsel = np.array([want(int(t["req"])) for t in toks])
    toks[tsel].tofile(out / "tokens.bin")
    print(out, int(sel.sum()), "records,", int(tsel.sum()), "token rows, requests", sorted({int(r) for r in req[sel]}))
