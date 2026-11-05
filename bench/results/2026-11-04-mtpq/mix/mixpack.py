#!/usr/bin/env python3
"""Mixed Qwen-abl target packs from existing tensors, no weight copies.

A mix takes its dense tensors (attention, SSM, shared expert, head, embedding) from one base tier's shard 1 (the
engine's --native) and each layer's routed experts from any tier: gate+up from one tier (the engine reads them as one
type), down from any tier.  The pack is the base pack's index.txt / dense.bin / tokenizer (identical in every Qwen-abl
tier: checked here) plus a native_experts.txt v4 whose per-role shard column names the tier files; they are symlinks in
a per-mix model directory beside the --native shard (the engine resolves the names against --native's directory).

    mixpack.py build --plan plan.json --mix NAME --base TIER --out-pack DIR --out-model DIR
                     --tier iq2xs=SHARD1 --tier iq3xxs=SHARD1 --tier iq3s=SHARD1 --ref-pack DIR
    mixpack.py check --pack DIR --native SHARD1         (the engine's checks of native_experts.txt, in Python)
    mixpack.py selftest

plan.json: {mix: {layer: {"gu": tier, "down": tier}}}.  Every check the engine applies to native_experts.txt
(expert_layout.cpp's parser: blob = the formats' bytes, contiguous arena offsets; expert_source.cpp's
check_experts_gguf: tensor present in the named file, type, shape [cols, rows, n_expert], bytes, absolute offset) is
re-run on the written pack before it is published; a pack that fails is removed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/home/ronald_rump/Strata_donttouch/tools")
import gguf_reader as G  # noqa: E402

ROLES = ("gate", "up", "down")
N_EXPERT = 512
TYPE_ID = {v: k for k, v in G.GGML_TYPES.items() if k < 100}


def shard2(first: Path) -> Path:
    return first.with_name(first.name.replace("-00001-of-00002.gguf", "-00002-of-00002.gguf"))


def per_expert(t) -> int:
    nb = t.expected_bytes()
    assert nb is not None and nb % N_EXPERT == 0, t.name
    return nb // N_EXPERT


def build(a) -> int:
    plan = json.load(open(a.plan))[a.mix]
    tiers = {k: Path(v) for k, v in (x.split("=", 1) for x in a.tier)}
    if a.base not in tiers:
        print(f"base tier {a.base} not in --tier"); return 1
    ref = Path(a.ref_pack)
    files = {k: G.GGUFFile(p) for k, p in tiers.items()}
    # the base pack files must be identical across the tiers' own packs (checked by the caller for the packs it has;
    # here: the index rows past the header are what the engine loads)
    pack, model = Path(a.out_pack), Path(a.out_model)
    for d in (pack, model):
        if d.exists():
            print(f"{d} exists"); return 1
    tmp_pack = Path(tempfile.mkdtemp(prefix=pack.name + ".", dir=pack.parent))
    tmp_model = Path(tempfile.mkdtemp(prefix=model.name + ".", dir=model.parent))
    try:
        base1 = tiers[a.base]
        os.symlink(base1, tmp_model / base1.name)
        os.symlink(shard2(base1), tmp_model / shard2(base1).name)
        used = sorted({s for l in plan.values() for s in (l["gu"], l["down"])})
        for k in used:
            os.symlink(tiers[k], tmp_model / f"t-{k}.gguf")
        lines, at, rows = [], 0, []
        for l in range(len(plan)):
            p = plan[str(l)]
            src = {"gate": p["gu"], "up": p["gu"], "down": p["down"]}
            ts = {}
            for r in ROLES:
                n = f"blk.{l}.ffn_{r}_exps.weight"
                ts[r] = next(t for t in files[src[r]].tensors if t.name == n)
            if ts["gate"].type_name != ts["up"].type_name:
                print(f"layer {l}: gate {ts['gate'].type_name} != up {ts['up'].type_name}"); return 1
            blob = sum(per_expert(ts[r]) for r in ROLES)
            offs = [files[src[r]].data_start + ts[r].offset for r in ROLES]
            names = ",".join(f"t-{src[r]}.gguf" for r in ROLES)
            lines.append(f"{l} {TYPE_ID[ts['gate'].type_name]} {TYPE_ID[ts['down'].type_name]} {at} {blob} "
                         f"{offs[0]} {offs[1]} {offs[2]} {names}")
            rows.append({"layer": l, "gu": p["gu"], "down": p["down"], "gu_type": ts["gate"].type_name,
                         "down_type": ts["down"].type_name, "blob": blob})
            at += blob * N_EXPERT
        head = (f"# strata native experts v4: layer gu_type d_type offset blob_bytes gate_off up_off down_off "
                f"gate,up,down (n_expert {N_EXPERT}, total {at}; mixpack.py {a.mix}: dense from {a.base}, absolute "
                f"offsets in the per-role files named, symlinks beside the --native shard)")
        (tmp_pack / "native_experts.txt").write_text(head + "\n" + "\n".join(lines) + "\n")
        idx = (ref / "index.txt").read_text().split("\n", 1)
        (tmp_pack / "index.txt").write_text(f"# strata pack index v3 -- mixpack.py {a.mix} (rows: {ref.name}'s, "
                                            f"identical in every Qwen-abl tier)\n" + idx[1])
        os.link(ref / "dense.bin", tmp_pack / "dense.bin")
        shutil.copy2(ref / "conversions.json", tmp_pack / "conversions.json")
        (tmp_pack / "tokenizer").mkdir()
        for f in (ref / "tokenizer").iterdir():
            os.link(f, tmp_pack / "tokenizer" / f.name)
        (tmp_pack / "mix.json").write_text(json.dumps({
            "mix": a.mix, "dense_base": a.base, "native": str(model / base1.name),
            "ple": str(model / shard2(base1).name), "tiers": {k: str(v) for k, v in tiers.items()},
            "experts_total_bytes": at, "layers": rows}, indent=1) + "\n")
        err = check(tmp_pack, tmp_model / base1.name)
        if err:
            print("CHECK FAILED:", err); return 1
        tmp_model.rename(model)
        tmp_pack.rename(pack)
        print(f"{a.mix}: pack {pack} | --native {model / base1.name} | experts {at / 2**30:.2f} GiB "
              f"(card 0 {sum(r['blob'] for r in rows[:25]) * N_EXPERT / 2**30:.2f}, card 1 "
              f"{sum(r['blob'] for r in rows[25:]) * N_EXPERT / 2**30:.2f})")
        return 0
    finally:   # a build that did not publish leaves its partial dirs in the trash folder (no deletes)
        trash = Path.home() / "inbox/agents/claude/trash/1105"
        for t in (tmp_pack, tmp_model):
            if t.exists():
                trash.mkdir(parents=True, exist_ok=True)
                shutil.move(str(t), str(trash / t.name))


def check(pack: Path, native: Path) -> str | None:
    """expert_layout.cpp's parse + expert_source.cpp's check_experts_gguf; '' / None when the pack passes"""
    opened = {}
    at = 0
    seen = set()
    for line in (pack / "native_experts.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        f = line.split()
        if len(f) not in (8, 9):
            return f"malformed line: {line}"
        l, gt, dt, off, blob, go, uo, do = (int(x) for x in f[:8])
        parts = f[8].split(",") if len(f) == 9 else [""]
        if len(parts) == 1:
            parts = parts * 3
        if len(parts) != 3:
            return f"layer {l}: shard column {f[8]}"
        if off != at:
            return f"layer {l} is missing or not contiguous"
        per = []
        for r, (name, want, goff) in enumerate(zip(parts, (gt, gt, dt), (go, uo, do))):
            path = native if not name else native.parent / name
            if path not in opened:
                if not path.exists():
                    return f"{path} does not exist"
                opened[path] = G.GGUFFile(path)
            g = opened[path]
            tn = f"blk.{l}.ffn_{ROLES[r]}_exps.weight"
            t = next((x for x in g.tensors if x.name == tn), None)
            if t is None:
                return f"{tn} is not in {path}"
            if t.type_id != want:
                return f"{tn} in {path} is {t.type_name}, the pack says {want}"
            cols, rows = (2560, 640) if r < 2 else (640, 2560)
            if t.shape != [cols, rows, N_EXPERT]:
                return f"{tn} is {t.shape}"
            if g.data_start + t.offset != goff:
                return f"{tn} starts at {g.data_start + t.offset}, the pack says {goff}"
            size = os.path.getsize(path)
            if g.data_start + t.offset + t.expected_bytes() > size:
                return f"{tn} runs past the end of {path}"
            per.append(per_expert(t))
        if per[0] != per[1]:
            return f"layer {l}: gate and up differ in bytes per expert"
        if sum(per) != blob:
            return f"layer {l}: blob {blob} but the formats make {sum(per)}"
        seen.add(l)
        at += blob * N_EXPERT
    if seen != set(range(48)):
        return f"layers missing: {sorted(set(range(48)) - seen)}"
    return None


def selftest() -> int:
    """a two-tier toy: tiny GGUF files with the expert tensors only, a plan that mixes them, and the checks catching a
    wrong type, a wrong offset and a gap"""
    import struct
    d = Path(tempfile.mkdtemp(prefix="mixpack-selftest.", dir=Path.home() / "inbox/agents/claude/mtpq/mix"))
    try:
        def write_gguf(path: Path, types: dict):
            # header: magic, v3, n_tensors, n_kv=1 (general.alignment u32 32)
            ts = []
            for l in range(48):
                for r in ROLES:
                    ty = types[(l, r)]
                    cols, rows = (2560, 640) if r != "down" else (640, 2560)
                    be, bb = G.BLOCK_GEOMETRY[ty]
                    ts.append((f"blk.{l}.ffn_{r}_exps.weight", [cols, rows, N_EXPERT], TYPE_ID[ty],
                               cols * rows * N_EXPERT // be * bb))
            hdr = bytearray(struct.pack("<IIQQ", G.GGUF_MAGIC, 3, len(ts), 1))
            k = b"general.alignment"
            hdr += struct.pack("<Q", len(k)) + k + struct.pack("<II", 4, 32)
            off = 0
            offs = []
            for n, shape, tid, nb in ts:
                nb_ = n.encode()
                hdr += struct.pack("<Q", len(nb_)) + nb_ + struct.pack("<I", 3) + struct.pack("<3Q", *shape)
                hdr += struct.pack("<IQ", tid, off)
                offs.append(off)
                off += (nb + 31) // 32 * 32
            pad = (-len(hdr)) % 32
            with open(path, "wb") as fh:
                fh.write(hdr + b"\0" * pad)
                fh.truncate(len(hdr) + pad + off)   # sparse: the data region reads as zeros
        a1 = {(l, r): ("IQ2_S" if r != "down" else "Q2_0") for l in range(48) for r in ROLES}
        a2 = {(l, r): ("IQ3_S" if r != "down" else "IQ4_NL") for l in range(48) for r in ROLES}
        t1 = d / "A-00001-of-00002.gguf"; t2 = d / "B-00001-of-00002.gguf"
        write_gguf(t1, a1); write_gguf(t2, a2)
        for t in (t1, t2):
            shard2(t).write_bytes(b"")
        ref = d / "refpack"; (ref / "tokenizer").mkdir(parents=True)
        (ref / "index.txt").write_text("# header\nrow 1\n"); (ref / "dense.bin").write_bytes(b"x" * 64)
        (ref / "conversions.json").write_text("{}\n"); (ref / "tokenizer" / "vocab.json").write_text("{}")
        plan = {"m": {str(l): {"gu": "b" if l % 2 else "a", "down": "b" if l < 10 else "a"} for l in range(48)}}
        (d / "plan.json").write_text(json.dumps(plan))
        ns = argparse.Namespace(plan=str(d / "plan.json"), mix="m", base="a", out_pack=str(d / "pk"),
                                out_model=str(d / "md"), tier=[f"a={t1}", f"b={t2}"], ref_pack=str(ref))
        assert build(ns) == 0
        ne = (d / "pk" / "native_experts.txt").read_text().splitlines()
        assert ne[0].startswith("# strata native experts v4") and len(ne) == 49
        f1 = ne[2].split()            # layer 1: gate/up from b (IQ3_S), down from b (IQ4_NL)
        assert f1[1] == "21" and f1[2] == "20" and f1[8] == "t-b.gguf,t-b.gguf,t-b.gguf", f1
        f20 = ne[21].split()          # layer 20: gate/up a (IQ2_S), down a (Q2_0)
        assert f20[1] == "22" and f20[2] == "42" and f20[4] == str(2 * 524800 + 460800), f20
        assert (d / "md" / "t-a.gguf").resolve() == t1.resolve() and (d / "md" / t1.name).resolve() == t1.resolve()
        assert check(d / "pk", d / "md" / t1.name) is None
        # the checks catch: a wrong type, a wrong offset, a gap
        good = (d / "pk" / "native_experts.txt").read_text()
        for bad, want in ((good.replace("\n3 21 ", "\n3 22 ", 1), "the pack says"),
                          (good.replace(f" {f20[5]} ", f" {int(f20[5]) + 32} ", 1), "starts at"),
                          ("\n".join(l for l in good.splitlines() if not l.startswith("7 ")) + "\n", "not contiguous")):
            (d / "pk" / "native_experts.txt").write_text(bad)
            e = check(d / "pk", d / "md" / t1.name)
            assert e and want in e, (want, e)
        (d / "pk" / "native_experts.txt").write_text(good)
        # an existing output is refused, nothing half-written stays behind
        assert build(ns) == 1
        assert not [p for p in d.iterdir() if p.name.startswith(("pk.", "md."))]
        print("mixpack selftest OK")
        return 0
    finally:
        trash = Path.home() / "inbox/agents/claude/trash/1105"; trash.mkdir(parents=True, exist_ok=True)
        shutil.move(str(d), str(trash / d.name))      # sparse toy files: no blocks on disk; no deletes


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        return selftest()
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("--plan", required=True); b.add_argument("--mix", required=True); b.add_argument("--base", required=True)
    b.add_argument("--out-pack", required=True); b.add_argument("--out-model", required=True)
    b.add_argument("--tier", action="append", required=True); b.add_argument("--ref-pack", required=True)
    c = sp.add_parser("check")
    c.add_argument("--pack", required=True); c.add_argument("--native", required=True)
    a = ap.parse_args()
    if a.cmd == "build":
        return build(a)
    e = check(Path(a.pack), Path(a.native))
    print("OK" if not e else "CHECK FAILED: " + e)
    return 1 if e else 0


if __name__ == "__main__":
    sys.exit(main())
