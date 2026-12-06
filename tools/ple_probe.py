#!/usr/bin/env python3
"""tools/ple_probe.py - an independent reference for the n-gram (PLE) lookup: the hash and the table read, in plain Python.

The engines pick 16 table rows per token with a hash and gather them into one vector.  A wrong hash, or a table read
under another hash than the one it was filled with, gives rows that are in range and look like any others.  This file
computes the same rows and reads the same table bytes with none of the engine's code, so the two can be compared.
No dependencies; nothing here starts a GPU.

  ple_probe.py rows  --ids 101,202,303 [HASH]                 the 16 rows each token reads
  ple_probe.py vec   --table T.gguf --ids 101,202,303 [HASH] [--out F.f32]
                                                              the rows and the gathered vector (float32 [tokens][16 * width])
  ple_probe.py check --engine EXE [--model M] --table T.gguf --ids ... [HASH]
                                                              run the engine's own --ple-rows / --ple-dump and compare rows and vectors
  ple_probe.py selftest [--engine EXE --model M]              the two published hashes on fixed tokens, synthetic tables whose rows
                                                              name themselves, and (with an engine) the engine on those tables

HASH (default: the settings the table file carries, else --base 10000000):
  --base N [--seed 1234] [--vocab 248320] [--layer 0] [--eos 248044]   the recipe: Qwen4-35B-A3B base 10000000, Qwen3.8-Flash-Next 20000000
  --hash-json FILE    {"layer_multipliers": [3], "head_vocab_sizes": [16], "head_offsets": [16], "eos_token_id": N}

The hash (ref: Qwen4MoeTextNGramEmbedding; engine/src/q4lite/q4_ple.cpp, engine/src/kernels/ngram.cpp): for token i and
n-gram size g in (2, 3), mixed = XOR over the last g tokens of token * multiplier (64-bit wrap), newest first; head h of
that size reads row mixed % size[h] + offset[h].  An EOS among the predecessors cuts the context there: it and every
older token count as EOS.  Before the first token the context is EOS.
"""
import argparse, json, os, struct, subprocess, sys, tempfile

M64 = (1 << 64) - 1
GAMMA, M1, M2 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB
EOS = 248044


def _splitmix(v):
    v = (v + GAMMA) & M64
    v = ((v ^ (v >> 30)) * M1) & M64
    v = ((v ^ (v >> 27)) * M2) & M64
    return v ^ (v >> 31)


def _is_prime(v):
    if v < 2 or v % 2 == 0:
        return v == 2
    d = 3
    while d * d <= v:
        if v % d == 0:
            return False
        d += 2
    return True


def recipe(base, seed=1234, vocab=248320, layer=0, heads=16, ngram=3, eos=EOS):
    """The hash both published models use, from its numbers."""
    half = max(1, ((1 << 63) - 1) // max(vocab, 1) // 2)
    mult = [2 * (_splitmix((seed + 10007 * layer + GAMMA * (i + 1)) & M64) % half) + 1 for i in range(ngram)]
    sizes, p = [], base - 1
    for _ in range((layer + 1) * heads):
        p += 1
        while not _is_prime(p):
            p += 1
        sizes.append(p)
    sizes = sizes[layer * heads:]
    return {"mult": mult, "vocab": sizes, "offset": [sum(sizes[:i]) for i in range(heads)], "eos": eos}


def rows(tokens, h, ctx=None):
    """rows[token][head]; ctx = the tokens before tokens[0], oldest first (None: the start of a sequence)."""
    ngram, heads = len(h["mult"]), len(h["vocab"])
    per, eos, c = heads // (ngram - 1), h["eos"], ngram - 1
    hist = list(ctx if ctx is not None else [eos] * c) + list(tokens)
    out = []
    for i in range(len(tokens)):
        p = c + i
        sh = [hist[p - s] if all(hist[q] != eos for q in range(p - s, p)) else eos for s in range(ngram)]
        row = []
        for g in range(2, ngram + 1):
            mixed = 0
            for pos in range(g):
                mixed ^= (sh[pos] * h["mult"][pos]) & M64
            row += [mixed % h["vocab"][(g - 2) * per + k] + h["offset"][(g - 2) * per + k] for k in range(per)]
        out.append(row)
    return out


def gguf_table(path):
    """(file offset of the table's first row, values a row, rows, ggml type, metadata) of per_layer_token_embd.weight."""
    with open(path, "rb") as f:
        def rd(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize(fmt)))

        def rstr():
            return f.read(rd("Q")[0]).decode("utf-8", "replace")
        T = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def rval(t):
            if t in T:
                return rd(T[t])[0]
            if t == 8:
                return rstr()
            et, n = rd("I")[0], rd("Q")[0]
            return [rval(et) for _ in range(n)]
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        rd("I")
        nt, nkv = rd("QQ")
        kv = {}
        for _ in range(nkv):
            k = rstr()
            kv[k] = rval(rd("I")[0])
        tens = {}
        for _ in range(nt):
            name = rstr()
            dims = list(rd("Q" * rd("I")[0]))
            ty, off = rd("I")[0], rd("Q")[0]
            tens[name] = (dims, ty, off)
        al = kv.get("general.alignment", 32)
        start = (f.tell() + al - 1) // al * al
    if "per_layer_token_embd.weight" not in tens:
        raise SystemExit(f"{path}: no per_layer_token_embd.weight")
    dims, ty, off = tens["per_layer_token_embd.weight"]
    return start + off, dims[0], dims[1], ty, kv


def hash_in_gguf(kv, eos=EOS):
    """The hash a GGUF file carries in its metadata (<arch>.ple.layer_multipliers / .head_vocab_sizes / .head_offsets), or None."""
    for k in kv:
        if k.endswith("ple.layer_multipliers"):
            pre = k[: -len("layer_multipliers")]
            if pre + "head_vocab_sizes" in kv and pre + "head_offsets" in kv:
                return {"mult": list(kv[k]), "vocab": list(kv[pre + "head_vocab_sizes"]), "offset": list(kv[pre + "head_offsets"]), "eos": eos}
    return None


def read_rows(path, row_ids):
    """Table rows as lists of floats (Q8_0, BF16, F16, F32); a row past the table's end is zeros, as in the engines."""
    off, w, n, ty, _ = gguf_table(path)
    out = []
    with open(path, "rb") as f:
        for r in row_ids:
            if r >= n:
                out.append([0.0] * w)
            elif ty == 8:   # Q8_0: blocks of (fp16 scale, 32 int8)
                f.seek(off + r * (w // 32) * 34)
                v = []
                for _ in range(w // 32):
                    b = struct.unpack("<e32b", f.read(34))
                    d = struct.unpack("<f", struct.pack("<f", b[0]))[0]
                    v += [struct.unpack("<f", struct.pack("<f", d * q))[0] for q in b[1:]]   # float32 products, as the engine's
                out.append(v)
            elif ty == 30:  # BF16: the top half of a float32
                f.seek(off + r * w * 2)
                out.append([struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in struct.unpack(f"<{w}H", f.read(w * 2))])
            elif ty == 1:
                f.seek(off + r * w * 2)
                out.append(list(struct.unpack(f"<{w}e", f.read(w * 2))))
            elif ty == 0:
                f.seek(off + r * w * 4)
                out.append(list(struct.unpack(f"<{w}f", f.read(w * 4))))
            else:
                raise SystemExit(f"{path}: ggml type {ty} is not read here (Q8_0, BF16, F16 and F32 are)")
    return out


def pick_hash(a, table=None):
    if a.hash_json:
        j = json.load(open(a.hash_json))
        return {"mult": [int(x) for x in j["layer_multipliers"]], "vocab": [int(x) for x in j["head_vocab_sizes"]], "offset": [int(x) for x in j["head_offsets"]],
                "eos": int(j.get("eos_token_id", a.eos))}, f"--hash-json {a.hash_json}"
    if a.base is not None:
        return recipe(a.base, a.seed, a.vocab, a.layer, eos=a.eos), f"the recipe: base {a.base}, seed {a.seed}, token vocab {a.vocab}, layer {a.layer}"
    if table:
        h = hash_in_gguf(gguf_table(table)[4], a.eos)
        if h:
            return h, "the table file's own settings"
    return recipe(10000000, a.seed, a.vocab, a.layer, eos=a.eos), "the recipe: base 10000000 (Qwen4-35B-A3B; nothing else was said)"


def gather(table, rws):
    """One vector per token: its rows one after the other, head 0 first (what the engine uploads)."""
    return [[x for row in read_rows(table, t) for x in row] for t in rws]


def engine_look(engine, model, table, ids, hash_args, dump):
    cmd = [engine] + (["--model", model] if model else []) + (["--ple-gguf", table] if table else ["--no-ple"]) + hash_args + ["--ple-rows", "--ids", ",".join(map(str, ids))]
    if dump:
        cmd += ["--ple-dump", dump]
    r = subprocess.run(cmd, capture_output=True, text=True)
    got = [[int(x.rstrip("*")) for x in l.split(":", 1)[1].split()] for l in r.stdout.splitlines() if l.startswith("token ")]
    return r.returncode, got, r.stdout + r.stderr


def engine_hash_args(a):
    if a.hash_json:
        return ["--ple-hash", a.hash_json]
    if a.base is not None:
        return ["--ple-hash", f"base={a.base},seed={a.seed},vocab={a.vocab},layer={a.layer}" + (f",eos={a.eos}" if a.eos != EOS else "")]
    return []


def write_test_table(path, n_rows, kv=None, width=128):
    """A small Q8_0 table whose rows name themselves: row r starts r % 100, (r // 100) % 100, (r // 10000) % 100 (scale 1)."""
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    kv = kv or {}
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv))
    for k, v in kv.items():
        head += s(k) + (struct.pack("<I", 8) + s(v) if isinstance(v, str) else struct.pack("<IIQ", 9, 10, len(v)) + b"".join(struct.pack("<Q", x) for x in v))
    head += s("per_layer_token_embd.weight") + struct.pack("<IQQIQ", 2, width, n_rows, 8, 0)
    head += b"\0" * (-len(head) % 32)
    blank = struct.pack("<e32b", 1.0, *([0] * 32))
    with open(path, "wb") as f:
        f.write(head)
        for r in range(n_rows):
            f.write(struct.pack("<e32b", 1.0, r % 100, (r // 100) % 100, (r // 10000) % 100, *([0] * 29)) + blank * (width // 32 - 1))


def rows_named_by(vec, width):
    return [round(vec[h * width]) + 100 * round(vec[h * width + 1]) + 10000 * round(vec[h * width + 2]) for h in range(len(vec) // width)]


def selftest(a):
    ok = True

    def say(good, text):
        nonlocal ok
        ok = ok and good
        print(("PASS " if good else "FAIL ") + text)
    t = rows([101, 202, 303], recipe(10000000))[2]
    say((t[0], t[8]) == (316499, 86356991), f"Qwen4-35B-A3B hash, tokens 101,202,303: token 303 reads rows {t[0]} (first 2-gram head) and {t[8]} (first 3-gram head)")
    t = rows([101, 202, 303], recipe(20000000))[2]
    say((t[0], t[8]) == (493037, 168741164), f"Qwen3.8-Flash-Next hash, the same tokens: {t[0]} and {t[8]}")
    toks = [101, 202, 303, EOS, 303, 7]
    h1 = recipe(1000)
    made = {"mult": [GAMMA | 1, 1234567891011, 99991], "vocab": [701 + 37 * i for i in range(16)], "eos": EOS}
    made["offset"] = [sum(made["vocab"][i + 1:]) for i in range(16)]   # heads laid out back to front
    all_at_once = rows(toks, made)
    one_by_one = [rows([t], made, ([EOS, EOS] + toks)[i:i + 2])[0] for i, t in enumerate(toks)]
    say(all_at_once == one_by_one, "one token at a time with the context carried over gives the rows of the pass over all of them (an EOS in the middle)")
    with tempfile.TemporaryDirectory() as d:
        plain, own, odd, hj = (os.path.join(d, n) for n in ("plain.gguf", "own.gguf", "made-up.gguf", "made-up.json"))
        write_test_table(plain, sum(h1["vocab"]))
        write_test_table(own, sum(h1["vocab"]), {"general.architecture": "strata-ple", "qwen4exp.ple.layer_multipliers": h1["mult"], "qwen4exp.ple.head_vocab_sizes": h1["vocab"],
                                                 "qwen4exp.ple.head_offsets": h1["offset"]})
        write_test_table(odd, sum(made["vocab"]), {"general.architecture": "strata-ple", "x.ple.layer_multipliers": made["mult"], "x.ple.head_vocab_sizes": made["vocab"],
                                                   "x.ple.head_offsets": made["offset"]})
        json.dump({"layer_multipliers": [str(m) for m in made["mult"]], "head_vocab_sizes": made["vocab"], "head_offsets": made["offset"]}, open(hj, "w"))
        for label, path, h in (("a table that carries its own settings", own, h1), ("a made-up hash carried by the table", odd, made)):
            hh = hash_in_gguf(gguf_table(path)[4])
            want = rows(toks, h)
            say(hh is not None and rows(toks, hh) == want and [rows_named_by(v, 128) for v in gather(path, want)] == want, f"{label}: the rows read from the file are the rows the hash names")
        if a.engine:
            for label, table, args, h in (("a plain table with --ple-hash base=1000", plain, ["--ple-hash", "base=1000"], h1), ("a table that carries its own settings", own, [], h1),
                                          ("a made-up hash carried by the table", odd, [], made), ("the made-up hash from a JSON file", plain, ["--ple-hash", hj], made)):
                dump = os.path.join(d, "e.f32")
                rc, got, text = engine_look(a.engine, a.model, table, toks, args, dump)
                want = rows(toks, h)
                vec = list(struct.unpack(f"<{len(toks) * 2048}f", open(dump, "rb").read())) if rc == 0 and os.path.exists(dump) else []
                named = [rows_named_by(vec[i * 2048:(i + 1) * 2048], 128) for i in range(len(toks))] if vec else None
                say(rc == 0 and got == want and named == want, f"engine, {label}: its rows and the rows its gathered vectors name are the reference's")
            rc, got, text = engine_look(a.engine, a.model, plain, toks, [], None)
            say(rc == 0 and "WARNING" in text and "base=1000" in text, "engine, a plain table under the wrong hash: it warns and names the base that fits")
    print("selftest:", "all passed" if ok else "FAILED")
    return 0 if ok else 1


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("cmd", choices=["rows", "vec", "check", "selftest"])
    p.add_argument("--ids", default="")
    p.add_argument("--table")
    p.add_argument("--engine")
    p.add_argument("--model")
    p.add_argument("--out")
    p.add_argument("--base", type=int)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--vocab", type=int, default=248320)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--eos", type=int, default=EOS)
    p.add_argument("--hash-json")
    a = p.parse_args()
    if a.cmd == "selftest":
        return selftest(a)
    ids = [int(x) for x in a.ids.replace(",", " ").split()]
    if not ids:
        raise SystemExit("--ids 1,2,3 is needed")
    if a.cmd in ("vec", "check") and not a.table:
        raise SystemExit("--table FILE.gguf is needed")
    h, how = pick_hash(a, a.table)
    rws = rows(ids, h)
    print(f"hash: {how}; it reaches {max(o + v for o, v in zip(h['offset'], h['vocab']))} rows")
    vec = gather(a.table, rws) if a.cmd in ("vec", "check") else None
    if a.cmd in ("vec", "check"):
        _, w, n, ty, _ = gguf_table(a.table)
        print(f"table {a.table}: ggml type {ty}, {w} values a row, {n} rows")
    for i, t in enumerate(ids):
        print(f"token {i} id {t}: " + " ".join(map(str, rws[i])))
        if vec:
            w, v = len(vec[i]) // len(rws[i]), vec[i]
            norm = sum(x * x for x in v) ** 0.5
            print(f"    vector: norm {norm:.6f}; head 0 starts {' '.join(f'{x:.6g}' for x in v[:4])}; head 8 starts {' '.join(f'{x:.6g}' for x in v[8 * w:8 * w + 4])}")
    if a.cmd == "vec" and a.out:
        with open(a.out, "wb") as f:
            for v in vec:
                f.write(struct.pack(f"<{len(v)}f", *v))
        print(f"wrote {a.out}: {len(vec)} tokens x {len(vec[0])} float32")
    if a.cmd == "check":
        if not a.engine:
            raise SystemExit("--engine EXE is needed")
        with tempfile.TemporaryDirectory() as d:
            dump = os.path.join(d, "e.f32")
            rc, got, text = engine_look(a.engine, a.model, a.table, ids, engine_hash_args(a), dump)
            if rc != 0:
                print(text)
                raise SystemExit(f"the engine's look ended with {rc}")
            n = len(vec[0])
            ev = struct.unpack(f"<{len(ids) * n}f", open(dump, "rb").read())
        same_rows = got == rws
        worst = max(abs(x - y) for i in range(len(ids)) for x, y in zip(vec[i], ev[i * n:(i + 1) * n]))
        print(f"engine rows == reference rows: {same_rows}; gathered vectors: max |engine - reference| {worst:.3g}")
        return 0 if same_rows and worst == 0.0 else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
