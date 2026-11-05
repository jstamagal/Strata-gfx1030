#!/usr/bin/env python3
"""Per-tensor provenance check between GGUF sets: type, size and a content hash (whole tensor up to 64 MiB, else
eight 1 MiB slices at fixed fractions) for every tensor of every shard; then, per pair of sets, how many tensors of
the same name and type are byte-identical, and which differ.
usage: tcmp.py table SET=first-shard.gguf ... --out tables.json ;  tcmp.py cmp tables.json A B"""
import hashlib, json, os, re, sys
sys.path.insert(0, "/home/ronald_rump/Strata_donttouch/tools")
import gguf_reader as G

FULL = 64 << 20


def shards(first):
    m = re.match(r"(.*)-00001-of-(\d{5})\.gguf$", first)
    return [f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf" for i in range(1, int(m.group(2)) + 1)] if m else [first]


def table(first):
    out = {}
    for path in shards(first):
        g = G.GGUFFile(path)
        offs = sorted((t.offset, t.name) for t in g.tensors)
        end = {}
        size = os.path.getsize(path)
        for i, (o, n) in enumerate(offs):
            end[n] = (offs[i + 1][0] if i + 1 < len(offs) else size - g.data_start)
        with open(path, "rb") as fh:
            for t in g.tensors:
                nb = t.expected_bytes() or (end[t.name] - t.offset)
                h = hashlib.sha1()
                base = g.data_start + t.offset
                if nb <= FULL:
                    fh.seek(base); h.update(fh.read(nb))
                else:
                    for k in range(8):
                        fh.seek(base + (nb - (1 << 20)) * k // 7); h.update(fh.read(1 << 20))
                out[t.name] = {"type": t.type_name, "shape": t.shape, "bytes": nb, "hash": h.hexdigest()[:16],
                               "shard": os.path.basename(path)}
    return out


def main():
    if sys.argv[1] == "table":
        res = {}
        out = sys.argv[sys.argv.index("--out") + 1]
        for a in sys.argv[2:]:
            if a == "--out" or a == out: continue
            k, f = a.split("=", 1)
            res[k] = table(f)
            print(k, len(res[k]), "tensors", flush=True)
        json.dump(res, open(out, "w"))
    else:
        res = json.load(open(sys.argv[2])); A, B = res[sys.argv[3]], res[sys.argv[4]]
        same_t = [n for n in A if n in B and A[n]["type"] == B[n]["type"]]
        ident = [n for n in same_t if A[n]["hash"] == B[n]["hash"]]
        diff_same_type = [n for n in same_t if A[n]["hash"] != B[n]["hash"]]
        diff_type = [n for n in A if n in B and A[n]["type"] != B[n]["type"]]
        fam = lambda ns: {re.sub(r"blk\.\d+\.", "blk.N.", n): 0 for n in ns}
        def fams(ns):
            c = {}
            for n in ns:
                f = re.sub(r"blk\.\d+\.", "blk.N.", n); c[f] = c.get(f, 0) + 1
            return dict(sorted(c.items()))
        print(f"{sys.argv[3]} vs {sys.argv[4]}: {len(A)} / {len(B)} tensors, {len(same_t)} same name+type, "
              f"{len(ident)} byte-identical, {len(diff_same_type)} same type but different bytes, {len(diff_type)} different type")
        print("  identical by family:", fams(ident))
        print("  same type, different bytes, by family:", fams(diff_same_type))
        print("  different type, by family:", fams(diff_type))


if __name__ == "__main__":
    main()
