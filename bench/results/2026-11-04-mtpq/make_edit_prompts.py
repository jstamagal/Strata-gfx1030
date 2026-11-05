"""a wider edit set (24 cases) for drafter decisions: the instruction types of strata-ab/edit-prompts.json (rename
functions, JSON config edits, add docstrings) plus Rust renames and Rust doc comments, on files from llama.cpp and forgecode only (no Strata
files: disjoint from the engine's 3 edit cases, the agent sets and the corpus capture).  Prompt lengths ~3.8-7.3K chars
like edit-prompts.json (4.6-7.0K); max_tokens comes from agab2.sh (1200).  Deterministic (seeded).
usage: make_edit_prompts.py OUT.json"""
import ast, json, random, re, sys
from collections import Counter
from pathlib import Path
R = Path.home() / "Repos"
rng = random.Random(20261104)
SKIP = ("test", "vendor", "node_modules", "third_party", "/build", "target/")
def files(root, ext, lo, hi):
    out = []
    for p in sorted(root.rglob("*" + ext)):
        s = str(p)
        if any(k in s for k in SKIP) or not p.is_file():
            continue
        try:
            n = p.stat().st_size
        except OSError:
            continue
        if lo <= n <= hi:
            out.append(p)
    rng.shuffle(out)
    return out
def case(cid, src_path, text):
    return {"id": cid, "src": str(src_path.relative_to(R)), "messages": [{"role": "user", "content": text}]}
cases, perdir = [], Counter()
# python: renames (9, at most 3 per directory), then docstrings (6, other files, at most 2 per directory)
n_ren = n_doc = 0
pys = []
for p in files(R / "llama.cpp-ggml-org", ".py", 3300, 7000):
    src = p.read_text(errors="replace")
    try:
        t = ast.parse(src)
    except SyntaxError:
        continue
    defs = [n for n in ast.walk(t) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    names = sorted({n.name for n in defs if not n.name.startswith("__")})
    pys.append((p, src, [nm for nm in names if len(re.findall(r"\b%s\(" % re.escape(nm), src)) >= 2],
                [n for n in defs if ast.get_docstring(n) is None]))
used, docdir = set(), Counter()
for p, src, called, nodoc in pys:
    if n_ren < 9 and perdir[p.parent] < 3 and len(called) >= 2:
        a, b = rng.sample(called, 2)
        cases.append(case(f"wedit_py_rename_{n_ren}", p,
            f"Here is a Python file. Rename the function `{a}` to `{a}_v2` and `{b}` to `{b}_impl` everywhere (definitions and "
            f"call sites), and change nothing else. Output the complete updated file in one ```python block, no commentary.\n\n```python\n{src}\n```"))
        n_ren += 1; perdir[p.parent] += 1; used.add(p)
for p, src, called, nodoc in pys:
    if n_doc < 6 and p not in used and docdir[p.parent] < 2 and len(nodoc) >= 3:
        cases.append(case(f"wedit_py_docstrings_{n_doc}", p,
            "Add a one-line docstring to every function in this file that lacks one, keeping all existing code byte-for-byte. "
            f"Output the complete file in one ```python block, no commentary.\n\n```python\n{src}\n```"))
        n_doc += 1; docdir[p.parent] += 1
# rust renames (5), at most 2 files per directory
n_rs = 0
for p in files(R / "forgecode", ".rs", 3500, 7000):
    if perdir[p.parent] >= 2:
        continue
    src = p.read_text(errors="replace")
    fns = sorted({m for m in re.findall(r"\bfn\s+([a-z_][a-z0-9_]*)", src)
                  if len(re.findall(r"\b%s\b" % m, src)) >= 2 and m not in ("main", "new", "default", "fmt", "from", "into", "deserialize", "serialize", "drop", "clone", "eq", "hash")})
    if len(fns) >= 2:
        a, b = rng.sample(fns, 2)
        cases.append(case(f"wedit_rs_rename_{n_rs}", p,
            f"Here is a Rust file. Rename the function `{a}` to `{a}_v2` and `{b}` to `{b}_impl` everywhere (definitions and "
            f"call sites), and change nothing else. Output the complete updated file in one ```rust block, no commentary.\n\n```rust\n{src}\n```"))
        n_rs += 1; perdir[p.parent] += 1
    if n_rs >= 5:
        break
# rust doc comments: fill the docstring type to 6 cases (python files with 3+ undocumented functions run out)
n_rd = 0
for p in files(R / "forgecode", ".rs", 3300, 7000):
    if n_doc + n_rd >= 6:
        break
    if perdir[p.parent] >= 2 or any(c["src"] == str(p.relative_to(R)) for c in cases):
        continue
    src = p.read_text(errors="replace")
    lines = src.splitlines()
    undoc = sum(1 for i, l in enumerate(lines) if re.match(r"\s*(pub(\([a-z]+\))?\s+)?(async\s+)?fn\s", l)
                and not (i and lines[i - 1].strip().startswith(("///", "#["))))
    if undoc >= 3:
        cases.append(case(f"wedit_rs_doccomments_{n_rd}", p,
            "Add a one-line `///` doc comment above every function in this Rust file that lacks one, keeping all existing code "
            f"byte-for-byte. Output the complete file in one ```rust block, no commentary.\n\n```rust\n{src}\n```"))
        n_rd += 1; perdir[p.parent] += 1
# JSON configs (every mid-size JSON in the two repos: 4): set one nested scalar, remove another, add a key after the first
def leaves(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, path + (k,))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, path + (i,))
    else:
        yield path, x
def where(d, path):
    parts, x = [], d
    for k in path[:-1]:
        if isinstance(k, int):
            e = x[k]
            tag = next((t for t in ("name", "id", "model", "label") if isinstance(e, dict) and isinstance(e.get(t), str)), None)
            parts.append(f'the entry whose "{tag}" is "{e[tag]}"' if tag else f"entry {k + 1}")
        else:
            parts.append(f'"{k}"')
        x = x[k]
    return ("in " + " -> ".join(parts) + ", ") if parts else ""
n_js = 0
for p in sorted(files(R / "forgecode", ".json", 2000, 8000) + files(R / "llama.cpp-ggml-org", ".json", 2000, 8000)):
    text = p.read_text()
    try:
        d = json.loads(text)
    except Exception:
        continue
    ls = [(pa, v) for pa, v in leaves(d) if pa and isinstance(pa[-1], str) and pa[-1] not in ("name", "id")]
    if len(ls) < 2:
        continue
    (pa, va), (pb, vb) = rng.sample(ls, 2)
    new = (not va) if isinstance(va, bool) else (va + 1) if isinstance(va, (int, float)) else "changed"
    cases.append(case(f"wedit_json_config_{n_js}", p,
        f"Here is a JSON config file. Make exactly these changes: {where(d, pa)}set \"{pa[-1]}\" to {json.dumps(new)}; "
        f"{where(d, pb)}remove the key \"{pb[-1]}\"; and add \"edited_by\": \"agent\" right after \"{pa[-1]}\" in the same "
        f"object. Output the complete updated JSON in one ```json block, no commentary.\n\n```json\n{text}\n```"))
    n_js += 1
json.dump({"cases": cases}, open(sys.argv[1], "w"), indent=1)
L = [len(c["messages"][0]["content"]) for c in cases]
print(len(cases), "cases, prompt chars", min(L), "-", max(L), "mean", sum(L) // len(L))
for c in cases:
    print(f"  {c['id']:22s} {len(c['messages'][0]['content']):5d}  {c['src']}  ::  {c['messages'][0]['content'][:150].splitlines()[0]}")
