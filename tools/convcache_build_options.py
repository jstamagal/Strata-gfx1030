"""Replay and compare the main build's engine options without modifying that build."""
import re
import sys


def options(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        m = re.fullmatch(r"([^:#]+):([^=]+)=(.*)", line.rstrip("\n"))
        if not m or m[2] in ("INTERNAL", "STATIC"):
            continue
        key, kind, value = m.groups()
        if (key.startswith("STRATA_") or key in ("CMAKE_BUILD_TYPE", "CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER",
                "CMAKE_HIP_COMPILER", "CMAKE_HIP_ARCHITECTURES", "CMAKE_HIP_COMPILER_ROCM_ROOT",
                "CMAKE_PREFIX_PATH", "GPU_TARGETS") or re.fullmatch(r"CMAKE_(C|CXX|HIP)_FLAGS(_.*)?", key)):
            out[key] = (kind, value)
    return out


def main():
    action, *paths = sys.argv[1:]
    source = options(paths[0])
    if action == "export":
        for key, (kind, value) in sorted(source.items()):
            print(f"-D{key}:{kind}={value}")
    elif action == "check":
        target = options(paths[1])
        diffs = [f"{k}: main={source.get(k)!r}, convcache={target.get(k)!r}"
                 for k in sorted(source.keys() | target.keys()) if source.get(k) != target.get(k)]
        if diffs:
            print("GATE FAIL: compiler/architecture/flags/STRATA option drift", *diffs, sep="\n")
            return 90
        print("main/convcache compiler, architecture, flags and STRATA options match")
    else:
        raise ValueError(action)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
