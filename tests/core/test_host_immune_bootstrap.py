#!/usr/bin/env python3
"""CPU-only regression for the pre-runtime policy re-exec; never links HIP."""
import argparse
import os
from pathlib import Path
import subprocess

p = argparse.ArgumentParser()
p.add_argument("--build-dir", type=Path, required=True)
a = p.parse_args()
a.build_dir.mkdir(parents=True, exist_ok=True)
root = Path(__file__).resolve().parents[2]
source = a.build_dir / "host_policy_probe.cpp"
exe = a.build_dir / "host_policy_probe"
source.write_text(r'''
#include "strata/platform/host_immune.hpp"
#include <cstdio>
#include <string>
// Simulate a runtime/DSO caching policy before main. The final image must
// have seen the right values in this constructor, not only after setenv.
const std::string early_svm = std::getenv("HSA_USE_SVM") ? std::getenv("HSA_USE_SVM") : "unset";
const std::string early_pin = std::getenv("GPU_PINNED_MIN_XFER_SIZE") ? std::getenv("GPU_PINNED_MIN_XFER_SIZE") : "unset";
int main(int argc, char** argv) {
    if (!strata::platform::host_immune_bootstrap(argv)) return 2;
    std::printf("pid=%ld\n", (long)getpid());
    std::printf("early_svm=%s\nearly_pin=%s\n", early_svm.c_str(), early_pin.c_str());
    for (const char* k : {"HSA_USE_SVM", "HSA_USERPTR_FOR_PAGED_MEM",
                          "HSA_SVM_FOR_PAGED_MEM", "GPU_PINNED_MIN_XFER_SIZE"}) {
        const char* v = std::getenv(k);
        std::printf("%s=%s\n", k, v ? v : "unset");
    }
    for (int i = 1; i < argc; ++i) std::printf("arg=%s\n", argv[i]);
}
''')
# Explicitly a normal C++ compiler: this test has no HIP includes, runtime,
# device discovery or device code. STRATA_USE_HIP only selects the policy code.
subprocess.run(["nice", "-n", "19", "ionice", "-c3", "c++", "-std=c++20", "-DSTRATA_USE_HIP=1", "-include", "initializer_list",
                "-I", str(root / "include"), str(source), "-o", str(exe)], check=True)
keys = ("HSA_USE_SVM", "HSA_USERPTR_FOR_PAGED_MEM", "HSA_SVM_FOR_PAGED_MEM",
        "GPU_PINNED_MIN_XFER_SIZE")
threshold = str(((1 << 64) - 1) >> 20)
for name, immune, initial, restart in (
    ("unset", "1", {}, True),
    ("hostile", "1", dict.fromkeys(keys, "1"), True),
    ("configured", "1", dict(zip(keys, ("0", "0", "0", threshold))), False),
    ("off", "0", dict.fromkeys(keys, "1"), False),
):
    env = {k: v for k, v in os.environ.items() if k not in keys}
    env.update(initial)
    env["STRATA_HOST_IMMUNE"] = immune
    proc = subprocess.Popen([str(exe), "argument with spaces", "--serve"], env=env,
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = proc.communicate(timeout=10)
    assert proc.returncode == 0, (name, out, err)
    assert f"pid={proc.pid}\n" in out, (name, out)
    assert out.endswith("arg=argument with spaces\narg=--serve\n"), (name, out)
    assert err.count("re-exec with GTT policy") == int(restart), (name, err)
    expected = ("0", "0", "0", threshold) if immune == "1" else ("1",) * 4
    for k, value in zip(keys, expected):
        assert f"{k}={value}\n" in out, (name, out)
    assert f"early_svm={expected[0]}\n" in out, (name, out)
    assert f"early_pin={expected[3]}\n" in out, (name, out)
    print(f"PASS {name}: constructor policy, same PID, arguments, bounded re-exec")
