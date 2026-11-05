#!/usr/bin/env python3
"""CPU-only synthetic fixtures for window reporting. No loads or pressure run."""
import argparse
import ast
import json
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument("--build-dir", type=Path, required=True)
a = p.parse_args()
root = Path(__file__).resolve().parents[2]
window = root / "tools/hip/kfd/90-windowsvmfix.sh"
subprocess.run(["bash", "-n", str(window)], check=True)
body = window.read_text().split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
ast.parse(body)
a.build_dir.mkdir(parents=True, exist_ok=True)
driver = a.build_dir / "synthetic-report-driver.py"
driver.write_text(body)
prompts = a.build_dir / "synthetic-prompts.json"
prompts.write_text(json.dumps({"cases": [{"id": "synthetic"}]}))

for scenario, expected in (("no-reproduction", 2), ("main-fault", 0),
                           ("text-mismatch", 1), ("fix-fault", 1),
                           ("no-pressure-evidence", 2), ("observer-died", 2),
                           ("speed-regression", 1), ("http-only-failure", 2)):
    base = a.build_dir / scenario
    base.mkdir(exist_ok=True)
    for arm in ("m", "f"):
        for pressure in ("nop", "pressure"):
            for work in ("agent", "edit"):
                for rep in (1, 2):
                    d = base / f"svm_{arm}_{pressure}_{work}_{rep}"
                    d.mkdir(exist_ok=True)
                    is_main_pressure = arm == "m" and pressure == "pressure"
                    reproduced = scenario not in ("no-reproduction", "http-only-failure")
                    fault = (is_main_pressure and reproduced) or (scenario == "fix-fault" and arm == "f")
                    (d / "engine.log").write_text("SYNTHETIC CPU FIXTURE ONLY\n" +
                        ("HSA_STATUS_ERROR_MEMORY_FAULT\n" if fault else ""))
                    (d / "kernel.delta.log").write_text("")
                    status = {"harness": 0, "observer": 0, "journal": 0}
                    if scenario == "observer-died" and is_main_pressure:
                        status["observer"] = 137
                    if scenario == "http-only-failure" and is_main_pressure:
                        status["harness"] = 1
                    (d / "status.json").write_text(json.dumps(status))
                    endpoint = 0 if scenario == "no-pressure-evidence" else 10
                    host = [
                        {"event": "ready", "target_bytes": 100, "pids": []},
                        {"event": "sample", "allocated": 100, "mem": {"MemAvailable": 5 << 30},
                         "vm": {"pswpout": 0, "pgscan_kswapd": 0}},
                        {"event": "sample", "allocated": 100, "mem": {"MemAvailable": 5 << 30},
                         "vm": {"pswpout": endpoint, "pgscan_kswapd": endpoint}},
                    ]
                    (d / "host-pressure.jsonl").write_text("\n".join(map(json.dumps, host)) + "\n")
                    text = "SYNTHETIC response"
                    if scenario == "text-mismatch" and arm == "f":
                        text += " different"
                    rate = 95 if scenario == "speed-regression" and arm == "f" else 100
                    response = {"choices": [{"message": {"content": text}}],
                                "timings": {"predicted_n": 100, "predicted_per_second": rate}}
                    if scenario == "http-only-failure" and is_main_pressure:
                        response = {"error": "SYNTHETIC HTTP failure"}
                    (d / "out_synthetic.json").write_text(json.dumps(response))
    result = subprocess.run([sys.executable, "-I", str(driver), "report", str(base), str(prompts), str(prompts)],
                            text=True, capture_output=True)
    (base / "synthetic-report.out").write_text(result.stdout + result.stderr)
    assert result.returncode == expected, (scenario, result.returncode, result.stdout, result.stderr)
    summary = json.loads((base / "svm_summary.json").read_text())
    if scenario == "main-fault":
        assert summary["verdict"].startswith("PASS")
    print(f"PASS {scenario}: expected verdict exit {expected}")
print("Only synthetic report fixtures ran; no server, GPU or memory-pressure worker was started.")
