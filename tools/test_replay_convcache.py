"""CPU-only validation of the queued replay's corpus, SSE accounting and gates."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import replay_convcache as replay
from serve.server import serve
from serve.test_session_persist import service


class Replay(unittest.TestCase):
    def test_sse_reads_real_timing_fields_not_estimates(self):
        svc = service()
        http = serve(svc, host="127.0.0.1", port=0)
        try:
            body = replay.request([{"role": "user", "content": "Review this patch."}], "m")
            body["max_tokens"] = 128
            got = replay.post(f"http://127.0.0.1:{http.server_address[1]}", body)
            self.assertIsNotNone(got["ttft_s"])
            self.assertGreater(got["wall_s"], got["ttft_s"])
            self.assertEqual(got["tokens_read"], svc.engine.last["prompt_read"])
            self.assertEqual(got["tokens_reused"], 0)
            self.assertTrue(got["text"])
        finally:
            http.shutdown(); http.server_close()

    def test_equal_budget_and_only_selected_policy_changes(self):
        source = {"args": ["--prefill", "4096"], "exe": "/main/strata", "env": {}, "layer_split": "25"}
        frozen = copy.deepcopy(source)
        for arm in ("current", "off", "spread", "uniform", "disk"):
            cfg = replay.arm_config(source, arm, Path("/some/isolated/arm"))
            args = cfg["args"]
            self.assertEqual(args[args.index("--prompt-cache") + 1], "6")
            self.assertEqual(args[args.index("--prompt-cache-every") + 1], "16384")
            self.assertEqual("--prompt-cache-spread" in args, arm == "spread")
            self.assertEqual("--prompt-cache-uniform" in args, arm in ("uniform", "disk"))
            self.assertEqual(cfg["session_autosave"], arm == "disk")
            if arm in ("uniform", "disk"):
                self.assertEqual(args[args.index("--prompt-cache-recent") + 1], "1")
        self.assertEqual(source, frozen)
        self.assertIn("multi-stage", replay.disk_problem(source))
        self.assertIsNone(replay.disk_problem({"args": []}))

    def test_run_without_queue_opt_in_refuses_before_loading_config(self):
        import os
        env = dict(os.environ); env.pop("CONVCACHE_RUN_GPU", None)
        p = subprocess.run([sys.executable, "-I", str(ROOT / "tools/replay_convcache.py"), "run",
                            "--config", "/nonexistent/config", "--corpus", "/nonexistent/corpus",
                            "--out", "/nonexistent/output"], env=env, capture_output=True, text=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("queue/operator only", p.stderr)

    def test_replays_flags_and_detects_drift(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "a", Path(d) / "b"
            a.write_text("STRATA_ENABLE_HIP:BOOL=ON\nCMAKE_CXX_FLAGS:STRING=-fno-fast-math\nCMAKE_HIP_ARCHITECTURES:STRING=gfx1030\n")
            b.write_text(a.read_text())
            cmd = [sys.executable, "-I", str(ROOT / "tools/convcache_build_options.py")]
            self.assertEqual(subprocess.run(cmd + ["check", str(a), str(b)], capture_output=True).returncode, 0)
            b.write_text(a.read_text().replace("gfx1030", "gfx1100"))
            self.assertEqual(subprocess.run(cmd + ["check", str(a), str(b)], capture_output=True).returncode, 90)
            flags = subprocess.check_output(cmd + ["export", str(a)], text=True)
            self.assertIn("-DCMAKE_CXX_FLAGS:STRING=-fno-fast-math", flags)

    def test_corpus_shape_uses_recorded_real_tokenizer_counts(self):
        # --prepare-only produced this without loading an engine. Do not require it in a clean checkout.
        p = ROOT / "scratch/convcache-corpus.json"
        if not p.exists():
            self.skipTest("prepare-only corpus not generated")
        corpus = json.loads(p.read_text())
        for scenario in corpus["scenarios"]:
            grows = [r for r in scenario["rows"] if r["label"].startswith("grow-")]
            self.assertGreater(len(grows), 6)
            self.assertLessEqual(abs(grows[-1]["prompt_tokens_offline"] - scenario["context"]), 1)
            # 75% is the nearer-edit control; at 32K it can still be in the latest six.
            old_branches = [r for r in scenario["rows"] if r["label"] in ("branch-0.5", "branch-0.25")]
            self.assertEqual(len(old_branches), 2)
            for row in old_branches:
                self.assertLess(row["common_prefix_previous"], grows[-6]["prompt_tokens_offline"])
            self.assertEqual(scenario["rows"][-1]["label"], "after-server-restart")
            self.assertTrue(any(r["label"] == "after-ram-eviction" for r in scenario["rows"]))


if __name__ == "__main__":
    unittest.main()
