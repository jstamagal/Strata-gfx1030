"""Tests for setup.py's opt-in HIP MMQ build (fork, RDNA2): --hip-prefill-mmq DIR builds the HIP engine with
-DSTRATA_PREFILL_MMQ=ON -DSTRATA_GGML_DIR=DIR in build-hip-mmq after the llama.cpp patches are applied (with git, for real);
without it the build is upstream's, byte for byte, in build-hip.  The choice is kept in BUILD.json for later rebuilds and
`off` drops it.  cmake and ROCm are stand-ins: no GPU, no compiler.

    python -m unittest tools.test_setup_hip_mmq
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402

PATCH = """\
--- a/ggml/src/ggml-cuda/common.cuh
+++ b/ggml/src/ggml-cuda/common.cuh
@@ -1 +1,2 @@
 // common
+// rdna2 patch
"""


class HipPrefillMmq(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.root, self.src, self.tree = t / "strata", t / "engine-src", t / "llama.cpp"
        self.root.mkdir()
        (self.src / "third_party" / "llama.cpp-patches").mkdir(parents=True)
        (self.src / "third_party" / "llama.cpp-patches" / "0001-rdna2.patch").write_text(PATCH)
        cuda = self.tree / "ggml" / "src" / "ggml-cuda"
        cuda.mkdir(parents=True)
        (cuda / "common.cuh").write_text("// common\n")
        self.builds = []
        self.out = io.StringIO()

        def cmake_build(src, bdir, target, defs, vcvars, bat):
            self.builds.append((Path(bdir).name, list(defs)))
            Path(bdir).mkdir(parents=True, exist_ok=True)
            (Path(bdir) / setup.EXE).write_bytes(b"engine")

        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.addCleanup(setup.set_hip_prefill_mmq, None)
        for p in [
            mock.patch.object(setup, "ROOT", self.root),
            mock.patch.object(setup, "engine_src", lambda: self.src),
            mock.patch.object(setup, "cmake_build", cmake_build),
            mock.patch.object(setup, "rocm_root", lambda archs: (self.root, [str(self.root / "lib")])),
            mock.patch.object(setup, "rocm_clang", lambda root: root / "bin" / "clang"),
            mock.patch.object(setup, "cpu_floor", lambda flags: ""),
            mock.patch.object(setup, "source_hash", lambda parts: "h"),
            mock.patch.object(setup, "source_version", lambda: "0.1.72"),
            mock.patch.object(setup, "stale_binary", lambda p: False),
            mock.patch.object(setup.acquisition, "require", lambda *a, **k: None),
            mock.patch.dict(os.environ, {"STRATA_GGML_DIR": str(self.tree)}),   # the old environment override: never read
            contextlib.redirect_stdout(self.out),
        ]:
            stack.enter_context(p)
        setup.set_hip_prefill_mmq(None)

    def tearDown(self):
        self.tmp.cleanup()

    def build(self):
        """The call engine_step and update_installed_engine make."""
        return setup.build_engine_hip({"arch": "gfx1030"}, setup.llama_override())

    def meta(self):
        return json.loads((self.root / "engine" / "BUILD.json").read_text())

    def test_the_default_build_is_upstreams(self):
        self.assertIsNone(setup.llama_override(), "STRATA_GGML_DIR in the environment does not opt in")
        self.build()
        (bdir, defs), = self.builds
        self.assertEqual(bdir, "build-hip")
        self.assertFalse([d for d in defs if "PREFILL_MMQ" in d or "GGML_DIR" in d], defs)
        self.assertNotIn("prefill_mmq_ggml", self.meta())
        self.assertNotIn("rdna2 patch", (self.tree / "ggml/src/ggml-cuda/common.cuh").read_text())

    @unittest.skipUnless(shutil.which("git"), "git applies the patches")
    def test_the_opt_in_patches_the_tree_and_builds_mmq_and_is_kept(self):
        setup.set_hip_prefill_mmq(str(self.tree))
        self.assertEqual(setup.llama_override(), self.tree.resolve())
        self.build()
        (bdir, defs), = self.builds
        self.assertEqual(bdir, "build-hip-mmq")
        self.assertIn("-DSTRATA_PREFILL_MMQ=ON", defs)
        self.assertIn(f"-DSTRATA_GGML_DIR={self.tree.resolve()}", defs)
        self.assertIn("// rdna2 patch", (self.tree / "ggml/src/ggml-cuda/common.cuh").read_text())
        self.assertEqual((self.tree / ".strata-patches").read_text().split(), ["0001-rdna2.patch"])
        self.assertEqual(self.meta()["prefill_mmq_ggml"], str(self.tree.resolve()))

        self.builds.clear()                              # the same choice, the same source: nothing to compile
        self.build()
        self.assertEqual(self.builds, [])

        setup.set_hip_prefill_mmq(None)                  # not asked again (a rebuild after a git pull): the MMQ build is kept
        with mock.patch.object(setup, "source_hash", lambda parts: "h2"):
            self.build()
        (bdir, defs), = self.builds
        self.assertEqual(bdir, "build-hip-mmq")
        self.assertIn(f"-DSTRATA_GGML_DIR={self.tree.resolve()}", defs)
        self.assertEqual((self.tree / "ggml/src/ggml-cuda/common.cuh").read_text().count("rdna2 patch"), 1, "applied once")

        self.builds.clear()                              # off: upstream's build again, and BUILD.json forgets the tree
        setup.set_hip_prefill_mmq("off")
        self.assertIsNone(setup.llama_override())
        with mock.patch.object(setup, "source_hash", lambda parts: "h2"):
            self.build()
        (bdir, defs), = self.builds
        self.assertEqual(bdir, "build-hip")
        self.assertFalse([d for d in defs if "PREFILL_MMQ" in d or "GGML_DIR" in d], defs)
        self.assertNotIn("prefill_mmq_ggml", self.meta())

    def test_a_folder_that_is_no_llama_cpp_checkout_is_refused(self):
        with self.assertRaises(SystemExit):
            setup.set_hip_prefill_mmq(str(self.root))
        self.assertIsNone(setup.llama_override())

    def test_the_flag_is_on_the_command_line(self):
        r = subprocess.run([sys.executable, str(ROOT / "setup.py"), "--help"], capture_output=True, text=True,
                           env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--hip-prefill-mmq DIR|off", r.stdout)


if __name__ == "__main__":
    unittest.main()
