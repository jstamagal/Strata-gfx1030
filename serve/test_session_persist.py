"""Disk L2 port: CPU state-machine, FIFO ownership and fresh-process persistence tests.

These tests are not evidence of HIP continuation parity. The queued replay performs
that check on the real model; it is deliberately not launched by the porting agent.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, EngineDied, MockEngine, Service, SessionRefused, StrataEngine
from serve.session_persist import INDEX_NAME, SnapshotIndex, ids_digest

ROOT = Path(__file__).resolve().parents[1]


class PersistEngine(MockEngine):
    """Serial CPU stand-in. The reply hashes the actual recovered prompt state.

    Save files contain their own tokens/checksum, not a map that survives in the
    test process. Reused state must agree with a cold recurrence before decoding.
    """
    def __init__(self, tok):
        super().__init__(tok, "", max_context=262144)
        self.live, self.checkpoint, self.ram, self.calls = [], [], [], []
        self.header_tokens = 1  # the real engine never reuses the final prompt token
        self.info, self.last = {}, None
        self.refuse_restore = False
        self.save_entered = self.save_release = None

    def cached_prefix(self, ids, steering=False):
        return max([0] + [len(p) for p in [self.live, self.checkpoint] + self.ram
                          if len(p) < len(ids) and ids[:len(p)] == p])

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append(("gen", list(ids)))
        reused = self.cached_prefix(ids)
        restored = self.live[:reused] if self.live[:reused] == ids[:reused] else ids[:reused]
        full = restored + ids[reused:]
        assert full == ids
        text = "</think>\n" + ids_digest(full)[:24]
        self.scripts = [self.tok.encode(text, parse_special=True) + self.tok.encode("<|im_end|>", parse_special=True)]
        self.script = self.scripts[0]
        self.live = list(ids)
        self.checkpoint = list(ids[:-self.header_tokens])
        emitted = []
        try:
            for t in super().generate(ids, max_new, sampling, cancel, embeddings):
                emitted.append(t)
                yield t
        finally:
            self.live = list(ids) + emitted
            self.last = {"prompt_tokens": len(ids), "reused": reused, "prompt_read": len(ids) - reused,
                         "generated": len(self.script), "prompt_ms": 1.0, "decode_ms": 1.0, "finish": "stop"}

    def session_file(self, action, path):
        self.calls.append((action, path))
        if action == "restore":
            if self.refuse_restore:
                raise SessionRefused("invalid", "injected refusal")
            blob = json.loads(Path(path).read_text())
            if blob["digest"] != ids_digest(blob["ids"]):
                raise SessionRefused("invalid", "damaged state")
            self.live, self.checkpoint = blob["ids"], blob["checkpoint"]
        else:
            if self.save_entered:
                self.save_entered.set()
                assert self.save_release.wait(10)
            Path(path).write_text(json.dumps({"ids": self.live, "checkpoint": self.checkpoint,
                                             "digest": ids_digest(self.live)}))
        return {"tokens": len(self.live), "bytes": Path(path).stat().st_size, "ms": 0.1}


def service(directory=None):
    tok = ByteTokenizer()
    svc = Service(PersistEngine(tok), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
    if directory:
        svc.slot_save_path = directory
        svc.enable_session_autosave({})
    return svc


def run(svc, ids, cancel=None, sampling=None):
    events = list(svc.run(ids, True, None, 128, sampling or {}, cancel or threading.Event()))
    return "".join(x.text or "" for kind, x in events if kind == "event" and x.kind == "content")


class Autosave(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.svc = service(self.tmp.name)
        self.ids = list(range(1, 400))

    def test_opt_in_only_and_text_identity(self):
        cold = service()
        want = run(cold, self.ids + [1234])
        self.assertFalse([x for x in cold.engine.calls if x[0] == "save"])
        run(self.svc, self.ids)
        # Normal live RAM hit: no restore. The whole continuation is identical.
        self.assertEqual(run(self.svc, self.ids + [1234]), want)
        self.assertFalse([x for x in self.svc.engine.calls if x[0] == "restore"])
        self.assertEqual(self.svc.engine.last["prompt_read"], 2)

    def test_ram_eviction_restore_identity(self):
        run(self.svc, self.ids)
        run(self.svc, [9999, 8888])
        self.svc.engine.ram.clear()
        tail = self.ids + [1234, 321]
        self.assertEqual(run(self.svc, tail), run(service(), tail))
        self.assertEqual(self.svc.engine.last["prompt_read"], 3)
        self.assertEqual(len([x for x in self.svc.engine.calls if x[0] == "restore"]), 1)

    def test_rewritten_generation_header_matches_checkpoint_not_full_prompt(self):
        engine = self.svc.engine
        engine.header_tokens = 5
        run(self.svc, self.ids)
        self.assertEqual(self.svc.snapshots.snapshots[0]["len"], len(self.ids) - 5)
        run(self.svc, [9999])
        rewritten = self.ids[:-5] + [9991, 9992, 9993, 9994, 9995, 9996]
        self.assertEqual(run(self.svc, rewritten), run(service(), rewritten))
        self.assertEqual(engine.last["prompt_read"], 6)
        self.assertEqual(sum(c[0] == "restore" for c in engine.calls), 1)

    def test_ram_parked_hit_beats_disk_and_lru_is_touched(self):
        run(self.svc, self.ids)
        run(self.svc, [9999])
        self.svc.engine.ram.append(self.ids)
        hit = self.svc.snapshots.match(self.ids + [1])
        before = hit["at"]
        run(self.svc, self.ids + [1])
        self.assertGreater(hit["at"], before)
        self.assertFalse([x for x in self.svc.engine.calls if x[0] == "restore"])

    def test_restart_round_trip_in_fresh_python_process(self):
        run(self.svc, self.ids)
        # Fresh interpreter, new Service, new engine: the only handover is the disk.
        code = """import json,sys; sys.path.insert(0,sys.argv[1]); from serve.test_session_persist import service,run
s=service(sys.argv[2]); ids=list(range(1,400))+[1234]; text=run(s,ids)
print('RESULT '+json.dumps({'text':text,'read':s.engine.last['prompt_read'],'restored':sum(c[0]=='restore' for c in s.engine.calls)}))
"""
        p = subprocess.run([sys.executable, "-I", "-c", code, str(ROOT), self.tmp.name],
                           text=True, capture_output=True, check=True, timeout=30)
        got = json.loads(next(x[7:] for x in p.stdout.splitlines() if x.startswith("RESULT ")))
        self.assertEqual(got, {"text": run(service(), self.ids + [1234]), "read": 2, "restored": 1})

    def test_equal_prompt_and_unrelated_prompt(self):
        run(self.svc, self.ids)
        run(self.svc, [9999])
        run(self.svc, self.ids)
        self.assertEqual(self.svc.engine.last["prompt_read"], 1)
        restores = sum(x[0] == "restore" for x in self.svc.engine.calls)
        run(self.svc, [12345])
        self.assertEqual(sum(x[0] == "restore" for x in self.svc.engine.calls), restores)

    def test_refused_file_falls_back_without_changing_text(self):
        run(self.svc, self.ids)
        run(self.svc, [9999])
        self.svc.engine.refuse_restore = True
        tail = self.ids + [1234]
        self.assertEqual(run(self.svc, tail), run(service(), tail))
        self.assertEqual(self.svc.engine.last["prompt_read"], len(tail))

    def test_save_and_gen_cannot_interleave_same_length_requests(self):
        engine = self.svc.engine
        engine.save_entered, engine.save_release = threading.Event(), threading.Event()
        outputs, errors = {}, []
        def worker(name, ids):
            try:
                outputs[name] = run(self.svc, ids)
            except BaseException as e:
                errors.append(e)
        a = threading.Thread(target=worker, args=("a", self.ids))
        b = threading.Thread(target=worker, args=("b", [9876] * len(self.ids)))
        a.start()
        self.assertTrue(engine.save_entered.wait(10))
        b.start()
        self.assertFalse(self.svc.fifo.acquire(blocking=False), "SAVE released the FIFO")
        self.assertEqual([x[0] for x in engine.calls], ["gen", "save"])
        engine.save_release.set()
        a.join(10); b.join(10)
        self.assertFalse(a.is_alive() or b.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(outputs["a"], run(service(), self.ids))
        self.assertEqual(outputs["b"], run(service(), [9876] * len(self.ids)))
        for row in self.svc.snapshots.snapshots:
            blob = json.loads((self.svc.snapshots.dir / row["file"]).read_text())
            self.assertEqual(row["digest"], ids_digest(blob["ids"][:row["len"]]))

    def test_cancel_and_checkpoint_false_do_not_save(self):
        event = threading.Event(); event.set()
        run(self.svc, self.ids, event)
        run(self.svc, self.ids, sampling={"strata_checkpoint": False})
        self.assertEqual(self.svc.snapshots.snapshots, [])

    def test_images_are_not_saved_under_a_text_only_key(self):
        image = Path(self.tmp.name) / "fake-embedding.bin"
        image.write_bytes(b"fake CPU fixture")
        self.svc.embeddings.path = str(image)
        self.svc.embeddings.keys = [(0, 123)]
        run(self.svc, self.ids)
        self.assertFalse([c for c in self.svc.engine.calls if c[0] == "save"])

    def test_failed_index_write_does_not_change_reply_or_leave_an_unindexed_file(self):
        def fail():
            raise OSError("injected index failure")
        self.svc.snapshots.save = fail
        self.assertEqual(run(self.svc, self.ids), run(service(), self.ids))
        self.assertEqual(list(self.svc.snapshots.dir.glob("auto-*.bin")), [])

    def test_split_cli_is_refused_before_any_engine_constructor(self):
        from unittest.mock import patch
        from serve.server import main
        cfg = Path(self.tmp.name) / "split.json"
        cfg.write_text(json.dumps({"layer_split": "25", "args": []}))
        with patch("serve.server.StrataEngine") as engine, self.assertRaises(SystemExit) as caught:
            main(["--engine", "strata", "--config", str(cfg), "--session-autosave"])
        self.assertEqual(caught.exception.code, 2)
        engine.assert_not_called()

    def test_parallel_split_and_bad_caps_are_refused(self):
        for cfg in ({"parallel": 2}, {"layer_split": "25"}, {"replicas": 2}, {"split_serve": {"x": 1}},
                    *({"session_persist_max_gb": x} for x in (0, -1, True, "8", float("nan"), float("inf")))):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                self.svc.enable_session_autosave(cfg)


class Index(unittest.TestCase):
    def test_cap_longest_reload_lru_and_oversize(self):
        with tempfile.TemporaryDirectory() as d:
            idx = SnapshotIndex(d, max_bytes=100)
            for ids in ([1], [1, 2]):
                name = idx.filename(ids); (Path(d) / name).write_bytes(b"x" * 40)
                idx.add(ids, name, 40)
            first = idx.match([1, 9]); idx.touch(first)
            name = idx.filename([4]); (Path(d) / name).write_bytes(b"x" * 40)
            idx.add([4], name, 40); idx.save()
            back = SnapshotIndex(d, max_bytes=100)
            self.assertEqual(back.match([1, 2, 3])["len"], 1)  # older [1,2] was LRU, not [1]
            name = back.filename([7]); (Path(d) / name).write_bytes(b"x" * 101)
            back.add([7], name, 101)
            self.assertLessEqual(sum(s["bytes"] for s in back.snapshots), 100)
            self.assertFalse((Path(d) / name).exists())
            self.assertIsNotNone(back.match([1, 9]), "oversize write evicted useful older snapshots")

    def test_untrusted_index_paths_types_links_and_namespace(self):
        with tempfile.TemporaryDirectory() as d:
            idx = SnapshotIndex(d, namespace="a")
            name = idx.filename([1]); (Path(d) / name).write_bytes(b"x")
            idx.add([1], name, 1); idx.save()
            data = json.loads((Path(d) / INDEX_NAME).read_text())
            row = data["snapshots"][0]
            self.assertEqual(SnapshotIndex(d, namespace="b").snapshots, [])
            for bad in ({**row, "file": "../outside.bin"}, {**row, "len": "no"}, {**row, "at": []},
                        {**row, "bytes": 123}, {**row, "digest": "wrong"}):
                (Path(d) / INDEX_NAME).write_text(json.dumps({"namespace": "a", "snapshots": [bad]}))
                self.assertEqual(SnapshotIndex(d, namespace="a").snapshots, [])
            (Path(d) / name).rename(Path(d) / "target")
            (Path(d) / name).symlink_to(Path(d) / "target")
            (Path(d) / INDEX_NAME).write_text(json.dumps(data))
            self.assertEqual(SnapshotIndex(d, namespace="a").snapshots, [])
            self.assertTrue((Path(d) / "target").is_file())


class Probe(unittest.TestCase):
    def test_protocol_read_and_fail_closed(self):
        e = StrataEngine.__new__(StrataEngine)
        e.proc = type("Proc", (), {"stdin": io.StringIO()})()
        e.lines, e.silence_s = queue.Queue(), 1
        e.lines.put("CACHED 2\n")
        self.assertEqual(e.cached_prefix([1, 2, 3], True), 2)
        self.assertEqual(e.proc.stdin.getvalue(), "CACHED 1 1,2,3\n")
        e._silent = lambda note: EngineDied(note)
        e.lines.put("CACHED 4\n")
        with self.assertRaises(EngineDied):
            e.cached_prefix([1, 2, 3])


if __name__ == "__main__":
    unittest.main()
