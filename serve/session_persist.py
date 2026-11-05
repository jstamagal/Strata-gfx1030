"""Opt-in disk L2 for serial, text conversations (#5211).

One dedicated directory per server/model configuration. The engine still validates its
model/config identity and the complete session file before touching device state. The
Service holds its FIFO across match/probe/restore/GEN/save; there is no shared pending
request. An indexed key is the reusable checkpoint prefix, not a generation header.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import struct
import time
import uuid
from pathlib import Path

INDEX_NAME = "index.json"
AUTO_NAME = re.compile(r"auto-[0-9a-f]{64}-[0-9a-f]{32}\.bin\Z")


def ids_digest(ids) -> str:
    return hashlib.sha256(struct.pack(f"<{len(ids)}q", *ids)).hexdigest()


def geometry_problem(cfg, args=()) -> str | None:
    flags = list(cfg.get("args") or []) + list(args)
    if (cfg.get("parallel") or cfg.get("replicas") or cfg.get("split_serve") or cfg.get("layer_split")
            or any(x in flags for x in ("--layer-split", "--peer-device", "--batch"))):
        return ("session format v1 supports serial single-device serving only; the live layer-split path "
                "needs a multi-stage session-file format and transactional restore")
    return None


class SnapshotIndex:
    """FIFO-owned index. Only generated names in this directory can be read/evicted.

    Unique snapshot names keep the old indexed file intact if SAVE fails. A single
    snapshot larger than the cap is not retained; the cap is not a soft suggestion.
    """

    def __init__(self, directory: str, max_bytes: int = 8 << 30, namespace: str = ""):
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError("session persistence cap must be positive bytes")
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.max_bytes, self.namespace = max_bytes, namespace
        self.snapshots: list[dict] = []
        try:
            data = json.loads((self.dir / INDEX_NAME).read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("namespace") == namespace:
                rows = data.get("snapshots")
                if isinstance(rows, list):
                    self.snapshots = [s for s in rows if self._valid(s)]
        except (OSError, ValueError):
            pass
        self.trim()

    def _valid(self, s) -> bool:
        if not isinstance(s, dict) or not isinstance(s.get("file"), str) or not AUTO_NAME.fullmatch(s["file"]):
            return False
        if not isinstance(s.get("digest"), str) or s["file"].split("-")[1] != s["digest"]:
            return False
        if any(type(s.get(k)) is not int or s[k] <= 0 for k in ("len", "bytes", "at")):
            return False
        if type(s.get("resume")) is not int or not 0 <= s["resume"] <= s["len"]:
            return False
        try:
            st = (self.dir / s["file"]).lstat()
            return stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size == s["bytes"]
        except OSError:
            return False

    def match(self, ids) -> dict | None:
        digests = {}
        for s in sorted(self.snapshots, key=lambda s: s["len"], reverse=True):
            n = s["len"]
            if 0 < n < len(ids):
                if n not in digests:
                    digests[n] = ids_digest(ids[:n])
                if s["digest"] == digests[n] and self._valid(s):
                    return s
        return None

    def filename(self, ids) -> str:
        return f"auto-{ids_digest(ids)}-{uuid.uuid4().hex}.bin"

    def discard(self, s) -> None:
        self.snapshots = [x for x in self.snapshots if x["file"] != s["file"]]
        # Never follow a link, and never remove manually named session files.
        if isinstance(s.get("file"), str) and AUTO_NAME.fullmatch(s["file"]):
            try:
                (self.dir / s["file"]).unlink(missing_ok=True)
            except OSError:
                pass

    def touch(self, s) -> None:
        s["at"] = time.time_ns()

    def add(self, ids, filename: str, bytes_written: int, resume: int | None = None) -> None:
        s = {"len": len(ids), "digest": ids_digest(ids), "file": filename,
             "resume": len(ids) if resume is None else resume,
             "bytes": bytes_written, "at": time.time_ns()}
        if not self._valid(s):
            raise ValueError("session SAVE did not produce the indexed regular file")
        if bytes_written > self.max_bytes:
            self.discard(s)
            return  # an uncacheable new file must not evict useful older entries
        for old in list(self.snapshots):
            if old["digest"] == s["digest"]:
                self.discard(old)
        self.snapshots.append(s)
        self.trim()

    def trim(self) -> None:
        self.snapshots.sort(key=lambda s: s["at"])
        total = sum(s["bytes"] for s in self.snapshots)
        while total > self.max_bytes and self.snapshots:
            gone = self.snapshots[0]
            total -= gone["bytes"]
            self.discard(gone)

    def save(self) -> None:
        tmp = self.dir / (".index-" + uuid.uuid4().hex)
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"namespace": self.namespace, "snapshots": self.snapshots}, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.dir / INDEX_NAME)
        finally:
            tmp.unlink(missing_ok=True)
