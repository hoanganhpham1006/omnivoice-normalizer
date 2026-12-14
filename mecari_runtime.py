"""Supervise one optional local pronunciation worker for the CPU router."""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import select
import subprocess
import threading
import time
from pathlib import Path

MODEL = "models-20261212"
DEFAULT_DIR = "/opt/omnivoice/mecari/20261212-v1"
ROOT = Path(os.environ.get("OMNIVOICE_MECARI_DIR", DEFAULT_DIR))
ENABLED = os.environ.get("OMNIVOICE_JA_MECARI", "1").lower().strip() not in ("0", "no", "false")
MAX_INPUT = 512
TIMEOUT = 0.150
RETRY = 15.0
FILES = {
    "node": "33a44002e9325102d5c6b62ded489d780fa5de598991538bc3c83187718ce48f",
    "mecari_prons.bin.xz": "c013b553e07ad08162434b6b8ae463d26247989891f819c89e9ad13f37e5bad5",
    "mecari_wasm_wrapper.js": "fbe89a8e06d1f5d9e489d2cc743d406f877d68fb1ed5dcecf58fca666ed03bc9",
    "mecari_wasm_wrapper.wasm": "22825d33739ccd8ba2867597f693bc5cee14c9f42ec29c9b1d7287e093bef61c",
}
WORKER = Path(__file__).with_name("mecari_worker.cjs")
log = logging.getLogger("omnivoice-mecari")


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(root):
    if not root.is_absolute():
        raise ValueError("Use an absolute asset directory")
    for name, expected in {**FILES, WORKER.name: checksum(WORKER)}.items():
        path = root / name
        if path.is_symlink() or checksum(path) != expected:
            raise ValueError("Invalid Mecari file " + name)


class Worker:
    """Serialize complete request/reply pairs. Never reuse a desynchronized pipe.

    One outstanding request (maximum 512 code points) fits in a Linux pipe.
    A timeout, bad response or process exit discards both ends. A later call
    can schedule one bounded recovery in the background. No text is logged.
    """

    def __init__(self, root=ROOT):
        self.root = root
        self._lock = threading.Lock()
        self._p = None
        self._retry_at = 0.0
        self._recovering = False
        self._closed = False
        self._healthy = False
        self.starts = self.failures = self.calls = self.fallbacks = 0

    @property
    def ready(self):
        p = self._p
        return self._healthy and p is not None and p.poll() is None

    def status(self):
        return {
            "enabled": ENABLED,
            "ready": self.ready,
            "model": "mecari_prons",
            "release": MODEL,
            "pitch": False,
            "calls": self.calls,
            "starts": self.starts,
            "failures": self.failures,
            "fallbacks": self.fallbacks,
        }

    def _stop(self, *, failed=False):
        self._healthy = False
        p, self._p = self._p, None
        if p is None:
            return
        try:
            p.stdin.close()
            if p.poll() is None:
                if failed:
                    # A suspended worker cannot handle SIGTERM. Do not spend
                    # another shutdown grace period on a timed-out request.
                    p.kill()
                else:
                    p.terminate()
            try:
                p.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        finally:
            p.stdout.close()

    def _read(self, end):
        fd = self._p.stdout.fileno()
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        buf = bytearray()
        while len(buf) <= 65536:
            timeout = end - time.monotonic()
            if timeout <= 0 or not poll.poll(max(1, int(timeout * 1000))):
                raise TimeoutError()
            part = os.read(fd, 8192)
            if not part:
                raise EOFError()
            buf.extend(part)
            if buf.endswith(b"\n"):
                return bytes(buf[:-1])
        raise ValueError("Mecari response too large")

    def _fail(self, exc):
        self.failures += 1
        self._retry_at = time.monotonic() + RETRY
        log.warning("Mecari unavailable (%s), using Japanese fallback", type(exc).__name__)
        self._stop(failed=True)

    def _start(self):
        try:
            self._stop()
            verify(self.root)
            # The root-owned installation is read-only to the isolated child.
            identity = (
                {"user": "nobody", "group": "nogroup", "extra_groups": []} if os.geteuid() == 0 else {}
            )
            self._p = subprocess.Popen(
                [
                    str(self.root / "node"),
                    "--permission",
                    "--allow-fs-read=" + str(self.root),
                    "--max-old-space-size=256",
                    str(self.root / WORKER.name),
                ],
                cwd=self.root,
                env={"LANG": "C.UTF-8", "UV_THREADPOOL_SIZE": "1"},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
                close_fds=True,
                **identity,
            )
            if self._read(time.monotonic() + 15) != b"ready":
                raise RuntimeError("Mecari handshake")
            self._healthy = True
            self.starts += 1
            self._retry_at = 0
            log.info("Mecari ready (%s, pronunciation only)", MODEL)
        except Exception as exc:  # noqa: BLE001 - isolate optional worker failures
            self._fail(exc)
        return self.ready

    def warmup(self):
        with self._lock:
            # An explicit warmup can begin a new application lifespan.
            self._closed = False
            return self.ready or self._start()

    def _recover(self):
        with self._lock:
            try:
                if not self._closed and not self.ready:
                    self._start()
            finally:
                self._recovering = False

    def analyze(self, s):
        if not s or len(s) > MAX_INPUT:
            return None
        end = time.monotonic() + TIMEOUT
        if self._recovering or not self._lock.acquire(timeout=TIMEOUT):
            self.fallbacks += 1
            return None
        try:
            if self._closed:
                return None
            if not self.ready:
                if not self._recovering and time.monotonic() >= self._retry_at:
                    self._recovering = True
                    threading.Thread(target=self._recover, name="mecari-reload", daemon=True).start()
                self.fallbacks += 1
                return None
            if time.monotonic() >= end - 0.025:
                # Queue congestion is not a worker failure.
                self.fallbacks += 1
                return None
            msg = json.dumps(s, ensure_ascii=False).encode("utf-8") + b"\n"
            if len(msg) > 4096 or os.write(self._p.stdin.fileno(), msg) != len(msg):
                raise OSError("Mecari write")
            tokens = json.loads(self._read(end))
            if (
                not isinstance(tokens, list)
                or len(tokens) > 2048
                or not all(
                    isinstance(t, list) and len(t) == 3 and all(isinstance(x, str) for x in t)
                    for t in tokens
                )
            ):
                raise ValueError("Mecari response")
            self.calls += 1
            return tokens
        except Exception as exc:  # noqa: BLE001 - isolate optional worker failures
            self.fallbacks += 1
            self._fail(exc)
            return None
        finally:
            self._lock.release()

    def close(self):
        with self._lock:
            self._closed = True
            self._stop()


worker = Worker()
atexit.register(worker.close)
