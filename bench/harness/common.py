"""What the BFCL and OSWorld wrappers share.

A harness runs one task at a time per worker (BFCL: one per thread, OSWorld: one
per process), and every model call inside a task belongs to that task. The
wrapper around the harness's per-task entry point opens a ``Task``; the wrapper
around its HTTP call reads the open one to build the request headers.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

SESSION_HEADER = "X-Session-ID"
REQUEST_HEADER = "X-Request-Id"

_current = threading.local()


class Task:
    """The task a worker is running, and how many calls it has made."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.calls = 0

    def next_headers(self) -> dict[str, str]:
        """Headers for this task's next call. The number is the call's position."""
        headers = {
            SESSION_HEADER: self.session_id,
            REQUEST_HEADER: f"{self.session_id}-{self.calls}",
        }
        self.calls += 1
        return headers


def current_task() -> Task | None:
    return getattr(_current, "task", None)


class TaskLog:
    """``tasks.jsonl``: one line per task, written when the task ends.

    ``python -m workloads.generators capture`` reads ``session_id``,
    ``start_wall`` and ``end_wall`` (seconds since the epoch). The file is created
    exclusively: a second run must not add to the first one's task times. It is
    opened for appending, so worker processes forked from this one (OSWorld runs
    one per VM) can write to it too: each line is one ``write`` at the end.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o644)
        self._file = os.fdopen(fd, "w")
        self._lock = threading.Lock()

    def run(self, session_id: str, fn, *args, **kwargs):
        """Call ``fn`` as the task ``session_id``, log it, and return its result."""
        if current_task() is not None:
            raise RuntimeError(
                f"task {session_id!r} started inside task {current_task().session_id!r}")
        task = Task(session_id)
        _current.task = task
        start = time.time()
        status = "error"
        try:
            result = fn(*args, **kwargs)
            status = "ok"
            return result
        finally:
            end = time.time()
            _current.task = None
            self._write({"session_id": session_id, "start_wall": start,
                         "end_wall": end, "calls": task.calls, "status": status})

    def _write(self, record: dict) -> None:
        with self._lock:
            self._file.write(json.dumps(record) + "\n")
            self._file.flush()

    def close(self) -> None:
        self._file.close()


def write_provenance(path: str | Path, harness: str, **fields) -> None:
    """``harness.json``: which harness, at which version, with which arguments.

    A captured workload is only as reproducible as this record: the harness
    decides every prompt, so a different version can be a different workload.
    Created exclusively, like the task log.
    """
    record = {"harness": harness, "python": sys.version.split()[0],
              "start_wall": time.time(), "argv": sys.argv[1:], **fields}
    with open(path, "x") as f:
        json.dump(record, f, indent=2)
        f.write("\n")
