"""Run ``bfcl generate`` so that every request names its task.

Run it from the BFCL environment (``setup.sh bfcl``), from the repository root,
with BFCL's own command line after ``--``::

    python -m bench.harness.bfcl --tasks-log bench/results/<run>/tasks.jsonl \\
        --server-url http://localhost:8000/v1 -- \\
        generate --model deepseek-ai/DeepSeek-R1 --test-category multi_turn \\
        --temperature 0.6 --skip-server-setup --num-threads 100

BFCL runs one task per worker thread, calls the handler's ``inference`` once for
it, and the OSS handlers answer every turn with one ``completions.create``
(``base_oss_handler.py``). Two class-level wrappers are enough, for any local
handler and any category:

* ``OSSHandler.inference`` opens the task (the BFCL test id, for example
  ``multi_turn_base_12``) and logs its start and end to ``tasks.jsonl``;
* ``Completions.create`` adds ``X-Session-ID`` and ``X-Request-Id`` to the call.

Nothing else about BFCL changes: prompts, sampling, the 4096-token output cap
and the 100-thread default are its own. The served model name must equal the id
BFCL sends (``deepseek-ai/DeepSeek-R1``, ``Qwen/Qwen3-1.7B``). A ``.env`` file in
the BFCL project root overrides the shell's variables (BFCL loads it with
``override=True``); put ``SERPAPI_API_KEY`` for ``web_search`` in either place.
"""

from __future__ import annotations

import argparse
import functools
import os
import sys
from pathlib import Path

from .common import TaskLog, current_task, write_provenance


def install(task_log: TaskLog) -> None:
    """Patch BFCL and the OpenAI client in this process."""
    from bfcl_eval.model_handler.local_inference.base_oss_handler import OSSHandler
    from openai.resources.completions import Completions

    inference = OSSHandler.inference

    @functools.wraps(inference)
    def run_task(self, test_entry, *args, **kwargs):
        return task_log.run(test_entry["id"], inference, self, test_entry, *args, **kwargs)

    create = Completions.create

    @functools.wraps(create)
    def create_for_task(self, *args, extra_headers=None, **kwargs):
        task = current_task()
        if task is not None:
            extra_headers = {**(extra_headers or {}), **task.next_headers()}
        return create(self, *args, extra_headers=extra_headers, **kwargs)

    OSSHandler.inference = run_task
    Completions.create = create_for_task


def _split_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" not in argv:
        return argv, []
    cut = argv.index("--")
    return argv[:cut], argv[cut + 1:]


def _quiet_tasks(path: Path) -> int:
    """How many logged tasks made no call through the wrapper."""
    import json

    return sum(1 for line in path.read_text().splitlines()
               if line.strip() and json.loads(line)["calls"] == 0)


def main(argv: list[str] | None = None) -> None:
    own, bfcl_args = _split_argv(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python -m bench.harness.bfcl",
        description="Run `bfcl generate` with a session header on every call. "
                    "BFCL's own arguments follow `--`.")
    parser.add_argument("--tasks-log", required=True, type=Path,
                        help="where to write tasks.jsonl (a new file; "
                             "put it in the bench serve output directory)")
    parser.add_argument("--server-url", default=None,
                        help="the bench serve endpoint, e.g. http://localhost:8000/v1 "
                             "(sets REMOTE_OPENAI_BASE_URL); default: BFCL's own "
                             "LOCAL_SERVER_ENDPOINT/PORT")
    parser.add_argument("--project-root", type=Path, default=None,
                        help="BFCL's results/score/.env directory (BFCL_PROJECT_ROOT); "
                             "default: $BFCL_PROJECT_ROOT, else <tasks-log dir>/bfcl-project")
    args = parser.parse_args(own)
    if not bfcl_args:
        parser.error("BFCL's command line is missing: put it after `--`")

    # BFCL reads both of these when it is imported.
    root = args.project_root or (
        Path(os.environ["BFCL_PROJECT_ROOT"]) if "BFCL_PROJECT_ROOT" in os.environ
        else args.tasks_log.resolve().parent / "bfcl-project")
    root.mkdir(parents=True, exist_ok=True)
    os.environ["BFCL_PROJECT_ROOT"] = str(root)
    if args.server_url:
        os.environ["REMOTE_OPENAI_BASE_URL"] = args.server_url

    task_log = TaskLog(args.tasks_log)
    from importlib.metadata import version

    write_provenance(args.tasks_log.with_name("harness.json"), "bfcl",
                     bfcl_eval=version("bfcl-eval"), openai=version("openai"),
                     bfcl_args=bfcl_args, project_root=str(root))
    install(task_log)
    from bfcl_eval.__main__ import cli

    try:
        cli(args=bfcl_args, prog_name="bfcl")
    finally:
        task_log.close()
        quiet = _quiet_tasks(args.tasks_log)
        if quiet:
            print(f"warning: {quiet} task(s) made no call through the wrapper, so "
                  f"their requests carry no session id (a handler that does not "
                  f"use completions.create?)", file=sys.stderr)


if __name__ == "__main__":
    main()
