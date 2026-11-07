"""Run an OSWorld script so that every model call names its task.

Run it from the OSWorld environment (``setup.sh osworld``), from the repository
root, with OSWorld's own script and arguments after ``--``::

    python -m bench.harness.osworld --osworld-dir .venv-harness/OSWorld \\
        --tasks-log bench/results/<run>/tasks.jsonl \\
        --server-url http://localhost:8000/v1 --served-model-name deepseek-ai/DeepSeek-R1 \\
        --qemu -- scripts/python/run_multienv.py --num_envs 8 --model gpt-deepseek-r1 \\
        --provider_name docker --observation_type a11y_tree --domain libreoffice_calc \\
        --sleep_after_execution 3 --max_steps 15 --max_trajectory_length 3 \\
        --temperature 0.6 --top_p 0.95 --max_tokens 32768

The script is run unchanged, as ``__main__``, in OSWorld's directory. Three
patches are made first, in this process, which its worker processes inherit
(they are forked, so a start method other than ``fork`` is refused):

* ``lib_run_single.run_single_example`` opens the task (its example id) and logs
  its start and end to ``tasks.jsonl``;
* ``PromptAgent.call_llm`` sends ``X-Session-ID`` and ``X-Request-Id`` on every
  request it makes. OSWorld's agent only honours ``OPENAI_BASE_URL`` for a model
  whose name starts with ``gpt``, hence ``--model gpt-...``; ``--served-model-name``
  replaces the name in the request, so the server is served as the model itself.
  A reply whose content is null (R1's reasoning parser leaves it so when the
  reply ends inside its thinking) becomes the empty reply, which is the case
  OSWorld's own ``predict`` already handles;
* with ``--qemu``, the ``docker`` provider is replaced by ``qemu_provider``'s,
  which runs QEMU directly (no container runtime inside the container, and no
  KVM needed). ``--provider_name docker`` stays what OSWorld's script is told.

Sampling, the observation, the trajectory length and the step limit are
OSWorld's own flags, passed through. ``--sleep_after_execution`` is OSWorld's
wait after each action: a capture's ``tool_duration_ns`` includes it.
"""

from __future__ import annotations

import argparse
import functools
import multiprocessing
import os
import runpy
import sys
from pathlib import Path

from .common import TaskLog, current_task, write_provenance


class _RequestsForTask:
    """``requests`` as ``mm_agents.agent`` sees it, adding the session headers.

    ``call_llm`` posts the chat request itself, so the headers can only be added
    at its ``requests.post``. Only a post made inside an LLM call of an open task
    gets them (OSWorld's other HTTP traffic goes to the VM). Each post is one
    call of the task, so a retry inside ``call_llm`` is numbered like any other.
    """

    def __init__(self, real):
        self._real = real
        self.in_llm_call = False

    def __getattr__(self, name):
        return getattr(self._real, name)

    def post(self, *args, **kwargs):
        task = current_task()
        if task is not None and self.in_llm_call:
            kwargs["headers"] = {**(kwargs.get("headers") or {}), **task.next_headers()}
        return self._real.post(*args, **kwargs)


def install(task_log: TaskLog, served_model_name: str | None, qemu: bool) -> None:
    """Patch OSWorld in this process. Call it with OSWorld's directory importable."""
    import lib_run_single
    import mm_agents.agent as agent_module

    run_single_example = lib_run_single.run_single_example

    @functools.wraps(run_single_example)
    def run_task(agent, env, example, *args, **kwargs):
        return task_log.run(example["id"], run_single_example, agent, env, example,
                            *args, **kwargs)

    lib_run_single.run_single_example = run_task

    requests_shim = _RequestsForTask(agent_module.requests)
    agent_module.requests = requests_shim
    call_llm = agent_module.PromptAgent.call_llm

    @functools.wraps(call_llm)
    def call_llm_for_task(self, payload):
        if served_model_name:
            payload = {**payload, "model": served_model_name}
        requests_shim.in_llm_call = True
        try:
            reply = call_llm(self, payload)
        finally:
            requests_shim.in_llm_call = False
        return "" if reply is None else reply

    agent_module.PromptAgent.call_llm = call_llm_for_task

    if qemu:
        import desktop_env.desktop_env as desktop_env_module
        import desktop_env.providers as providers

        from .qemu_provider import create_vm_manager_and_provider

        original = providers.create_vm_manager_and_provider

        @functools.wraps(original)
        def create(provider_name, *args, **kwargs):
            if provider_name.lower().strip() == "docker":
                return create_vm_manager_and_provider(*args, **kwargs)
            return original(provider_name, *args, **kwargs)

        providers.create_vm_manager_and_provider = create
        # DesktopEnv bound the name when it was imported.
        desktop_env_module.create_vm_manager_and_provider = create


def _git(directory: Path, *args: str) -> str:
    import subprocess

    return subprocess.run(["git", "-C", str(directory), *args], capture_output=True,
                          text=True, check=False).stdout.strip()


def _git_head(directory: Path) -> str | None:
    return _git(directory, "rev-parse", "HEAD") or None


def _split_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" not in argv:
        return argv, []
    cut = argv.index("--")
    return argv[:cut], argv[cut + 1:]


def main(argv: list[str] | None = None) -> None:
    own, osworld_args = _split_argv(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="python -m bench.harness.osworld",
        description="Run an OSWorld script with a session header on every model call. "
                    "The script and its arguments follow `--`.")
    parser.add_argument("--osworld-dir", required=True, type=Path,
                        help="the OSWorld checkout (the script runs in it)")
    parser.add_argument("--tasks-log", required=True, type=Path,
                        help="where to write tasks.jsonl (a new file; "
                             "put it in the bench serve output directory)")
    parser.add_argument("--server-url", default=None,
                        help="the bench serve endpoint, e.g. http://localhost:8000/v1 "
                             "(sets OPENAI_BASE_URL)")
    parser.add_argument("--served-model-name", default=None,
                        help="the model name to send instead of OSWorld's --model")
    parser.add_argument("--qemu", action="store_true",
                        help="run the VMs with QEMU directly instead of through docker")
    args = parser.parse_args(own)
    if not osworld_args:
        parser.error("OSWorld's script is missing: put it after `--`")
    # Asking without allow_none would fix the method for the script too.
    method = multiprocessing.get_start_method(allow_none=True) or (
        "fork" if sys.version_info < (3, 14) else "forkserver")
    if method != "fork":
        parser.error(f"the start method is {method!r}; the patches reach OSWorld's "
                     f"worker processes only through fork")

    # An absolute path: the script runs in OSWorld's directory.
    tasks_log = args.tasks_log.resolve()
    osworld_dir = args.osworld_dir.resolve()
    if args.server_url:
        os.environ["OPENAI_BASE_URL"] = args.server_url
    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")

    task_log = TaskLog(tasks_log)
    write_provenance(tasks_log.with_name("harness.json"), "osworld",
                     osworld_commit=_git_head(osworld_dir),
                     osworld_dirty=bool(_git(osworld_dir, "status", "--porcelain")),
                     osworld_args=osworld_args, served_model_name=args.served_model_name,
                     qemu=args.qemu)
    os.chdir(osworld_dir)
    sys.path.insert(0, str(osworld_dir))
    install(task_log, args.served_model_name, args.qemu)

    script = Path(osworld_args[0])
    sys.argv = [str(script), *osworld_args[1:]]
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        task_log.close()


if __name__ == "__main__":
    main()
