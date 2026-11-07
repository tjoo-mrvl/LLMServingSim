"""Wrappers that run BFCL and OSWorld against ``python -m bench serve``.

Both harnesses are installed unmodified, each in its own Python environment
(``setup.sh``), and started through the launcher here instead of their own
entry point. The launcher patches the harness in memory, then hands over to its
real command line, so a harness upgrade is a version bump rather than a rebase
of a fork. What the wrappers add is only what the capture cannot see itself:

* every request carries ``X-Session-ID`` (the task id) and ``X-Request-Id``
  (the task id and a call number), so ``bench serve`` files the calls by task;
* each task's start and end wall-clock time goes to ``tasks.jsonl``, from which
  ``python -m workloads.generators capture`` derives a session's setup and
  teardown time.

Module map:
    common.py           session context, tasks.jsonl writer, header builder
    bfcl.py             launcher for ``bfcl generate`` (any local OSS handler)
    osworld.py          launcher for OSWorld's PromptAgent runs
    qemu_provider.py    OSWorld VM provider that runs QEMU directly in a container
    setup.sh            creates the pinned harness environments
"""
