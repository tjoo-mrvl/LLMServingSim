"""``python -m bench serve``: vLLM's OpenAI server on bench's engine, recording every call.

Agent benchmarks (BFCL, OSWorld) are Python harnesses that talk to an
OpenAI-compatible server and decide their next request from the last answer, so
their traffic cannot be replayed from a file; it has to be captured while they
run. ``bench serve`` is that capture: the same engine ``bench run`` builds (same
compilation settings, stat logger, KV-capacity, execution, kernel and memory records),
served through vLLM's own API server code, with a :class:`CallRecorder` on the
one method every handler ends in.

It takes vLLM's ``serve`` flags unchanged (``--model``, ``--tensor-parallel-size``,
``--max-num-batched-tokens``, ``--moe-backend``, ``--reasoning-parser``,
``--served-model-name``, ``--port`` ...) and adds the bench flags below. Defaults
match ``bench run``: ``--seed 42`` and ``--dtype bfloat16``. Stop it with Ctrl-C
or SIGTERM: vLLM drains the engine, then the files are written.

Output directory::

    engine_start.json   resolved engine settings and KV capacity, before any call
    calls.jsonl         one line per call: ids, timestamps, cache hit, preemptions
    requests.jsonl      the same calls in bench run's schema, for ``bench validate``
    timeseries.csv      per-tick running/waiting/KV/throughput, as bench run writes
    steps.jsonl         with --record-steps: every engine step
    meta.json           written last, when the server has stopped

Built on vLLM's internal API-server modules (``vllm.entrypoints.launchers``, and
the serve-argument helpers that 0.33 moved to ``vllm.entrypoints.common``), which
move between releases, like the profiler's hooks. It runs on 0.31 and 0.33.
"""

from __future__ import annotations

import asyncio
import datetime
import sys
from pathlib import Path

from bench.core import logger as log
from bench.core import recorder
from bench.core.call_recorder import CALLS_FILE, REQUESTS_FILE, CallRecorder
from bench.core.execution_metadata import capture_execution, capture_kernels, capture_memory
from bench.core.kv_cache_metadata import ReadyResponseCapture
from bench.core.runner import (
    _bench_compilation_config,
    _compilation_config_meta,
    _engine_kwargs_for_meta,
    _hardware_facts,
    _kv_cache_facts,
    _resolved_config,
    _vllm_version,
)

STEPS_FILE = "steps.jsonl"
WORKER_EXTENSION = "bench.core.execution_metadata.ExecutionObserver"
_OUTPUTS = (CALLS_FILE, REQUESTS_FILE, STEPS_FILE, "engine_start.json", "meta.json",
            "timeseries.csv")


def _serve_cli_args():
    """vLLM's serve-argument module, from wherever the installed vLLM keeps it.

    0.31 has ``make_arg_parser`` and ``validate_parsed_serve_args`` in
    ``vllm.entrypoints.launchers.cli_args``; 0.33 moved both to
    ``vllm.entrypoints.common.cli_args``. Only the new module's absence falls
    back, so any other import failure still surfaces.
    """
    try:
        from vllm.entrypoints.common import cli_args
    except ModuleNotFoundError as exc:
        if exc.name not in ("vllm.entrypoints.common", "vllm.entrypoints.common.cli_args"):
            raise
        from vllm.entrypoints.launchers import cli_args
    return cli_args


def build_parser():
    """vLLM's serve parser, plus the bench flags. Needs vLLM, so it is built lazily."""
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    parser = _serve_cli_args().make_arg_parser(FlexibleArgumentParser(
        prog="bench serve",
        description="Serve a model with vLLM's OpenAI server and record every call. "
                    "Takes vLLM's serve flags, plus the bench flags at the end.",
    ))
    # What bench run boots with, so a capture and a run are configured alike.
    parser.set_defaults(seed=42, dtype="bfloat16")
    group = parser.add_argument_group("bench")
    group.add_argument("--output-dir", required=True,
                       help="where the capture is written; must not already hold one")
    group.add_argument("--tick-seconds", type=float, default=1.0,
                       help="timeseries.csv resolution, as for bench run (default 1.0)")
    group.add_argument("--record-steps", action="store_true",
                       help="also write steps.jsonl: every engine step's prefill and "
                            "decode requests and tokens. Turns on vLLM's "
                            "enable_logging_iteration_details, which changes the engine "
                            "configuration, so compare a run with and without it before "
                            "treating its latencies as a reference")
    group.add_argument("--bench-log-level", default="INFO",
                       help="bench's own log level (vLLM's is VLLM_LOGGING_LEVEL)")
    return parser


def main(argv: list[str]) -> int:
    validate_parsed_serve_args = _serve_cli_args().validate_parsed_serve_args

    parser = build_parser()
    args = parser.parse_args(argv)
    # To tell, later, whether --compilation-config was given.
    args.compilation_config_default = parser.get_default("compilation_config")
    # `vllm serve MODEL` takes the model positionally; so do we.
    if args.model_tag is not None:
        args.model = args.model_tag
    validate_parsed_serve_args(args)
    return run(args)


def _refuse_unsupported(args) -> None:
    """Flags that would make the capture incomplete or its engine unlike bench's."""
    if args.headless or args.grpc:
        raise SystemExit("bench serve records the HTTP API server's calls; "
                         "--headless and --grpc serve nothing it can see")
    # build_and_serve runs one API server process in this process, which is what
    # the recorder observes. Several would each have their own.
    args.api_server_count = 1
    if args.disable_log_stats:
        raise SystemExit("bench serve needs engine statistics for timeseries.csv: "
                         "remove --disable-log-stats")
    if args.enable_return_routed_experts:
        raise SystemExit("bench serve does not capture routed experts for sessions yet "
                         "(see Agentic sessions in the docs); remove "
                         "--enable-return-routed-experts")
    if args.worker_extension_cls and args.worker_extension_cls != WORKER_EXTENSION:
        raise SystemExit(f"bench serve boots with its own worker extension "
                         f"({WORKER_EXTENSION}), which records the execution graph "
                         f"and kernel backends; remove --worker-extension-cls")


def _engine_args(args):
    """The engine bench run would build for these flags."""
    from vllm import AsyncEngineArgs

    engine_args = AsyncEngineArgs.from_cli_args(args)
    if args.compilation_config != args.compilation_config_default:
        log.warning("bench serve fixes the compilation config bench run uses "
                    "(fuse_allreduce_rms off, and fuse_gemm_comms where vLLM still has it); "
                    "the one given is ignored")
    compilation_config = _bench_compilation_config()
    engine_args.compilation_config = compilation_config
    engine_args.worker_extension_cls = WORKER_EXTENSION
    engine_args.disable_log_stats = False
    if args.record_steps:
        engine_args.enable_logging_iteration_details = True
    return engine_args, compilation_config


def run(args) -> int:
    from bench.core.stat_logger import BenchStatLogger

    log.configure(args.bench_log_level)
    log.print_banner("LLMServingSim Bench", f"vLLM server capture -> {args.output_dir}")
    _refuse_unsupported(args)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    held = [name for name in _OUTPUTS if (output_dir / name).exists()]
    if held:
        raise SystemExit(f"{output_dir} already holds {', '.join(held)}: "
                         f"give bench serve a new --output-dir")

    BenchStatLogger.reset()
    BenchStatLogger.record_steps = args.record_steps
    asyncio.run(_serve(args, output_dir))
    return 0


async def _serve(args, output_dir: Path) -> None:
    from vllm.entrypoints.launchers.api_server.entry import build_and_serve
    from vllm.entrypoints.launchers.launcher import setup_server
    from vllm.usage.usage_lib import UsageContext
    from vllm.v1.engine.async_llm import AsyncLLM

    from bench.core.stat_logger import BenchStatLogger

    engine_args, compilation_config = _engine_args(args)
    engine_kwargs_for_meta = _engine_kwargs_for_meta(engine_args)
    engine_kwargs_for_meta["compilation_config"] = _compilation_config_meta(compilation_config)

    # Bind the port first, as vllm serve does: a taken port then fails in a
    # second, not after the engine has taken minutes to boot.
    listen_address, sock = setup_server(args, reuse_port=False)

    ready_capture = ReadyResponseCapture()
    engine = None
    call_recorder = None
    try:
        with log.stage("Booting AsyncLLM"):
            with log.capture_stdio():
                with ready_capture:
                    engine = AsyncLLM.from_engine_args(
                        engine_args,
                        usage_context=UsageContext.OPENAI_API_SERVER,
                        stat_loggers=[BenchStatLogger],
                    )
        started_at = datetime.datetime.utcnow().isoformat() + "Z"
        # Do not keep the dummy multimodal data in memory, as vllm serve does.
        await engine.reset_mm_cache()
        execution = await capture_execution(engine)
        kernels = await capture_kernels(engine)
        memory = await capture_memory(engine)
        if execution.get("status") != "observed":
            log.warning("Serving graph observation unavailable: %s", execution.get("reason"))
        if kernels.get("status") != "observed":
            log.warning("Kernel backends unavailable: %s", kernels.get("reason"))
        if memory.get("status") != "observed":
            log.warning("Worker memory terms unavailable: %s", memory.get("reason"))

        # Snapshot before serving: the engine is shut down by the time the last
        # file is written, and capacity is a boot-time fact.
        try:
            resolved_config = _resolved_config(engine)
        except Exception as exc:
            log.warning("could not snapshot the resolved vLLM config: %s", exc)
            resolved_config = {}
        kv_cache = _kv_cache_facts(engine, ready_capture)
        serve_facts = _serve_facts(args)
        recorder.write_engine_start(
            output_dir, model=args.model, started_at=started_at,
            dataset_path=None, dataset_hash=None, num_requests=0,
            engine_kwargs=engine_kwargs_for_meta, kv_cache=kv_cache,
            resolved_config=resolved_config, execution=execution, kernels=kernels,
            memory=memory, serve=serve_facts)

        call_recorder = CallRecorder(output_dir)
        call_recorder.install(AsyncLLM)
        log.success("serving %s on %s -- Ctrl-C or SIGTERM stops it and writes the capture",
                    args.served_model_name or args.model, listen_address)
        shutdown = await build_and_serve(engine, listen_address, sock, args)
        await shutdown
    finally:
        if call_recorder is not None:
            call_recorder.close()
        if engine is not None:
            with log.stage("Shutting AsyncLLM down"):
                engine.shutdown()
        sock.close()

    if call_recorder is None:       # never got as far as serving
        return
    finished_at = datetime.datetime.utcnow().isoformat() + "Z"
    recorder.write_meta(
        output_dir, model=args.model, vllm_version=_vllm_version(),
        engine_kwargs=engine_kwargs_for_meta, dataset_path=None, dataset_hash=None,
        num_requests=call_recorder.num_calls, started_at=started_at,
        finished_at=finished_at, tick_seconds=args.tick_seconds, kv_cache=kv_cache,
        hardware=_hardware_facts(), resolved_config=resolved_config,
        execution=execution, kernels=kernels, memory=memory,
        serve={**serve_facts, "calls": call_recorder.num_calls,
               "calls_not_finished": call_recorder.num_aborted})
    header, rows = BenchStatLogger.downsample_to_csv_rows(args.tick_seconds)
    recorder.write_timeseries(output_dir, header, rows)
    if args.record_steps:
        steps = BenchStatLogger.write_steps(output_dir / STEPS_FILE)
        if steps == 0:
            log.warning("--record-steps wrote no steps: vLLM reported no iteration "
                        "details for this engine")
    log.success("%d calls (%d not finished), %d timeseries rows -> %s",
                call_recorder.num_calls, call_recorder.num_aborted, len(rows), output_dir)


def _serve_facts(args) -> dict:
    """What the server was asked to do, for meta.json: how a prompt became ids."""
    return {
        "host": args.host,
        "port": args.port,
        "served_model_name": args.served_model_name,
        "reasoning_parser": args.reasoning_parser or None,
        "tool_call_parser": args.tool_call_parser,
        "enable_auto_tool_choice": args.enable_auto_tool_choice,
        "chat_template": args.chat_template,
        "enable_prompt_tokens_details": args.enable_prompt_tokens_details,
        "record_steps": bool(args.record_steps),
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
