"""vLLM benchmark runner — strict replay of an existing dataset.

The runner reads a LLMServingSim-format JSONL workload (the same format
``python -m workloads.generators sharegpt`` produces and ``python -m serving
--dataset`` consumes) and replays every request through vLLM with its
``input_tok_ids`` and ``output_toks`` pinned, so the run is bit-for-bit
comparable to the simulator's view of the same workload. Agentic sessions
(``sub_requests``) are replayed as chains, each call ``tool_duration_ns`` after
the last completes, optionally in a closed loop (``--max-concurrent-sessions``),
with the same rules as the simulator's router so the two sides see one workload.

White-room implementation against ``../vllm``:
  * ``vllm.v1.engine.async_llm.AsyncLLM`` — async engine, ``generate()``
    yields ``RequestOutput`` per chunk, ``RequestOutput.metrics`` carries
    per-request ``RequestStateStats`` (arrival_time / queued_ts /
    scheduled_ts / first_token_ts / last_token_ts).
  * ``vllm.v1.metrics.loggers.StatLoggerBase`` — pluggable per-engine stat
    logger; we hook it via ``BenchStatLogger`` to capture per-iteration
    scheduler/iteration stats for ``timeseries.csv``.

Output: ``<output-dir>/{meta.json, requests.jsonl, timeseries.csv}``.
The dataset itself is not modified — generation lives in
``workloads/generators``.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import datetime
import hashlib
import json
import logging
import os
from pathlib import Path

from bench.core import gate_stats as gate_stats_mod
from bench.core import logger as log
from bench.core import recorder
from bench.core.call_recorder import CallRecorder
from bench.core.kv_cache_metadata import ReadyResponseCapture
from bench.core.execution_metadata import capture_execution, capture_kernels, capture_memory


# Observe caller overrides without changing vLLM's communication selection.
_ALL_REDUCE_ENV = (
    "VLLM_ALLREDUCE_USE_SYMM_MEM",
    "VLLM_ALLREDUCE_USE_FLASHINFER",
    "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC",
)


# The compiler passes every bench engine keeps off. vLLM 0.33 deleted
# fuse_gemm_comms together with the sequence-parallel / async-TP passes it
# enabled, and PassConfig refuses unknown fields, so only the passes the
# installed vLLM still declares are set (and recorded): a deleted pass cannot run.
_DISABLED_COMPILER_PASSES = ("fuse_allreduce_rms", "fuse_gemm_comms")


def _declared_passes(pass_config_cls) -> list[str]:
    import dataclasses
    declared = {field.name for field in dataclasses.fields(pass_config_cls)}
    return [name for name in _DISABLED_COMPILER_PASSES if name in declared]


def _bench_compilation_config():
    """The compilation settings every bench engine boots with.

    Retains the benchmark's separate compute/communication decomposition.
    Backend selection is independent: these disabled compiler passes do not
    enforce NCCL-only or disable model-native fused operations. ``bench run`` and
    ``bench serve`` share this so their engines are configured alike.
    """
    from vllm.config import CompilationConfig, PassConfig
    return CompilationConfig(pass_config=PassConfig(
        **{name: False for name in _declared_passes(PassConfig)}))


def _compilation_config_meta(compilation_config) -> dict:
    """The part of the compilation config that meta.json records."""
    passes = compilation_config.pass_config
    return {"pass_config": {
        name: getattr(passes, name) for name in _declared_passes(type(passes))
    }}


def _positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError('must be a positive integer')
    return result


def _moe_backend(value: str) -> str:
    """vLLM's own spelling of ``--moe-backend`` (lower case, ``_`` for ``-``);
    vLLM checks the value against its version's list when the engine boots."""
    return value.lower().replace("-", "_")


def register_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True,
                   help="HF model id passed verbatim to vllm.AsyncLLM.")
    p.add_argument("--dataset", required=True,
                   help="Path to a LLMServingSim-format JSONL workload, every call "
                        "with nonempty input_tok_ids. Flat rows are submitted at "
                        "their arrival_time_ns. Session rows (sub_requests) are "
                        "replayed as chains: each call after the previous one "
                        "completes plus its tool_duration_ns, with --max-concurrent-"
                        "sessions as a closed loop.")
    p.add_argument("--max-concurrent-sessions", type=int, default=0,
                   dest="max_concurrent_sessions",
                   help="Closed loop, as the simulator's flag of the same name: at "
                        "most this many sessions at once. The first N start after "
                        "their setup_ns; each later one starts when a session "
                        "completes, after its teardown_ns and its own setup_ns, in "
                        "file order. A session's arrival_time_ns is not used, and a "
                        "flat row in the dataset is an error. 0 (default): every "
                        "session starts at its arrival_time_ns.")
    p.add_argument("--output-dir", required=True, dest="output_dir",
                   help="Output directory for this run "
                        "(meta.json/requests.jsonl/timeseries.csv).")
    p.add_argument("--tensor-parallel-size", type=int, default=1,
                   dest="tensor_parallel_size",
                   help="vLLM tensor_parallel_size.")
    p.add_argument("--pipeline-parallel-size", type=int, default=1,
                   dest="pipeline_parallel_size",
                   help="vLLM pipeline_parallel_size (PP stages within an engine).")
    p.add_argument("--data-parallel-size", type=int, default=1,
                   dest="data_parallel_size",
                   help="vLLM data_parallel_size (DP across engines).")
    p.add_argument("--enable-expert-parallel", action="store_true",
                   dest="enable_expert_parallel", default=False,
                   help="vLLM enable_expert_parallel for MoE models.")
    p.add_argument("--disable-custom-all-reduce", action="store_true",
                   default=False,
                   help="Explicitly disable vLLM custom all-reduce. Off by default; "
                        "other communication backends retain their vLLM defaults. "
                        "The benchmark keeps its two communication fusion passes "
                        "disabled. This flag alone does not enforce NCCL-only.")
    p.add_argument("--max-num-seqs", type=int, default=128,
                   dest="max_num_seqs",
                   help="vLLM scheduler max_num_seqs (per-engine running cap).")
    p.add_argument("--max-num-batched-tokens", type=int, default=2048,
                   dest="max_num_batched_tokens",
                   help="vLLM scheduler max_num_batched_tokens.")
    p.add_argument("--max-model-len", type=int, default=None,
                   dest="max_model_len",
                   help="vLLM max_model_len (None = model's max).")
    p.add_argument("--dtype", default="bfloat16",
                   help="Model dtype.")
    p.add_argument("--kv-cache-dtype", default="auto",
                   dest="kv_cache_dtype",
                   help="vLLM kv_cache_dtype.")
    p.add_argument("--moe-backend", default="auto", dest="moe_backend",
                   type=_moe_backend,
                   help="vLLM moe_backend: the MoE expert kernel, e.g. 'triton'. "
                        "'auto' (default) lets vLLM choose. Recorded in meta.json.")
    p.add_argument("--kv-cache-memory-bytes", type=_positive_int, default=None,
                   help="Explicit per-GPU KV cache budget. Use for capacity-matched "
                        "controls; verify kv_cache.capacity.per_engine in meta.json. "
                        "None keeps vLLM's automatic memory profiling.")
    p.add_argument("--seed", type=int, default=42,
                   help="Sampling seed for vLLM.")
    p.add_argument("--resolve-only", action="store_true", dest="resolve_only",
                   default=False,
                   help="Boot the engine, write meta.json, and exit without "
                        "replaying the dataset. Compare each engine's observed "
                        "kv_cache.capacity.per_engine block count; the raw "
                        "kv_cache.num_gpu_blocks can sum multiple DP engines. "
                        "vLLM settles capacity at boot after subtracting "
                        "the activation peak and CUDA context. Cheap with "
                        "--load-format dummy (one boot, no weights, no "
                        "replay), so a config can be checked against the "
                        "simulator's block count. Unsupported observations are "
                        "marked unknown. requests.jsonl "
                        "and timeseries.csv are not written -- there is no "
                        "run to record.")
    p.add_argument("--skip-tokenizer-init", action="store_true",
                   dest="skip_tokenizer_init", default=False,
                   help="Boot vLLM without loading a tokenizer. The replay "
                        "never needs one -- it feeds token ids directly "
                        "(TokensPrompt) and pins the output length "
                        "(min_tokens == max_tokens, ignore_eos), so nothing "
                        "here tokenises input or reads generated text. What it "
                        "buys is the ability to bench a checkpoint whose "
                        "tokenizer is not on disk. For a config-only diagnostic, "
                        "create a separate directory containing config.json, "
                        "pass it as --model and use --load-format dummy. Bench "
                        "does not materialize the repository's named JSON files "
                        "into that layout. Real-weight runs still need weights.")
    p.add_argument("--record-gate-stats", action="store_true",
                   dest="record_gate_stats", default=False,
                   help="Record the real gate's distinct-expert count per "
                        "batch size into gate_stats.json, for the simulator's "
                        "--expert-routing-policy CUSTOM to read back. The "
                        "simulator otherwise derives that count from a "
                        "*uniform* gate, which a trained gate undershoots by "
                        "up to 13%% -- the concentration lives in the weights, "
                        "so the closed form cannot know it. Needs the "
                        "VLLM_MOE_ACTIVATED_LOG source patch (applied by "
                        "scripts/docker-vllm.sh) and --enforce-eager, since "
                        "the patch's .unique() is a data-dependent shape that "
                        "cannot be captured into a cudagraph. Eager is no loss "
                        "of fidelity for this: the gate's top-k output depends "
                        "on the weights and the input, not on how the forward "
                        "runs. MoE models only; a dense run writes nothing.")
    p.add_argument("--record-routed-experts", action="store_true",
                   dest="record_routed_experts", default=False,
                   help="Save every request's routed experts to "
                        "routed_experts.npz: the top-k expert IDs of each token "
                        "the model processed, at every layer, keyed by request "
                        "id. Uses vLLM's own enable_return_routed_experts "
                        "capture, which works with CUDA graphs and needs Model "
                        "Runner V2 and prefix caching; vLLM refuses it with "
                        "pipeline parallelism or a Nixl P/D connector. Routing "
                        "depends on the tokens and weights, not the deployment, "
                        "so one capture serves every deployment of the same "
                        "workload. MoE models only.")
    p.add_argument("--enforce-eager", action="store_true",
                   dest="enforce_eager", default=False,
                   help="Run vLLM eager, with torch.compile and cudagraphs "
                        "off. Leave it off for a compiled serving reference. "
                        "An eager reference helps isolate execution-mode effects; "
                        "ordinary layerwise acquisition preserves module "
                        "boundaries. Record and match the target mode: simulated "
                        "graph padding does not reproduce graph kernel fusion.")
    p.add_argument("--load-format", default="auto", dest="load_format",
                   help="vLLM load_format. 'dummy' skips reading weights and "
                        "initializes them randomly. Useful for controlled "
                        "dense-kernel diagnostics, but not automatically "
                        "end-to-end ground truth: verify resolved KV capacity "
                        "and execution paths, and use real weights or explicit "
                        "routing controls for MoE. Token IDs and output counts "
                        "are fixed by replay; routing and scheduling need not "
                        "be invariant. Recorded in meta.json.")
    p.add_argument("--tick-seconds", type=float, default=1.0,
                   dest="tick_seconds",
                   help="Stat logger downsample interval (timeseries.csv row spacing).")
    p.add_argument("--num-reqs", type=int, default=0,
                   dest="num_reqs",
                   help="Cap on the number of dataset lines to replay (0 = all). A "
                        "session is one line, as for the simulator's --num-reqs.")
    p.add_argument("--log-level", default="INFO",
                   dest="log_level",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="Logger verbosity (default: INFO).")


def run(args: argparse.Namespace) -> int:
    from bench.core.stat_logger import BenchStatLogger

    log.configure(args.log_level)
    log.print_banner(
        "LLMServingSim Bench",
        f"vLLM end-to-end run -> {args.output_dir}",
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    requests = _load_dataset(Path(args.dataset), cap=args.num_reqs)
    if not requests:
        raise ValueError(f"No requests loaded from {args.dataset}")
    _check_session_args(args, requests)
    log.info("Loaded %d lines (%d calls) from %s", len(requests),
             sum(len(r["sub_requests"]) if "sub_requests" in r else 1 for r in requests),
             args.dataset)

    BenchStatLogger.reset()
    asyncio.run(_drive(args, requests, output_dir))
    return 0


def _has_sessions(requests: list[dict]) -> bool:
    return any("sub_requests" in r for r in requests)


def _check_session_args(args: argparse.Namespace, requests: list[dict]) -> None:
    """Refuse flag combinations a session replay cannot honour, before booting."""
    sessions = _has_sessions(requests)
    if not sessions:
        if args.max_concurrent_sessions:
            raise SystemExit("--max-concurrent-sessions needs a dataset of sessions "
                             "(rows with sub_requests); this one has none")
        return
    if args.record_routed_experts:
        raise SystemExit("--record-routed-experts does not support sessions yet: the "
                         "simulator's CAPTURED routing replays flat datasets only")
    if args.max_concurrent_sessions and any("sub_requests" not in r for r in requests):
        raise SystemExit("--max-concurrent-sessions replays sessions only, and the "
                         "dataset has a flat request (a row without sub_requests). "
                         "Remove it, or run without the flag.")


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

def _load_dataset(path: Path, cap: int = 0) -> list[dict]:
    """Read a LLMServingSim-format JSONL workload: flat requests and sessions.

    Every call, flat or in a session, must carry ``input_tok_ids``; bench cannot
    tokenize on the fly because the dataset's tokenizer may differ from
    ``args.model``. ``cap`` counts lines, a session being one, as the
    simulator's ``--num-reqs`` does, and an empty session counts but yields
    nothing.

    Each row gets ``_id_base``, the first request id it owns, numbered as the
    simulator's router numbers them: in file order, a flat request taking one id
    and a session one per call. ``bench-<id>`` then names the same call on both
    sides. For a flat-only file that is just the row's position.
    """
    requests: list[dict] = []
    lines = 0
    next_id = 0
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            lines += 1
            calls = row.get("sub_requests")
            if calls is not None and not calls:
                if cap and lines >= cap:
                    break
                continue                # an empty session contributes nothing
            for call in (calls if calls is not None else [row]):
                if not call.get("input_tok_ids"):
                    raise ValueError(
                        f"Row missing input_tok_ids in {path}; regenerate the "
                        f"dataset with `python -m workloads.generators`."
                    )
            row["_id_base"] = next_id
            next_id += len(calls) if calls is not None else 1
            requests.append(row)
            if cap and lines >= cap:
                break
    return requests


# ---------------------------------------------------------------------------
# Async driver
# ---------------------------------------------------------------------------

async def _drive(args: argparse.Namespace, requests: list[dict], output_dir: Path) -> None:
    # Imports deferred so `validate` / `--help` works without vLLM installed.
    from vllm import AsyncEngineArgs, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.v1.engine.async_llm import AsyncLLM

    from bench.core.stat_logger import BenchStatLogger

    sessions = _has_sessions(requests)
    num_calls = sum(len(r["sub_requests"]) if "sub_requests" in r else 1 for r in requests)
    call_recorder = None

    # vLLM refuses routed-experts capture with pipeline parallelism; say so
    # before booting an engine rather than after.
    if args.record_routed_experts and args.pipeline_parallel_size > 1:
        raise SystemExit(
            "--record-routed-experts cannot run with pipeline parallelism: vLLM "
            "refuses enable_return_routed_experts at PP > 1. Routing depends on "
            "the tokens and weights, not the deployment, so capture it at PP 1.")
    routed_experts = {} if args.record_routed_experts else None
    gate_log = None
    if args.record_gate_stats:
        if not args.enforce_eager:
            raise SystemExit(
                "--record-gate-stats needs --enforce-eager: the source patch "
                "calls .unique() on the router's output, whose shape is "
                "data-dependent and cannot be captured into a cudagraph. The "
                "gate's top-k output does not depend on the execution mode, so "
                "the recorded curve still describes a compiled run."
            )
        gate_log = output_dir / "moe_activated.jsonl"
        gate_log.unlink(missing_ok=True)
        # Read by the patched select_experts inside the *worker* process, which
        # inherits this environment, so it has to be set before the engine boots.
        os.environ["VLLM_MOE_ACTIVATED_LOG"] = str(gate_log)

    observation_meta = {"step_audit": {
        "kind": "gate_observation",
        "end_to_end_control_eligible": False,
    }} if gate_log is not None else {}

    compilation_config = _bench_compilation_config()
    engine_args = AsyncEngineArgs(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        pipeline_parallel_size=args.pipeline_parallel_size,
        data_parallel_size=args.data_parallel_size,
        enable_expert_parallel=args.enable_expert_parallel,
        disable_custom_all_reduce=args.disable_custom_all_reduce,
        compilation_config=compilation_config,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_model_len=args.max_model_len,
        dtype=args.dtype,
        kv_cache_dtype=args.kv_cache_dtype,
        moe_backend=args.moe_backend,
        kv_cache_memory_bytes=args.kv_cache_memory_bytes,
        seed=args.seed,
        load_format=args.load_format,
        skip_tokenizer_init=args.skip_tokenizer_init,
        enforce_eager=args.enforce_eager,
        worker_extension_cls='bench.core.execution_metadata.ExecutionObserver',
        disable_log_stats=False,
        enable_return_routed_experts=args.record_routed_experts,
    )
    engine_kwargs_for_meta = _engine_kwargs_for_meta(engine_args)
    engine_kwargs_for_meta["compilation_config"] = _compilation_config_meta(compilation_config)

    ready_capture = ReadyResponseCapture()
    engine = None
    try:
        with log.stage("Booting AsyncLLM"):
            with log.capture_stdio():
                with ready_capture:
                    engine = AsyncLLM.from_engine_args(
                        engine_args, stat_loggers=[BenchStatLogger]
                    )
    except BaseException:
        if engine is not None:
            engine.shutdown()
        raise
    started_at = datetime.datetime.utcnow().isoformat() + "Z"
    try:
        execution = await capture_execution(engine)
        kernels = await capture_kernels(engine)
        memory = await capture_memory(engine)
    except BaseException:
        engine.shutdown()
        raise
    if execution.get('status') != 'observed':
        log.warning('Serving graph observation unavailable: %s', execution.get('reason'))
    if kernels.get('status') != 'observed':
        log.warning('Kernel backends unavailable: %s', kernels.get('reason'))
    if memory.get('status') != 'observed':
        log.warning('Worker memory terms unavailable: %s', memory.get('reason'))

    if args.resolve_only:
        # Snapshot before shutdown, with the startup callback already restored.
        try:
            resolved_config = _resolved_config(engine)
            kv_cache = _kv_cache_facts(engine, ready_capture)
        finally:
            engine.shutdown()
        recorder.write_meta(
            output_dir,
            model=args.model,
            vllm_version=_vllm_version(),
            engine_kwargs=engine_kwargs_for_meta,
            dataset_path=str(args.dataset),
            dataset_hash=_hash_file(Path(args.dataset)),
            num_requests=0,
            started_at=started_at,
            finished_at=datetime.datetime.utcnow().isoformat() + "Z",
            tick_seconds=args.tick_seconds,
            kv_cache=kv_cache,
            hardware=_hardware_facts(),
            resolved_config=resolved_config,
            execution=execution,
            kernels=kernels,
            memory=memory,
            resolve_only=True,
        )
        log.success("resolved config only -> %s  (num_gpu_blocks=%s)",
                    output_dir, kv_cache.get("num_gpu_blocks"))
        return

    try:
        # Persist boot-time capacity before any requests. An interrupted run
        # must not lose the facts needed to explain its memory conditions.
        try:
            resolved_config = _resolved_config(engine)
        except Exception as exc:
            log.warning("could not snapshot the resolved vLLM config: %s", exc)
            resolved_config = {}
        kv_cache = _kv_cache_facts(engine, ready_capture)
        recorder.write_engine_start(output_dir,
            model=args.model, started_at=started_at,
            dataset_path=str(args.dataset), dataset_hash=_hash_file(Path(args.dataset)),
            num_requests=num_calls,
            engine_kwargs=engine_kwargs_for_meta, kv_cache=kv_cache,
            resolved_config=resolved_config, execution=execution, kernels=kernels,
            memory=memory, **observation_meta)
        if gate_log is not None:
            gate_stats_mod.mark_phase(gate_log, "workload_start")
        with log.stage(f"Submitting {num_calls} requests"):
            if sessions:
                # Sessions are chains, so a call's start depends on the last one's
                # end; the recorder (the one bench serve uses) sees them all, with
                # the session and its cache hit, and writes requests.jsonl itself.
                call_recorder = CallRecorder(output_dir, include_ids=False)
                call_recorder.install(AsyncLLM)
                try:
                    await _replay_sessions(engine, requests, args.max_concurrent_sessions,
                                           SamplingParams, TokensPrompt, num_calls)
                finally:
                    call_recorder.close()
                records = None
            else:
                records = await _submit_all(
                    engine, requests, SamplingParams, TokensPrompt, routed_experts
                )
        if gate_log is not None:
            gate_stats_mod.mark_phase(gate_log, "workload_end")
    finally:
        with log.stage("Shutting AsyncLLM down"):
            engine.shutdown()

    finished_at = datetime.datetime.utcnow().isoformat() + "Z"

    # ------------------------------------------------------------------
    # Persist outputs.
    # ------------------------------------------------------------------
    # Check the routing capture before writing anything, so a run whose
    # routing is unusable never publishes a partial result.
    capture_meta = ({"routed_experts": _routed_experts_summary(routed_experts, records)}
                    if routed_experts is not None else {})
    recorder.write_meta(
        output_dir,
        model=args.model,
        vllm_version=_vllm_version(),
        engine_kwargs=engine_kwargs_for_meta,
        dataset_path=str(args.dataset),
        dataset_hash=_hash_file(Path(args.dataset)),
        num_requests=num_calls if records is None else len(records),
        started_at=started_at,
        finished_at=finished_at,
        tick_seconds=args.tick_seconds,
        # What vLLM resolved, not what we asked for: defaults filled in,
        # max_model_len inferred, num_gpu_blocks profiled. kv_cache is pulled
        # out with its observed scope: a client can sum several DP engines.
        # Capacity matching uses directly observed per-engine block counts.
        kv_cache=kv_cache,
        hardware=_hardware_facts(),
        resolved_config=resolved_config,
        execution=execution,
        kernels=kernels,
        memory=memory,
        **observation_meta,
        **capture_meta,
    )
    if records is not None:     # a session replay's recorder already wrote them
        recorder.write_requests(output_dir, records)
    if routed_experts is not None:
        _save_routed_experts(output_dir, routed_experts)
    header, rows = BenchStatLogger.downsample_to_csv_rows(args.tick_seconds)
    recorder.write_timeseries(output_dir, header, rows)

    if gate_log is not None:
        payload = gate_stats_mod.write(
            output_dir, gate_log, args.model, _num_experts(engine))
        if payload is None:
            log.warning(
                "--record-gate-stats: %s holds no usable row. Either this is "
                "a dense model, or the VLLM_MOE_ACTIVATED_LOG patch is not "
                "installed in this vLLM (scripts/docker-vllm.sh applies it). "
                "No gate_stats.json written -- the simulator will use its "
                "closed form, which is the documented fallback.", gate_log)
        else:
            log.success(
                "gate stats: %d calls over %d batch sizes -> %s",
                payload["n_calls"], len(payload["curve"]),
                output_dir / gate_stats_mod.FILENAME)

    log.success(
        "%d requests, %d timeseries rows -> %s",
        num_calls if records is None else len(records), len(rows), output_dir,
    )


async def _replay_sessions(engine, rows: list[dict], max_concurrent_sessions: int,
                           SamplingParams, TokensPrompt, num_calls: int) -> None:
    """Replay a workload of sessions (and flat requests, in the open loop).

    Each call goes out with its recorded prompt ids and its recorded output
    length pinned, as a flat request does. A session is a chain: call *j+1* is
    submitted ``tool_duration_ns`` after call *j* completes, the same rule the
    simulator's router applies, and carries the session id so the recorder can
    label it.

    Open loop (``max_concurrent_sessions == 0``): a row starts at its
    ``arrival_time_ns``. Closed loop: N workers take the sessions in file order,
    the way a harness with N threads does; a worker waits the session's
    ``setup_ns``, replays it, waits its ``teardown_ns`` and takes the next. That
    is the simulator's rule: a session starts at the previous one's completion
    plus its teardown plus its own setup, the first N at their setup.
    """
    loop = asyncio.get_event_loop()
    t0 = loop.time()

    with log.progress("Calls", total=num_calls) as bar:

        async def call(request_id: str, call_row: dict, session_id) -> None:
            # Strict replay, as for a flat request: ignore_eos blocks early
            # termination and min_tokens == max_tokens fixes the length.
            n_out = int(call_row["output_toks"])
            sp = SamplingParams(min_tokens=n_out, max_tokens=n_out,
                                ignore_eos=True, temperature=0.0)
            prompt = TokensPrompt(prompt_token_ids=list(call_row["input_tok_ids"]))
            kwargs = {} if session_id is None else {"session_id": session_id}
            async for _ in engine.generate(prompt, sp, request_id, **kwargs):
                pass
            bar.advance()

        async def session(row: dict) -> None:
            calls = row["sub_requests"]
            session_id = row.get("session_id", f"session_{row['_id_base']}")
            for j, call_row in enumerate(calls):
                await call(f"bench-{row['_id_base'] + j}", call_row, session_id)
                wait = int(call_row.get("tool_duration_ns", 0))
                if j + 1 < len(calls) and wait > 0:
                    await asyncio.sleep(wait / 1e9)

        async def open_loop(row: dict) -> None:
            delay = t0 + int(row["arrival_time_ns"]) / 1e9 - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)
            if "sub_requests" in row:
                await session(row)
            else:
                await call(f"bench-{row['_id_base']}", row, None)

        if not max_concurrent_sessions:
            await asyncio.gather(*(open_loop(r) for r in rows))
            return

        queue = collections.deque(rows)

        async def worker() -> None:
            while queue:
                row = queue.popleft()
                await asyncio.sleep(int(row.get("setup_ns", 0)) / 1e9)
                await session(row)
                await asyncio.sleep(int(row.get("teardown_ns", 0)) / 1e9)

        await asyncio.gather(*(worker() for _ in range(max_concurrent_sessions)))


async def _submit_all(engine, requests: list[dict], SamplingParams, TokensPrompt,
                      routed_experts: dict | None = None) -> list[dict]:
    """Schedule each request at its arrival offset, gather metrics.

    With ``routed_experts`` given, each finished request's routing array is
    kept there by request id. Only a reference is stored here: compression and
    file I/O wait until the engine has shut down, so they cannot delay the
    asyncio loop that paces arrivals.
    """
    loop = asyncio.get_event_loop()
    t0_loop = loop.time()
    completed = [0]  # boxed so the inner closure can mutate

    with log.progress("Requests", total=len(requests)) as bar:

        async def _one(idx: int, req: dict) -> dict:
            target = t0_loop + req["arrival_time_ns"] / 1e9
            delay = target - loop.time()
            if delay > 0:
                await asyncio.sleep(delay)

            # Strict replay: pin output length to whatever the dataset
            # recorded. ``ignore_eos`` blocks early termination; ``min_tokens``
            # blocks vLLM's async-scheduling early-exit (see vllm/v1/engine/
            # async_llm.py:async-scheduling block) so n_out is exactly fixed.
            n_out = int(req["output_toks"])
            sp = SamplingParams(
                min_tokens=n_out,
                max_tokens=n_out,
                ignore_eos=True,
                temperature=0.0,
            )
            prompt = TokensPrompt(prompt_token_ids=list(req["input_tok_ids"]))
            request_id = f"bench-{idx}"

            last_metrics = None
            routing = None
            async for output in engine.generate(prompt, sp, request_id):
                if output.metrics is not None:
                    last_metrics = output.metrics
                if routed_experts is not None and output.outputs:
                    # vLLM attaches the whole request's routing to its final output.
                    routing = output.outputs[0].routed_experts
            if routed_experts is not None:
                routed_experts[request_id] = routing

            completed[0] += 1
            bar.advance()
            return _record_from_metrics(idx, req, last_metrics)

        tasks = [asyncio.create_task(_one(i, r)) for i, r in enumerate(requests)]
        return await asyncio.gather(*tasks)


ROUTED_EXPERTS_FILE = "routed_experts.npz"


def _routed_experts_summary(routed: dict, records: list[dict]) -> dict:
    """Check every request's captured routing and describe it for meta.json.

    vLLM returns one array per request, ``[rows, layers, top_k]``: the top-k
    expert IDs of every token the model processed, at every decoder layer
    (dense layers stay zero). ``rows`` is prompt + output - 1, because the
    last sampled token is never fed back through the model.
    """
    if not records:
        raise RuntimeError("--record-routed-experts captured no requests")
    shape = dtype = None
    for record in records:
        array = routed.get(record["request_id"])
        if array is None:
            raise RuntimeError(
                f"vLLM returned no routed experts for {record['request_id']}; "
                "--record-routed-experts needs an MoE model")
        rows = int(record["input_toks"]) + int(record["output_toks"]) - 1
        if array.ndim != 3 or array.shape[0] != rows:
            raise RuntimeError(
                f"{record['request_id']}: routed experts {array.shape} do not cover "
                f"its {rows} processed tokens")
        if shape is None:
            shape, dtype = array.shape[1:], array.dtype
        elif array.shape[1:] != shape or array.dtype != dtype:
            raise RuntimeError("Requests disagree on routed-experts layers, top-k or dtype")
    return dict(file=ROUTED_EXPERTS_FILE, source="vllm enable_return_routed_experts",
                requests=len(records), layers=int(shape[0]), top_k=int(shape[1]),
                dtype=str(dtype), rows="input_toks + output_toks - 1",
                key="request_id")


def _save_routed_experts(output_dir: Path, routed: dict) -> None:
    """One compressed array per request, keyed by request id, after shutdown."""
    import numpy as np
    np.savez_compressed(output_dir / ROUTED_EXPERTS_FILE, **routed)


def _record_from_metrics(idx: int, req: dict, metrics) -> dict:
    """Project ``RequestStateStats`` onto our flat per-request schema."""
    if metrics is None:
        return {
            "request_id": f"bench-{idx}",
            "input_toks": int(req["input_toks"]),
            "output_toks": int(req["output_toks"]),
            "arrival_time": None,
            "queued_ts": None,
            "scheduled_ts": None,
            "first_token_ts": None,
            "last_token_ts": None,
        }
    return {
        "request_id": f"bench-{idx}",
        "input_toks": int(req["input_toks"]),
        "output_toks": int(req["output_toks"]),
        "arrival_time": getattr(metrics, "arrival_time", None),
        "queued_ts": getattr(metrics, "queued_ts", None),
        "scheduled_ts": getattr(metrics, "scheduled_ts", None),
        "first_token_ts": getattr(metrics, "first_token_ts", None),
        "last_token_ts": getattr(metrics, "last_token_ts", None),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _engine_kwargs_for_meta(engine_args) -> dict:
    fields = (
        "model", "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
        "enable_expert_parallel", "max_num_seqs", "max_num_batched_tokens",
        "disable_custom_all_reduce",
        "max_model_len", "dtype", "kv_cache_dtype", "kv_cache_memory_bytes", "seed", "load_format",
        # Recorded because it picks the MoE expert kernel the run executes,
        # which the profiled MoE tables must match.
        "moe_backend",
        # Recorded for the same reason load_format is: a run booted from a
        # tokenizer-less config directory should never be mistaken for one
        # booted from the real checkpoint.
        "skip_tokenizer_init",
        # Recorded because it changes what the run *is*: a compiled engine and
        # an eager one are two different ground truths, and only the eager one
        # is comparable with a profiled latency.
        "enforce_eager",
        # Recorded because the capture adds device copies and a per-step host
        # transfer to the run it observes.
        "enable_return_routed_experts",
    )
    return {k: getattr(engine_args, k, None) for k in fields}


# Values longer than this are recorded as a type tag instead, so one HF config
# object cannot bury the rest of meta.json.
_MAX_REPR = 200


def _normalize(value, depth: int = 0):
    """Reduce a config value to something JSON can hold.

    Scalars pass through. Enums become their value. Short flat containers are
    kept element-wise. Anything else -- an HF config object, a torch dtype, a
    callable -- becomes a ``"<type>"`` tag: the field is still recorded as
    present and resolved, without dragging its whole object graph into the file.
    """
    import enum

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, enum.Enum):
        return _normalize(value.value, depth + 1)
    if isinstance(value, (list, tuple, set, frozenset)):
        seq = list(value)
        if len(seq) > 64:
            return f"<{type(value).__name__} len={len(seq)}>"
        return [_normalize(v, depth + 1) for v in seq]
    if isinstance(value, dict):
        if len(value) > 64 or depth > 2:
            return f"<dict len={len(value)}>"
        return {str(k): _normalize(v, depth + 1) for k, v in value.items()}
    text = repr(value)
    if len(text) <= _MAX_REPR:
        return text
    return f"<{type(value).__name__}>"


def _config_fields(obj) -> dict:
    """Field name -> normalized value for one config object.

    vLLM's config classes are pydantic-decorated dataclasses, so try the
    dataclass field list first, then pydantic's, then fall back to __dict__.
    Order does not matter: the dict is sorted on the way out.
    """
    import dataclasses

    names: list[str] = []
    if dataclasses.is_dataclass(obj):
        names = [f.name for f in dataclasses.fields(obj)]
    elif hasattr(type(obj), "model_fields"):
        names = list(type(obj).model_fields)
    elif hasattr(obj, "__dict__"):
        names = list(vars(obj))
    out = {}
    for name in sorted(names):
        if name.startswith("_"):
            continue
        try:
            out[name] = _normalize(getattr(obj, name))
        except Exception as exc:                     # a property may raise
            out[name] = f"<unreadable: {type(exc).__name__}>"
    return out


def _resolved_config(engine) -> dict:
    """Snapshot vLLM's *resolved* configuration, one section per sub-config.

    Reads the engine's own ``VllmConfig`` after boot, so these are the values
    vLLM actually ran with rather than the arguments we asked for -- defaults
    filled in, ``max_model_len`` inferred, ``num_gpu_blocks`` profiled. Walks
    ``VllmConfig``'s field list rather than a hand-kept list of interesting
    knobs, so a vLLM upgrade that adds one shows up here on its own.
    """
    cfg = getattr(engine, "vllm_config", None)
    if cfg is None:
        return {}
    out = {}
    for name, sub in _config_fields(cfg).items():
        try:
            value = getattr(cfg, name)
        except Exception:
            continue
        if value is None or isinstance(value, (bool, int, float, str)):
            out[name] = sub                      # a scalar on VllmConfig itself
        else:
            fields = _config_fields(value)
            if name == "compilation_config":
                # This is an execution axis, not a verbose diagnostic list.
                # Preserve it even when there are more than 64 capture points.
                sizes = getattr(value, 'cudagraph_capture_sizes', None)
                if sizes is not None:
                    fields['cudagraph_capture_sizes'] = list(sizes)
                passes = getattr(value, "pass_config", None)
                if passes is not None:
                    fields["pass_config"] = _config_fields(passes)
            out[name] = fields if fields else sub
    return out


def _num_experts(engine) -> int:
    """The checkpoint's routed-expert count, whichever key it declares.

    The families disagree: Mixtral and Qwen3-MoE write ``num_local_experts`` /
    ``num_experts``, DeepSeek and GLM write ``n_routed_experts``. Recorded so a
    reader can refuse a curve measured on a different ``E`` -- the distinct
    count means nothing without it. 0 for a dense model, which is also what
    makes the aggregate come back empty.
    """
    try:
        cfg = engine.vllm_config.model_config.hf_config
    except AttributeError:
        return 0
    for holder in (getattr(cfg, "text_config", None), cfg):
        if holder is None:
            continue
        for key in ("n_routed_experts", "num_local_experts", "num_experts",
                    "moe_num_experts"):
            value = getattr(holder, key, None)
            if value:
                return int(value)
    return 0


def _kv_cache_facts(engine, ready_capture=None) -> dict:
    """Raw client cache fields, with separately qualified startup capacities.

    DP clients can sum engine counts. The legacy ``num_kv_tokens`` product is
    raw arithmetic, not verified aggregate capacity when block sizes differ.
    Only complete ``capacity.per_engine`` observations support matching an
    individual engine's block pool; unknown observations are not inferred.
    """
    capacity = (ready_capture or ReadyResponseCapture()).snapshot(engine)
    cfg = getattr(engine, "vllm_config", None)
    if cfg is None:
        return {"capacity": capacity}
    cache = getattr(cfg, "cache_config", None)
    if cache is None:
        return {"capacity": capacity}
    blocks = getattr(cache, "num_gpu_blocks", None)
    block_size = getattr(cache, "block_size", None)
    facts = {
        "num_gpu_blocks": blocks,
        "num_cpu_blocks": getattr(cache, "num_cpu_blocks", None),
        "block_size": block_size,
        "gpu_memory_utilization": getattr(cache, "gpu_memory_utilization", None),
        "enable_prefix_caching": getattr(cache, "enable_prefix_caching", None),
        "kv_cache_memory_bytes": getattr(cache, "kv_cache_memory_bytes", None),
        "capacity": capacity,
    }
    if isinstance(blocks, int) and isinstance(block_size, int):
        facts["num_kv_tokens"] = blocks * block_size
    return facts


def _hardware_facts() -> dict:
    """Which accelerator this ran on, for matching against profiler/perf/<hw>/."""
    facts = {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    facts["all_reduce_environment"] = {
        name: os.environ.get(name) for name in _ALL_REDUCE_ENV
    }
    try:
        if hasattr(os, "sched_getaffinity"):
            facts["cpu_affinity"] = sorted(os.sched_getaffinity(0))
        status = Path("/proc/self/status")
        if status.exists():
            for line in status.read_text().splitlines():
                if line.startswith("Mems_allowed_list:"):
                    facts["numa_mems_allowed"] = line.split(":", 1)[1].strip()
    except OSError as exc:
        facts["placement_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import torch
        facts["torch_version"] = torch.__version__
        facts["cuda_version"] = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            facts["device_count"] = torch.cuda.device_count()
            facts["device_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            facts["device_total_memory_bytes"] = props.total_memory
            facts["device_capability"] = f"{props.major}.{props.minor}"
            facts["device_uuid"] = str(getattr(props, "uuid", "unknown"))
    except Exception as exc:
        facts["error"] = f"{type(exc).__name__}: {exc}"
    return facts


def _vllm_version() -> str:
    try:
        import vllm
        return getattr(vllm, "__version__", "unknown")
    except Exception:
        return "unknown"


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
