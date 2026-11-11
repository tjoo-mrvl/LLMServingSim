---
sidebar_position: 5
title: Bench CLI
---

# `python -m bench` CLI flags

Complete reference for the vLLM benchmark harness. `bench` has three
subcommands: `run` replays a workload through real vLLM, `serve` serves a
model and records the calls a live harness makes, and `validate`
compares a finished run against simulator output.

`run` and `serve` need the **vLLM GPU environment** (`scripts/docker-vllm.sh`); see
**[Installation → vLLM environment](/docs/getting-started/installation/vllm)**.
`validate` only reads recorded files and runs on CPU in the simulator
environment. It neither starts a vLLM engine nor requires a GPU.

For the resulting accuracy numbers, see
**[Validation](/docs/validation)**.

The `bench/examples/run.sh` and `validate.sh` wrappers discover stored example
configs under `bench/examples/*/*/config.json`. With no example argument they
include diagnostic configs as well as headline benchmarks. Reproduction uses
`BLOCK_SIZE` if set, otherwise the recorded `kv_cache.block_size`; absent
metadata leaves the simulator's block-size resolution in control.

## `python -m bench run`

Strict replay: the runner reads a LLMServingSim-format JSONL workload
— the same format `python -m workloads.generators` emits and
`python -m serving --dataset` consumes — and pins every request's
`input_tok_ids` and `output_toks` via
`SamplingParams(min_tokens=N, max_tokens=N, ignore_eos=True)`. The
vLLM run therefore processes exactly the prompts the simulator sees,
in the same order.

Every call, flat or in a session, needs nonempty `input_tok_ids`; count-only
requests cannot be tokenized by this runner. Flat rows go out at their
`arrival_time_ns`. **Session rows** (`sub_requests`) are replayed as chains:
each call is submitted `tool_duration_ns` after the previous one completes, the
rule the simulator's router applies, and carries its session id.
`--max-concurrent-sessions N` runs a closed loop (below). With sessions,
`--num-reqs` counts lines, a session being one, and `bench-<id>` numbers calls as
the simulator does (file order, one id per call), so both sides name the same call.
Replaying a captured workload with the same waits and the same number of sessions
at once as the simulation is a like-for-like comparison, including whole-session
time. Match the execution mode too: a graph-mode capture replayed `--enforce-eager`
is slower per call.

### Required

| Flag | Type | Description |
| --- | --- | --- |
| `--model` | string | HF model id or local model directory, passed verbatim to `vllm.AsyncLLM`. The default loader reads checkpoint weights; `--load-format dummy` instead initializes random weights for diagnostics |
| `--dataset` | path | LLMServingSim-format JSONL, every call with nonempty `input_tok_ids`; flat rows and session rows are both replayed. See **[Workloads → JSONL format](/docs/workloads/jsonl-format)** |
| `--output-dir` | path | Where to write `meta.json` / `requests.jsonl` / `timeseries.csv`. Conventionally `bench/results/<run_id>/` |

### Parallelism

These are vLLM's own engine arguments, forwarded unchanged. They are
the bench-side counterpart of a cluster config's `tp_size` / `ep_size`
/ `dp_group`.

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--tensor-parallel-size` | int | `1` | vLLM `tensor_parallel_size` |
| `--data-parallel-size` | int | `1` | vLLM `data_parallel_size` (DP across engines) |
| `--enable-expert-parallel` | flag | off | vLLM `enable_expert_parallel`, for MoE models |
| `--disable-custom-all-reduce` | flag | off | Disable vLLM custom all-reduce explicitly; other optimized or fused communication paths remain available |

Communication backend selection defaults to vLLM's own choice, **not NCCL-only**.
The runner preserves caller environment values. Separately, it retains
`compilation_config.pass_config.fuse_allreduce_rms=False` and
`fuse_gemm_comms=False`, keeping the benchmark's separate compute/communication
decomposition. vLLM 0.33 has no `fuse_gemm_comms`, so a 0.33 run sets and
records `fuse_allreduce_rms` alone. Ordinary compute compilation and CUDA graphs stay enabled.
These two compiler switches do not disable model-native fused implementations.
`--disable-custom-all-reduce` disables only vLLM custom all-reduce; FlashInfer,
symmetric-memory or model-native fused paths may still run. Do not use that flag
alone as proof of an NCCL-only recording. The `bench.sh` equivalent is
`DISABLE_CUSTOM_ALL_REDUCE=1` (default `0`).

`meta.json` and `engine_start.json` record the custom-all-reduce argument and
the two compilation overrides under `engine_kwargs`, and resolved
parallel/compiler settings under `resolved_config`. `meta.json` also records
the inherited `VLLM_ALLREDUCE_USE_FLASHINFER`,
`VLLM_ALLREDUCE_USE_SYMM_MEM` and `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` values
under `hardware.all_reduce_environment`. A null value means unset: the installed
vLLM resolves its default. These settings describe configuration, not a measured
per-collective dispatch trace; check runtime backend selection when establishing
a communication baseline. Preserve each reference's recorded backend settings;
a custom-all-reduce-disabled reference must not be relabelled as a measurement
of default backend selection. TP1 does not exercise the TP custom-all-reduce path.

### Scheduler and precision

Match these to the simulator run you intend to compare against, or the
comparison is not apples-to-apples.

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--max-num-seqs` | int | `128` | vLLM `max_num_seqs`, the per-engine running cap |
| `--max-num-batched-tokens` | int | `2048` | vLLM `max_num_batched_tokens` |
| `--max-model-len` | int | `None` | vLLM `max_model_len`. `None` uses the model's own maximum |
| `--dtype` | string | `bfloat16` | Model dtype |
| `--kv-cache-dtype` | string | `auto` | vLLM `kv_cache_dtype` |
| `--moe-backend` | string | `auto` | vLLM `moe_backend`, the MoE expert kernel, such as `triton`; `auto` lets vLLM choose. vLLM checks the value when the engine boots. Recorded under `engine_kwargs` in `meta.json`; match it to the profiled MoE tables, which record a non-auto value in their contracts |
| `--kv-cache-memory-bytes` | int | `None` | Explicit per-GPU KV cache budget for capacity-matched controls. `None` retains automatic memory profiling. Verify complete `kv_cache.capacity.per_engine` observations; equal utilization does not guarantee equal blocks, and a DP client scalar can be an aggregate |
| `--seed` | int | `42` | Sampling seed |
| `--load-format` | string | `auto` | vLLM `load_format`. `dummy` skips checkpoint reads and initializes random weights. For dense models, fixed-input/fixed-output-length replay makes this useful for controlled performance diagnostics, not automatically interchangeable end-to-end truth. Verify the resolved backend and KV block count on every boot. MoE routing can depend on real weights and activations, so dummy weights need a separate routing control. The load format is recorded in `meta.json` |
| `--skip-tokenizer-init` | flag | off | Boot without loading a tokenizer; replay supplies token IDs directly. For a local config-only diagnostic, create a separate model directory containing `config.json`, pass that directory as `--model`, and use `--load-format dummy`. The benchmark does not materialize the repository's named JSON files into that layout for you. Real-weight runs still require checkpoint weights |
| `--enforce-eager` | flag | off | Run vLLM eager, with `torch.compile` and CUDA graphs off. Leave it off when comparing with the default compiled target. An eager reference helps isolate execution-mode effects because ordinary layerwise acquisition requires module boundaries, while native MoE component tables can include graph timings. Record and match the target mode; graph padding alone does not reproduce graph kernel fusion. Saved in `meta.json` |
| `--record-gate-stats` | flag | off | Observe distinct-expert counts between explicit workload start/end markers and write `gate_stats.json` for `--expert-routing-policy CUSTOM`. Concentrated routing is retained; counts do not identify warmup. Requires the `VLLM_MOE_ACTIVATED_LOG` source patch from `scripts/docker-vllm.sh` and **`--enforce-eager`**, because `.unique()` is not graph-capturable. The curve describes the recorded weights and inputs, not all deployments. Instrumented latency is marked diagnostic and rejected by `bench validate`. Dense models produce no curve and warn |
| `--record-routed-experts` | flag | off | Save each request's routing to `routed_experts.npz` through vLLM's own `enable_return_routed_experts` capture: one array per `request_id`, `[input_toks + output_toks - 1, layers, top_k]`, the top-k expert IDs of every token the model processed (the last sampled token never enters it; dense layers stay zero). Works with CUDA graphs; needs Model Runner V2 and prefix caching, and vLLM refuses it at PP > 1 or with a Nixl P/D connector. Routing depends on the tokens and weights, up to numerical differences between kernels, rather than the deployment. Described under `routed_experts` in `meta.json`; the simulator replays it with [`--expert-routing-policy CAPTURED`](/docs/simulator/moe-expert-routing). MoE models only |
| `--resolve-only` | flag | off | Boot the engine, write resolved settings and KV capacity metadata, then exit without replay. Match complete per-engine observations to simulator instances; the raw DP client count need not describe one engine. Dummy loading avoids checkpoint reads but does not certify a real-weight capacity. No `requests.jsonl` or `timeseries.csv` is written |

A `--record-routed-experts` run is not marked diagnostic. The capture adds a
device copy per MoE layer and a host transfer per step; in an A10G test with a
small MoE model it moved mean TTFT, TPOT and request latency by under 1%, well
inside run-to-run variation. Compare a capture run with an uninstrumented run
on the target hardware before using it as the latency reference.

:::note[Defaults differ from `python -m serving`]
`bench run` defaults `--dtype` to `bfloat16` outright, where the
simulator resolves it from the model config's `torch_dtype`. `bench`
also has no `--block-size`: vLLM picks the KV block size itself, and
values it settled on are recorded in `meta.json`. For new DP runs use the
corresponding complete `kv_cache.capacity.per_engine` entry, including its
block size. Historical single-engine references retain `kv_cache.block_size`.
Pass the matched value to the simulator as `--block-size` or an instance override.
:::

The benchmark CLI does not expose every vLLM engine option. In particular,
`gpu_memory_utilization` inherits the installed vLLM default; there is no
`--gpu-memory-utilization` flag. The committed RTXPRO6000 references record
0.92, so invoking the current wrapper is not an exact reconstruction of their
settings. Verify effective settings and observed KV capacity for every new
reference, including when using an explicit `--kv-cache-memory-bytes` budget.

### Workload and output

Normal serving runs save `engine_start.json` before submitting requests,
including workload identity, resolved settings and KV capacity. This is not a
completion marker. Use a fresh output directory: an existing startup snapshot
is not overwritten. Final results require `meta.json`, `requests.jsonl` and
`timeseries.csv`; resolved settings are captured while the engine is still alive.

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--num-reqs` | int | `0` | Cap on dataset lines taken (a session is one line). `0` = replay all |
| `--max-concurrent-sessions` | int | `0` | **Closed loop**, as the simulator's flag of the same name: at most N sessions at once. N workers take the sessions in file order; each waits the session's `setup_ns`, replays it, waits its `teardown_ns`, and takes the next. A session's `arrival_time_ns` is not used and a flat row in the dataset is an error. `0`: each session starts at its `arrival_time_ns` |
| `--tick-seconds` | float | `1.0` | Stat-logger downsample interval, i.e. row spacing in `timeseries.csv`. Matches the simulator's `--log-interval` |
| `--log-level` | choice | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

### Output

```
<output-dir>/
  engine_start.json  normal replay startup snapshot, written before submission;
                     not a completion marker
  meta.json          run metadata plus what vLLM *resolved*: kv_cache
                     (num_gpu_blocks, block_size, num_kv_tokens,
                     gpu_memory_utilization, qualified capacity), hardware (device name,
                     total memory, UUID, CPU affinity, allowed NUMA nodes,
                     CUDA / torch versions), and
                     resolved_config -- the whole VllmConfig, one key
                     per sub-config; execution -- effective worker graph
                     policy after capture, or unknown with a reason;
                     kernels -- attention backends and MoE kernel classes
                     the workers' models hold, or unknown with a reason;
                     memory -- each worker's memory accounting from vLLM
                     (weights, consumed memory, activation peak, CUDA graph
                     estimate, KV budget), or unknown with a reason
  requests.jsonl     per request: request_id, input_toks, output_toks,
                     arrival_time, queued_ts, scheduled_ts,
                     first_token_ts, last_token_ts
  timeseries.csv     per tick: t, prompt_throughput,
                     prompt_compute_throughput, prompt_cached_throughput,
                     gen_throughput, running, waiting, preempted, kv_cache_pct
  gate_stats.json    --record-gate-stats only: the measured curve
                     (tokens -> mean distinct experts, samples) plus
                     model / num_experts / num_experts_per_tok, so a
                     reader can refuse a curve from another checkpoint
  moe_activated.jsonl  --record-gate-stats only: phase markers and raw per-call log
                     gate_stats.json was reduced from
  routed_experts.npz --record-routed-experts only: per request_id, the top-k
                     expert IDs of every processed token at every layer
```

`preempted` counts preemption events during the tick, summed over DP engines.
The prompt compute/cache throughput columns distinguish computed prompt tokens
from prefix-cache hits. Older recordings can omit these three columns; inspect
the CSV header before using them.

### Serving graph metadata

After startup and before request submission, a read-only worker RPC observes
the effective graph mode and complete FULL/PIECEWISE capture grids, along with
model, device, precision and deployment scope. All TP/PP/DP ranks must agree;
the DP client is queried per engine to retain every response. Unsupported or
incomplete observations remain `unknown` without failing the benchmark.
Frontend `resolved_config.compilation_config.cudagraph_capture_sizes` also keeps
its full list, but a requested list is not evidence of completed worker capture.
Use [profiler import-execution](/docs/profiler/output-bundle#serving_execution)
to explicitly attach a compatible observation to a profile bundle. It changes
neither recorded timings nor the profiler's acquisition mode.

### Kernel metadata

At the same point, a second read-only worker RPC records `kernels`: each
attention-like layer class (`MLAAttention`, `Attention`, Mamba-style layers)
with the backend it resolved to, draft layers marked, and each MoE layer's
quant method, experts class and prepare/finalize class. Entries are unique
across layers and workers. It is read independently of the graph observation,
which refuses runners and features it does not model. If any worker cannot be
read, or the DP client returns fewer workers than the deployment has, the record
is `unknown` with a reason. `bench validate` compares it with the profile the
simulation read.

### Memory metadata

A third read-only worker RPC records `memory`: for every worker, in global
rank order, the terms vLLM's `determine_available_memory` computed the KV
cache budget from, under vLLM's own names. They are the same in vLLM 0.31 and
0.33.

| Field | Meaning |
| --- | --- |
| `rank`, `dp_rank`, `pp_rank`, `tp_rank` | The worker's global rank and its rank in each parallel group |
| `gpu_memory_utilization`, `kv_cache_memory_bytes` | The cache settings the worker read |
| `init_snapshot` | `total_memory` and `free_memory` of the device when the worker started, before it loaded the model |
| `requested_memory` | `ceil(total_memory * gpu_memory_utilization)` |
| `model_memory_usage` | Memory the weights took while loading |
| `total_consumed` | Free memory the worker used from `init_snapshot` until after its profiling forward: the weights, memory outside PyTorch, and PyTorch buffers that stay allocated |
| `peak_activation_memory` | The profiling forward's transient peak above what stays allocated, plus `cudagraph_memory_estimate` when `cudagraph_memory_estimate_applied` |
| `cudagraph_memory_estimate` | vLLM's estimate of the CUDA graph pool, made before capture |
| `cudagraph_memory_estimate_applied` | `VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS`, on by default |
| `available_kv_cache_memory_bytes` | `requested_memory - total_consumed - peak_activation_memory`: the budget the worker's KV cache blocks are cut from |

With `--kv-cache-memory-bytes`, vLLM skips its memory profiling, so the four
profiled terms are `null`. These are vLLM's own accounting, read once after
startup; nothing is measured and nothing reads them as an input. They show what
a calibrated simulator `mem_util` absorbs; see
[Cluster config → Nested memory utilization override](/docs/reference/cluster-config#nested-memory-utilization-override).
If any worker cannot be read, the record is `unknown` with a reason, as for
`kernels`.

### KV capacity metadata

`kv_cache.capacity` schema 1 qualifies the preserved raw client fields. On the
reviewed vLLM 0.31 startup path, `num_gpu_blocks` sums the connected DP engines
and `block_size` is the last engine's READY value. The legacy `num_kv_tokens`
product is arithmetic, not a general aggregate token capacity.

When `capacity.status` is `complete`, `capacity.per_engine` contains directly
observed DP ranks, scheduler block counts, block sizes, native token capacities
and parallelism. Match each simulator instance to its rank; do not divide a
client total by DP or assume equal hardware guarantees equal budgets. These are
scheduler-pool counts, not tensor traffic or physical per-GPU memory measurements.
The simulator does not model the activation peak, so equal `mem_util` values do
not ensure equal capacity; see **[KV cache and memory](/docs/simulator/scheduling/kv-cache-and-memory)**.

The observer retains bounded native READY payloads only while `AsyncLLM`
constructs, restoring its callback before decoding or request submission. No
worker RPC or request instrumentation is added. Unsupported callback/response
APIs, replaced callbacks, client/topology mismatches and incomplete observations
produce `status: unknown`, `per_engine: null` and a reason. The observer records
the runtime version, callback signature and response fields; exact version equality
is not an admission requirement. Resolve-only
uses the same contract. Startup facts do not track later elastic changes;
historical runs keep their original fields and recorded-version semantics.

A single-engine run (`capacity.configured_dp_size: 1`) records
`status: unknown` with "external, local-only, offline or dynamic topology is
unsupported". vLLM sets the local DP rank of every single-engine deployment,
and the observer refuses any run where it is set. vLLM adds the READY counts of
the engines it is connected to, and here there is one, so the raw
`kv_cache.num_gpu_blocks` is that engine's own block count.

The dataset is never modified — generation lives in
`workloads/generators`.

## `python -m bench serve`

Agent benchmarks such as BFCL and OSWorld are Python harnesses that talk to
an OpenAI-compatible server and choose each request from the last answer, so
their traffic cannot be replayed from a file; it has to be captured while they
run. `bench serve` serves vLLM's own API server on the engine `bench run`
builds (same compilation settings, stat logger, KV-capacity, `execution`,
`kernels` and `memory` records) and records every call on `AsyncLLM.generate`, the method all
the server's handlers end in. The prompt is then already token ids, the session id
has already been read from the `X-Session-ID` header (or the `session_id` request
field), and the outputs are the engine's own: the harness needs no
`return_token_ids` flag and sees nothing different.

```bash
python3 -m bench serve --model /data/DeepSeek-R1 \
    --served-model-name deepseek-ai/DeepSeek-R1 \
    --tensor-parallel-size 8 --enable-expert-parallel \
    --max-num-batched-tokens 16384 --max-num-seqs 512 \
    --port 8000 --output-dir bench/results/bfcl-multi-turn
```

Stop it with Ctrl-C or SIGTERM: vLLM drains the engine, then the files are
written.

### Flags

`bench serve` takes **vLLM's `serve` flags unchanged** (it builds on vLLM's own
parser): `--model` or a positional model, the parallelism and scheduler flags,
`--moe-backend`, `--served-model-name`, `--reasoning-parser`, `--host`, `--port`
and the rest. Its defaults match `bench run` (`--seed 42`, `--dtype bfloat16`).
Pass the limits explicitly, because vLLM's own server defaults differ from
`bench run`'s. `engine_kwargs` records the same fields as `bench run`'s,
including `moe_backend`.

| Bench flag | Default | Notes |
| --- | --- | --- |
| `--output-dir` | required | A new directory; an existing capture is never overwritten |
| `--tick-seconds` | `1.0` | `timeseries.csv` row spacing, as for `run` |
| `--record-steps` | off | Also write `steps.jsonl`, every engine step. Turns on vLLM's `enable_logging_iteration_details`, which changes the engine configuration, so compare a run with and without it before treating its latencies as a reference |
| `--bench-log-level` | `INFO` | bench's own log level; vLLM's is `VLLM_LOGGING_LEVEL` |

`--compilation-config` is replaced by the settings `run` uses (`fuse_allreduce_rms`
off, and `fuse_gemm_comms` where vLLM still has it) with a warning, `--worker-extension-cls` must be left
unset, and `--disable-log-stats`, `--headless`, `--grpc` and
`--enable-return-routed-experts` are refused. `--host` defaults to vLLM's (every
interface); use `--host 127.0.0.1` when the harness runs in the same container.

### Output

```text
<output-dir>/
├── engine_start.json   resolved engine settings and KV capacity, before any call
├── calls.jsonl         one line per call
├── requests.jsonl      the same calls in bench run's schema, for bench validate
├── timeseries.csv      per-tick running/waiting/KV/throughput
├── steps.jsonl         --record-steps only
└── meta.json           written last; `serve` holds the server settings and call counts
```

| `calls.jsonl` field | Meaning |
| --- | --- |
| `request_id` | The engine request id (vLLM's `cmpl-` / `chatcmpl-` id, plus `X-Request-Id` when sent) |
| `session_id`, `call_index` | The `X-Session-ID` and the call's position within it, in the order calls reached the engine; both `null` for a call without a session |
| `input_toks`, `output_toks`, `input_tok_ids`, `output_tok_ids` | The exact prompt and generated ids and their lengths. Prompt lengths agree with `usage.prompt_tokens` |
| `max_tokens`, `finish_reason` | The output cap the client asked for, and why generation ended (`stop`, `length`) |
| `status` | `finished`, `aborted` (the client went away) or `error` |
| `cached_tokens` | vLLM's `num_cached_tokens`: prompt tokens served from the prefix cache at the call's first scheduling |
| `preemptions` | `RequestStateStats.num_preemptions` |
| `arrival_time`, `queued_ts`, `scheduled_ts`, `first_token_ts`, `last_token_ts` | The five timestamps `validate` uses: `arrival_time` is the front end's wall clock, the rest the engine's monotonic clock |
| `submit_wall`, `done_wall` | Wall-clock time `generate` was entered and left, for lining a call up with a harness log |

Each line is written as its call finishes, so a killed run keeps what it had
and the token ids are not held in memory. `steps.jsonl` has vLLM's
`SchedulerIterationDetails` per step (iteration index, prefill and decode requests
and tokens, `elapsed_ms`) with the running/waiting/KV state at that step.
`elapsed_ms` is how long the engine core waited for the step's model result: it
leaves out scheduling and output processing, and with async scheduling it can be
shorter than the batch's device time. On a fixed load, `--record-steps` on or off
changed the wall time by less than the run-to-run spread. `bench serve` depends on
vLLM's internal API-server modules (`vllm.entrypoints.launchers`; 0.33 moved the
serve-argument helpers to `vllm.entrypoints.common`), which move between releases.
It runs on 0.31 and 0.33.

## Harness launchers: `bench.harness`

BFCL and OSWorld run unmodified, each in its own pinned environment
(`bench/harness/setup.sh bfcl|osworld`, under `.venv-harness/`). Their launchers
patch the harness in memory and then run its real command line, so every request
carries `X-Session-ID` (the task id) and `X-Request-Id` (the task id and call
number), and the run writes `tasks.jsonl` (one line per task: `session_id`,
`start_wall`, `end_wall`, calls made, `status`) and `harness.json` (harness version,
arguments) next to `calls.jsonl`. Both files are created exclusively. The converter
`python -m workloads.generators capture` reads `tasks.jsonl` for a session's setup
and teardown. Run from the repository root; the harness's own arguments follow `--`.

```bash
.venv-harness/bfcl/bin/python -m bench.harness.bfcl \
    --tasks-log bench/results/bfcl-multi-turn/tasks.jsonl \
    --server-url http://localhost:8000/v1 -- \
    generate --model deepseek-ai/DeepSeek-R1 --test-category multi_turn \
    --temperature 0.6 --skip-server-setup --num-threads 100

.venv-harness/osworld/bin/python -m bench.harness.osworld \
    --osworld-dir .venv-harness/OSWorld --tasks-log bench/results/osworld-calc/tasks.jsonl \
    --server-url http://localhost:8000/v1 --served-model-name deepseek-ai/DeepSeek-R1 --qemu -- \
    scripts/python/run_multienv.py --num_envs 8 --model gpt-deepseek-r1 --provider_name docker \
    --observation_type a11y_tree --domain libreoffice_calc --sleep_after_execution 3 \
    --temperature 0.6 --top_p 0.95 --max_tokens 32768
```

| Launcher flag | Applies to | Notes |
| --- | --- | --- |
| `--tasks-log` | both | Required. A new file; put it in the `bench serve` output directory. `harness.json` is written beside it |
| `--server-url` | both | The `bench serve` endpoint. BFCL: sets `REMOTE_OPENAI_BASE_URL`; OSWorld: `OPENAI_BASE_URL`. Without it the harness's own variables apply |
| `--project-root` | `bfcl` | BFCL's `result/`, `score/` and `.env` directory (`BFCL_PROJECT_ROOT`). Default: `$BFCL_PROJECT_ROOT`, else `<tasks-log dir>/bfcl-project` |
| `--osworld-dir` | `osworld` | Required. The OSWorld checkout; the script runs in it |
| `--served-model-name` | `osworld` | The model name to send instead of OSWorld's `--model` |
| `--qemu` | `osworld` | Replace the `docker` provider with `bench.harness.qemu_provider` |

**BFCL.** One class-level wrapper opens the task (`OSSHandler.inference`, one task per
worker thread) and one adds the headers (`Completions.create`, the call every local
handler makes), so it works for any local handler and category. Prompts, sampling,
the 4096-token output cap and the 100-thread default stay BFCL's. BFCL sends the model
id of its registry (or the path given to `--local-model-path`): serve under that name.
`web_search` needs `SERPAPI_API_KEY`, in the shell or in the `.env` of the project
root, which BFCL loads with `override=True`. The launcher warns when a task made no
call through the wrapper, which means a handler that does not use `completions.create`.

**OSWorld.** The script runs as `__main__` after three patches that its forked worker
processes inherit: the task wrapper (`lib_run_single.run_single_example`, the example
id is the session), the headers and the null-reply mapping on `PromptAgent.call_llm`,
and, with `--qemu`, the provider swap. OSWorld's agent honours `OPENAI_BASE_URL`
only for a model name starting with `gpt`, hence `--model gpt-...` with
`--served-model-name` for the real name. `--sleep_after_execution` is part of every
measured gap; OSWorld's default is 0, and 3 is what `--tool-gap osworld-fixed`
assumes.

**`qemu_provider`** starts `qemu-system-x86_64` for each VM on a copy-on-write overlay
of the shared `Ubuntu.qcow2` that OSWorld's own manager downloads (11.4 GiB zipped,
22.8 GiB unpacked, in `docker_vm_data/` of the OSWorld directory; unpacking needs
both). Networking is QEMU's user mode, forwarding the guest's ports 5000 (server),
9222 (Chrome) and 8080 (VLC), so it needs neither a container runtime nor
`NET_ADMIN`. It uses KVM when `/dev/kvm` is usable and software emulation otherwise
(boot timeout 300 s and 1800 s). Settings come from `OSWORLD_QEMU_CPUS` (4),
`OSWORLD_QEMU_MEM` (4G), `OSWORLD_QEMU_ACCEL` (`auto`, `kvm`, `tcg`),
`OSWORLD_QEMU_BOOT_TIMEOUT`, `OSWORLD_QEMU_DIR` and `OSWORLD_QEMU_BIN`. Booting the
OSWorld image under it has not been exercised yet; the launch, port allocation for
several VMs at once, readiness timeout and cleanup have, on an empty disk under
software emulation.

## `python -m bench validate`

Initialization-only, explicitly aborted and known paced, synchronized or failed
diagnostic runs are rejected as end-to-end ground truth. Legacy directories
without metadata remain readable when their request and timeseries files exist.

Loads the bench artifacts plus the simulator's per-request CSV and log
for the same workload, derives TTFT / TPOT / end-to-end latency on both
sides under matched definitions, and writes plots and a numeric summary
into a subdirectory of the bench run.

### Required

| Flag | Type | Description |
| --- | --- | --- |
| `--bench-dir` | path | A finished `bench run` or `bench serve` output directory |
| `--sim-csv` | path | Simulator per-request CSV, i.e. whatever you passed to `python -m serving --output` |
| `--sim-log` | path | Simulator log, parsed for per-tick running / waiting counts. Capture it by redirecting the simulator's stdout |

### Optional

| Flag | Type | Default | Description |
| --- | --- | --- | --- |
| `--output-subdir` | string | `validation` | Subdirectory under `--bench-dir` for plots and summary |
| `--cluster-config` | path | the sim log's `Cluster config` line | Cluster config the simulation ran. Its hardware/model pairs name the profile bundles for the kernel check below |
| `--prefix` | string | `""` | Filename prefix for the generated files |
| `--title` | string | `vLLM vs LLMServingSim` | Plot title suffix |
| `--no-session-makespan` | flag | off | With sessions, compare calls but not whole-session times (see Sessions) |
| `--log-level` | choice | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

### Sessions

When the bench directory has a `calls.jsonl` with sessions (a `bench serve`
capture, or a `bench run` replay of sessions) **and** the simulator's CSV has the
session columns, the summary gains a **Sessions** section and the output a
`sessions.png`. A run without sessions gets neither and its summary is unchanged.
The simulator replays the captured calls, so every call has a twin, and the two
sides are joined on `(session id, call index)`: `session_id` and `call_index` in
vLLM's `calls.jsonl`, `session id` and `sub_request_index` in the simulator's CSV.

- **Per call, paired:** the TTFT error (simulated minus vLLM), signed in ms and as
  a percent of vLLM; vLLM's `num_cached_tokens` against the simulator's cached
  tokens, summed and as the share of calls where they are equal, the most direct
  check of the simulator's cache model; and the preemptions.
- **Per session:** first call to last, split into LLM time and tool-wait time,
  defined the same way on both sides, so `makespan = LLM time + tool time`, with
  the makespan error in percent.

Calls that finished on one side only, and sessions whose calls differ between the
sides, are counted and left out. Nothing is fitted.

Whole-session times are comparable only when the real run waited as long as the
simulator was told to: a BFCL capture (measured waits), or any replay (the same
waits by construction). An OSWorld capture, simulated with OSWorld's fixed waits
because its VMs ran without KVM, is compared per call with `--no-session-makespan`;
compare its replay, run with the same waits and `--max-concurrent-sessions`, for
whole-session times.

### Kernel check

Before plotting, the run's `kernels` record is compared with the profile bundle
the simulator reads for each hardware/model pair in the cluster config:

- **Attention**: the backend of each attention-like layer class at the run's TP,
  against the bundle's `engine_resolved.per_tp[tp].attention_backends`. Draft
  layers are left out, since the profile's main engine builds no speculator.
- **MoE**: the experts class each MoE layer ran, against the
  `expert_region.expert_class` of every native component contract whose target
  matches the run's TP, DP and EP.

Class names are compared without their module paths. A difference is logged as a
warning: the simulated latencies then describe kernels the benchmark did not run.
It changes no plot or summary. A run without `kernels`, a bundle profiled before
`attention_backends` existed, or a deployment without a native MoE contract is
skipped with an info line.

### Output

```
<bench-dir>/<output-subdir>/
  <prefix>_throughput.png     prompt + generation throughput, both sides
  <prefix>_requests.png       running / waiting counts over time
  <prefix>_latency.png        TTFT / TPOT / latency CDFs
  <prefix>_summary.txt        mean and P50 / P90 / P95 / P99 per metric, with diff%;
                              a Sessions section for session workloads
  <prefix>_sessions.png       session workloads only: paired TTFT, cached tokens, makespan
```

### Matched metric definitions

Both sides compute the same three quantities from aligned reference points.
Here `arrival` is the dataset arrival converted from epoch seconds to the
engine's monotonic clock domain, not raw `arrival_time` or `queued_ts`.
Use the validator rather than subtracting mixed-clock timestamps manually;
see [metric definitions](/docs/validation#metric-definitions).

| Metric | Definition |
| --- | --- |
| TTFT | `first_token_ts - arrival` (queueing included) |
| TPOT | `(last_token_ts - first_token_ts) / (output_toks - 1)`, only when `output_toks > 1` |
| Latency | `last_token_ts - arrival` |

The simulator's CSV exposes `arrival`, `end_time`, and a per-token ITL
list directly; bench derives the same fields from vLLM's
`RequestStateStats`.

:::caution[`prompt_throughput` is not comparable tick-for-tick]
vLLM counts a prompt once, at prefill completion, so its
`prompt_throughput` series cannot show preemption and recomputation.
The simulator's per-tick prompt tokens can. Compare the per-request
metrics above, and read the throughput plots as shape rather than as
matched values.
:::

## Shell wrappers

Two shell wrappers set the flags for you. Run `bench.sh` in the vLLM GPU
environment and `validate.sh` in the CPU simulator environment. Both can be
edited in place or driven by environment variables.

### `bench/bench.sh`

Every knob is an environment variable with a default:

```bash
MODEL=Qwen/Qwen3-32B \
DATASET=workloads/sharegpt-qwen3-32b-300-sps10.jsonl \
TP=2 DP=1 EXPERT_PARALLEL=0 \
MAX_NUM_SEQS=128 MAX_NUM_BATCHED_TOKENS=2048 \
./bench/bench.sh
```

| Variable | Flag it sets | Default |
| --- | --- | --- |
| `MODEL` | `--model` | `Qwen/Qwen3-32B` |
| `DATASET` | `--dataset` | `workloads/sharegpt-qwen3-32b-300-sps10.jsonl` |
| `RUN_ID` | (names the output dir) | `$(date +%Y%m%d-%H%M%S)` |
| `OUTPUT_DIR` | `--output-dir` | `bench/results/$RUN_ID` |
| `TP` | `--tensor-parallel-size` | `2` |
| `DP` | `--data-parallel-size` | `1` |
| `EXPERT_PARALLEL` | `--enable-expert-parallel` when `1` | `0` |
| `DISABLE_CUSTOM_ALL_REDUCE` | `--disable-custom-all-reduce` when `1` | `0` |
| `MAX_NUM_SEQS` | `--max-num-seqs` | `128` |
| `MAX_NUM_BATCHED_TOKENS` | `--max-num-batched-tokens` | `2048` |
| `MAX_MODEL_LEN` | `--max-model-len`, omitted when blank | blank |
| `DTYPE` | `--dtype` | `bfloat16` |
| `KV_CACHE_DTYPE` | `--kv-cache-dtype` | `auto` |
| `MOE_BACKEND` | `--moe-backend` | `auto` |
| `SEED` | `--seed` | `42` |
| `LOAD_FORMAT` | `--load-format` | `auto` |
| `RESOLVE_ONLY` | `--resolve-only` when `1` | `0` |
| `SKIP_TOKENIZER_INIT` | `--skip-tokenizer-init` when `1` | `0` |
| `ENFORCE_EAGER` | `--enforce-eager` when `1` | `0` |
| `RECORD_ROUTED_EXPERTS` | `--record-routed-experts` when `1` | `0` |
| `TICK_SECONDS` | `--tick-seconds` | `1.0` |
| `NUM_REQS` | `--num-reqs` | `0` |
| `LOG_LEVEL` | `--log-level` | `INFO` |

Note `TP=2` — the wrapper's default is not vLLM's `1`.
`--kv-cache-memory-bytes` and `--record-gate-stats` are module-only options:
invoke `python -m bench run` directly to use them. This wrapper does not
forward arbitrary extra positional arguments.

### `bench/validate.sh`

Positional, with four environment overrides:

```bash
./bench/validate.sh <bench_dir> <sim_csv> <sim_log> [prefix]
```

| Position / variable | Flag it sets | Default |
| --- | --- | --- |
| `$1` | `--bench-dir` | required |
| `$2` | `--sim-csv` | required |
| `$3` | `--sim-log` | required |
| `$4` | `--prefix`, omitted when blank | blank |
| `OUTPUT_SUBDIR` | `--output-subdir` | `validation` |
| `TITLE` | `--title` | `vLLM vs LLMServingSim` |
| `LOG_LEVEL` | `--log-level` | `INFO` |
| `CLUSTER_CONFIG` | `--cluster-config`, omitted when blank | blank (the sim log's header) |

## Committed examples

`bench/examples/` holds four headline end-to-end runs plus stored diagnostics, keyed
`<hardware>/<model>` — a dense single-GPU baseline, a TP=2 dense run and
a DP+EP MoE run on RTXPRO6000, plus the same dense baseline on an
RTX 4090 — each bundling its cluster `config.json`, the vLLM artifacts,
the simulator output, and the resulting validation summary and plots.
`bench/examples/run.sh <hardware>/<model>` re-runs the simulator side
and `bench/examples/validate.sh <hardware>/<model>` re-runs the
comparison; both take every example when given no argument. The headline
numbers are on **[Validation](/docs/validation)**.

## What's next

- **[Validation](/docs/validation)**: what these runs actually measured.
- **[For Contributors → Validating your changes](/docs/contributor/validating-changes)**:
  the regression workflow that uses this harness.
- **[Workloads → ShareGPT generators](/docs/workloads/sharegpt-generators)**:
  producing a dataset for `--dataset`.
