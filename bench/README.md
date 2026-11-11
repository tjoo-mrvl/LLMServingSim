# bench

End-to-end vLLM benchmark + simulator validation. Runs a real vLLM
serving workload, captures per-request timing and per-tick scheduler
state, and compares the result against the simulator's output for the
same dataset.

## Layout

```text
bench/                         Python package: python -m bench
├── __init__.py                 package marker + module map
├── __main__.py                 CLI dispatch (run / serve / validate)
├── core/                       internals
│   ├── runner.py               AsyncLLM driver, captures RequestStateStats
│   ├── serve.py                bench serve: vLLM's API server on bench's engine
│   ├── call_recorder.py        records every call the server serves (calls.jsonl)
│   ├── recorder.py             writes meta.json / requests.jsonl / timeseries.csv
│   ├── kv_cache_metadata.py     qualified per-engine startup READY capacities
│   ├── execution_metadata.py   completed worker graph observations
│   ├── stat_logger.py          custom vLLM StatLoggerBase that fills timeseries
│   ├── validate.py             bench-vs-sim comparison entry point
│   ├── session_report.py       paired per-call / per-session section for session workloads
│   ├── plots.py                throughput / running-waiting / latency-CDF helpers
│   └── logger.py               Rich-based logger + stdio capture
├── harness/                    launchers that run BFCL and OSWorld against bench serve
│   ├── common.py               session context, tasks.jsonl and harness.json writers
│   ├── bfcl.py                 bfcl generate with a session header on every call
│   ├── osworld.py              an OSWorld run script with the same, plus the QEMU switch
│   ├── qemu_provider.py        OSWorld VM provider that runs QEMU directly
│   └── setup.sh                creates the pinned BFCL / OSWorld environments
├── bench.sh                    python -m bench run wrapper
├── validate.sh                 python -m bench validate wrapper
├── examples/                   canonical end-to-end runs (committed artifacts)
│   ├── <hw>/<model>/           one recorded configuration and workload
│   │   ├── config.json        simulator cluster config
│   │   ├── vllm/              recorded vLLM metadata, requests and timeseries
│   │   ├── outputs/           simulator output (sim.csv, sim.log)
│   │   └── validation/        comparison plots and summary.txt
│   ├── run.sh                  rerun the simulator side for any/all examples
│   └── validate.sh             rerun the validation step for any/all examples
└── results/                    output root for ad-hoc runs: bench/results/<run_id>/
```

## Usage

`bench run` needs the vLLM GPU environment. `bench validate` only reads recorded
files and runs on CPU in the simulator environment; it does not boot vLLM.
The shared launcher targets vLLM 0.31.0 / CUDA 13, or 0.33.0 with
`VLLM_VERSION=0.33.0` for a model only 0.33 implements. Committed reference runs
retain the versions in their metadata; changing the launcher does not refresh them.
The committed examples validate their stored profile bundles, not automatically
a new acquisition made with the latest profiler. Check both profile acquisition
metadata and benchmark engine settings before claiming equivalent coverage.
Profile CSVs contain coordinates and timings; per-category method and runtime
observations are recorded in profile metadata. A version label alone neither
proves equivalence nor vetoes execution: compare the actual backend, precision,
geometry and workload. Bounded Kimi/GLM profiling and duration replay do not
establish native serving capacity, TP2 support or benchmark accuracy.

### Record a workload: `bench run`

The runner reads a LLMServingSim-format JSONL (the same format
`python -m workloads.generators` produces and `python -m serving --dataset`
consumes). Each request's `input_tok_ids` and `output_toks` are pinned via
`SamplingParams(min_tokens=N, max_tokens=N, ignore_eos=True)`, so the
vLLM run uses the same prompt token IDs and requested output lengths as the
simulator. Generated token content and execution timing are not bit-identical.

Every call, flat or in a session, needs nonempty `input_tok_ids`; the benchmark
does not tokenize count-only requests. Flat rows go out at their
`arrival_time_ns`. **Session rows** (`sub_requests`) are replayed as chains:
each call is submitted `tool_duration_ns` after the previous one completes, as
the simulator's router releases it, and carries its session id. `--num-reqs`
counts lines (a session is one), and `bench-<id>` numbers calls as the simulator
does: file order, one id per call. `--max-concurrent-sessions N` runs a closed
loop, as the simulator's flag of the same name: N workers take the sessions in
file order, each waiting its `setup_ns`, replaying the session and waiting its
`teardown_ns` before the next. A session's `arrival_time_ns` is then unused and a
flat row in the file is an error. With sessions, `calls.jsonl` is written next to
`requests.jsonl`, in the format `bench serve` uses but without the token ids
(the dataset already has them): session id, call index, cached tokens,
preemptions and the engine timestamps. `--record-routed-experts` does not support
sessions. Replaying a captured workload against vLLM with the same waits and the
same number of sessions at once, and simulating it with the same flags, is a
like-for-like comparison, including whole-session time; match the execution mode
too (a graph-mode capture replayed `--enforce-eager` is slower per call).

Communication backend selection follows vLLM's defaults and the caller's
environment. The runner does not force NCCL or overwrite all-reduce environment
variables. It retains `fuse_allreduce_rms=False` and `fuse_gemm_comms=False` to
keep the benchmark's separate compute/communication decomposition; ordinary
compute compilation and CUDA graphs remain enabled. vLLM 0.33 has no
`fuse_gemm_comms`, so there only `fuse_allreduce_rms` is set and recorded. These compiler settings
do not disable model-native fused implementations. `--disable-custom-all-reduce` is an
explicit opt-in (off by default); it disables that implementation only, not
other optimized or fused communication paths. The choice is recorded in
`engine_kwargs` together with the two compilation overrides, environment values
in `hardware.all_reduce_environment`, and
resolved parallel/compiler settings in `resolved_config`. An unset environment
value means vLLM chooses its default, not that the path is disabled.
Historical artifacts retain their original settings; a new default run is not
automatically equivalent to a committed NCCL-only reference.

`--record-gate-stats --enforce-eager` observes routing between explicit workload
start/end markers. A concentrated gate is valid data, not a warmup signature.
The resulting curve describes the recorded weights and workload; the observer's
latencies are marked diagnostic and rejected by `bench validate`. Unmarked or
incomplete raw logs need a new recording, while existing `gate_stats.json`
curves remain readable. Normal runs without this flag are unchanged.

`--record-routed-experts` saves each request's routing to `routed_experts.npz`
through vLLM's own `enable_return_routed_experts` capture: one array per
`request_id`, `[input_toks + output_toks - 1, layers, top_k]`, holding the top-k
expert IDs of every token the model processed (dense layers stay zero). It works
with CUDA graphs and needs Model Runner V2 and prefix caching; vLLM refuses it at
PP > 1 or with a Nixl P/D connector. Routing depends on the tokens and weights,
up to numerical differences between kernels, rather than the deployment.
`meta.json` records the capture under `routed_experts`. The simulator replays it
with `--expert-routing-policy CAPTURED --routed-experts <run dir>` on the same
dataset and `--num-reqs`.

Simulator examples include local CUDA graph padding before DP synchronization.
Use per-instance `cudagraph` settings to describe the effective target worker
mode and capture grid; the profiler's eager configuration is not that target.
A simulator-side refresh preserves the recorded vLLM truth.

The RTXPRO6000 headline examples pair refreshed vLLM 0.31.0 profiles with
recorded references and explicit target graph settings. Qwen3-32B TP2 records
custom all-reduce disabled; Llama TP1 and Qwen3-30B TP1/DP2/EP2 retain the
default setting and do not exercise the TP custom-all-reduce path. The Qwen
examples inherit the hardware bundle's primitive-calibrated per-operation
bandwidths and common latency. Keep each reference's recorded communication
settings and interconnect calibration matched.

```bash
# Inside the vLLM container (scripts/docker-vllm.sh).
./bench/bench.sh
# or invoke the module directly with explicit args:
python -m bench run \
    --model <hf-id-or-path> \
    --dataset workloads/<workload>.jsonl \
    --output-dir bench/results/<run_id> \
    --tensor-parallel-size 1 --data-parallel-size 1 \
    --max-num-seqs 128 --max-num-batched-tokens 2048 \
    --dtype bfloat16 --kv-cache-dtype auto
```

Run options (also available through `python -m bench run --help`):

| Flag | Default | Notes |
| --- | --- | --- |
| `--model` | required | HF id, passed verbatim to `vllm.AsyncLLM` |
| `--dataset` | required | LLMServingSim-format JSONL |
| `--output-dir` | required | run output root |
| `--tensor-parallel-size` | `1` | vLLM `tensor_parallel_size` |
| `--pipeline-parallel-size` | `1` | vLLM `pipeline_parallel_size` |
| `--data-parallel-size` | `1` | vLLM `data_parallel_size` |
| `--enable-expert-parallel` | off | vLLM `enable_expert_parallel`, MoE only |
| `--disable-custom-all-reduce` | off | Explicitly disable custom all-reduce; does not enforce NCCL-only |
| `--max-num-seqs` | `128` | vLLM `max_num_seqs` |
| `--max-num-batched-tokens` | `2048` | vLLM `max_num_batched_tokens` |
| `--max-model-len` | model max | vLLM `max_model_len` |
| `--dtype` | `bfloat16` | note: not inferred from the model config, unlike `python -m serving` |
| `--kv-cache-dtype` | `auto` | vLLM `kv_cache_dtype` |
| `--moe-backend` | `auto` | vLLM `moe_backend`, the MoE expert kernel (`MOE_BACKEND` in `bench.sh`); recorded in `engine_kwargs` |
| `--kv-cache-memory-bytes` | unset | Positive per-GPU KV cache budget; otherwise vLLM profiles available memory automatically |
| `--seed` | `42` | sampling seed |
| `--load-format` | `auto` | vLLM weight loader; `dummy` is for controlled diagnostics, not automatically equivalent ground truth |
| `--skip-tokenizer-init` | off | Replay token IDs without loading a tokenizer |
| `--enforce-eager` | off | Disable compilation and CUDA graphs; match this mode to the simulation |
| `--record-gate-stats` | off | Diagnostic routing observation; requires `--enforce-eager`, and its timings are rejected by validation |
| `--record-routed-experts` | off | Save every request's per-token, per-layer top-k expert IDs to `routed_experts.npz` (MoE only; vLLM's native capture) |
| `--resolve-only` | off | Boot and save resolved settings, then exit without replay or request/timeseries files |
| `--tick-seconds` | `1.0` | `timeseries.csv` row spacing; the simulator's `--log-interval` |
| `--num-reqs` | `0` | cap on dataset lines (a session is one), `0` = all |
| `--max-concurrent-sessions` | `0` | closed loop: at most N sessions at once, each after its `setup_ns` and the previous one's `teardown_ns`; `0` = each session at its `arrival_time_ns`. Sessions only |
| `--log-level` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

There is no `--block-size`: vLLM picks the KV block size itself and records
what it chose in `meta.json`. For a new DP run, use the matched engine's block
size under complete `kv_cache.capacity.per_engine` observations. Historical
single-engine recordings retain `kv_cache.block_size`; the raw DP client value
can describe only the last engine. Pass the matched value to the simulator as
`--block-size` or a per-instance override.

`bench.sh` is an editable run template, not a passthrough for every CLI flag.
`DISABLE_CUSTOM_ALL_REDUCE=1` enables the same explicit opt-in; its default is `0`.
`RECORD_ROUTED_EXPERTS=1` forwards `--record-routed-experts`.
Use the module directly for `--kv-cache-memory-bytes` or `--record-gate-stats`.
Its default TP is `2`, while the module defaults to `1`; see the
[wrapper variable reference](../docs/docs/reference/bench-cli.md#shell-wrappers).

### Capture a live harness: `bench serve`

Agent benchmarks (BFCL, OSWorld) are Python programs that talk to an
OpenAI-compatible server and choose each request from the last answer, so their
traffic cannot be replayed from a file: it has to be captured while they run.
`bench serve` is that capture. It serves vLLM's own API server on the engine
`bench run` builds (same compilation settings, stat logger, KV-capacity,
`execution`, `kernels` and `memory` records) and records every call on the one method all
the server's handlers end in, `AsyncLLM.generate`. The prompt is then already
token ids, the session id has already been read from the `X-Session-ID` header
(or the `session_id` request field), and the outputs are the engine's own, so
the harness needs no `return_token_ids` flag and sees nothing different.

It takes **vLLM's `serve` flags unchanged** (`--model` or a positional model,
`--tensor-parallel-size`, `--enable-expert-parallel`, `--max-num-batched-tokens`,
`--max-num-seqs`, `--moe-backend`, `--reasoning-parser`, `--served-model-name`,
`--host`, `--port` ...), plus the bench flags below. Its defaults match `bench run`
(`--seed 42`, `--dtype bfloat16`), and its `engine_kwargs` records the same fields,
including `moe_backend`. Pass the limits explicitly: vLLM's own server defaults
differ from `bench run`'s.

```bash
# Inside the vLLM container (scripts/docker-vllm.sh):
python3 -m bench serve --model /data/DeepSeek-R1 --served-model-name deepseek-ai/DeepSeek-R1 \
    --tensor-parallel-size 8 --enable-expert-parallel \
    --max-num-batched-tokens 16384 --max-num-seqs 512 \
    --port 8000 --output-dir bench/results/bfcl-multi-turn
# ... run the harness against http://localhost:8000/v1, then stop the server with
# Ctrl-C or SIGTERM: vLLM drains the engine, then the files below are written.
```

| Bench flag | Default | Notes |
| --- | --- | --- |
| `--output-dir` | required | a new directory: an existing capture is never overwritten |
| `--tick-seconds` | `1.0` | `timeseries.csv` row spacing, as for `bench run` |
| `--record-steps` | off | also write `steps.jsonl`, every engine step. Turns on vLLM's `enable_logging_iteration_details`, which changes the engine configuration: compare a run with and without it before treating its latencies as a reference |
| `--bench-log-level` | `INFO` | bench's own log level; vLLM's is `VLLM_LOGGING_LEVEL` |

`--compilation-config`, `--worker-extension-cls` and `--disable-log-stats` are fixed
by bench (the first two are replaced, the last is refused), `--headless` and `--grpc`
are refused, and `--enable-return-routed-experts` is refused: routed experts are not
captured for sessions. `--host` defaults to vLLM's, every interface; use
`--host 127.0.0.1` when the harness runs in the same container.

```text
bench/results/<run_id>/
├── engine_start.json   resolved engine settings and KV capacity, written before any call
├── calls.jsonl         one line per call: ids, timestamps, cache hit, preemptions
├── requests.jsonl      the same calls in bench run's schema, so bench validate reads them
├── timeseries.csv      per-tick running/waiting/KV/throughput, as bench run writes it
├── steps.jsonl         --record-steps only: one line per engine step
└── meta.json           written last, once the server has stopped; `serve` holds the
                        server settings and the call counts
```

Each `calls.jsonl` line:

| Field | Meaning |
| --- | --- |
| `request_id` | the engine request id (vLLM's `cmpl-` / `chatcmpl-` id, plus `X-Request-Id` when sent) |
| `session_id`, `call_index` | the `X-Session-ID` and the call's position within it, in the order the calls reached the engine; both `null` for a call without a session |
| `input_toks`, `output_toks`, `input_tok_ids`, `output_tok_ids` | the exact prompt and generated ids and their lengths |
| `max_tokens`, `finish_reason` | the output cap the client asked for, and why generation ended (`stop`, `length`) |
| `status` | `finished`, `aborted` (the client went away) or `error` |
| `cached_tokens` | vLLM's `num_cached_tokens`: prompt tokens served from the prefix cache at the call's first scheduling |
| `preemptions` | `RequestStateStats.num_preemptions` |
| `arrival_time` (wall clock), `queued_ts`, `scheduled_ts`, `first_token_ts`, `last_token_ts` (engine monotonic clock) | the five timestamps `bench validate` uses |
| `submit_wall`, `done_wall` | wall-clock time `generate` was entered and left, for lining a call up with a harness log |

Prompt token counts agree with the `usage.prompt_tokens` the client receives.
`steps.jsonl` has vLLM's `SchedulerIterationDetails` per step (iteration index,
prefill and decode requests and tokens, `elapsed_ms`) with the running/waiting/KV
state at that step. `elapsed_ms` is how long the engine core waited for that
step's model result (`core.py`, `capture_iteration_details`): it leaves out
`schedule()` and `update_from_output`, and with async scheduling the wait starts
after the next batch has been submitted, so it can be shorter than the batch's
device time. Consecutive records are `elapsed_ms` plus a nearly constant
scheduling and output-processing time apart (2.2 ms on average for Qwen3-1.7B on
an A10G). `--record-steps` on or off moved the wall time of a fixed greedy
load by less than its run-to-run spread (27.7 to 28.0 s, two runs each). `bench
serve` depends on vLLM's internal API-server modules (`vllm.entrypoints.launchers`;
0.33 moved the serve-argument helpers to `vllm.entrypoints.common`), which move
between releases. It runs on 0.31 and 0.33.

### Run BFCL and OSWorld against it: `bench/harness`

BFCL and OSWorld are installed unmodified, each in its own environment, and started
through a launcher here instead of their own command. The launcher patches the
harness in memory and then runs its real command line, so a harness upgrade is a
version bump in `setup.sh`, not a fork to rebase. It adds what the capture cannot see
itself: `X-Session-ID` (the task id) and `X-Request-Id` (the task id and call number)
on every request, `tasks.jsonl` (each task's start and end wall-clock time, from which
`capture` derives a session's setup and teardown) and `harness.json` (the harness
version and arguments). Both are written next to `calls.jsonl`, exclusively, so a
second run needs its own directory.

```bash
bench/harness/setup.sh bfcl        # or osworld; .venv-harness/<name>, pinned versions

# BFCL: any local handler, any category. The server must be served under the id BFCL
# sends (deepseek-ai/DeepSeek-R1, Qwen/Qwen3-1.7B); BFCL's own flags follow `--`.
.venv-harness/bfcl/bin/python -m bench.harness.bfcl \
    --tasks-log bench/results/bfcl-multi-turn/tasks.jsonl --server-url http://localhost:8000/v1 -- \
    generate --model deepseek-ai/DeepSeek-R1 --test-category multi_turn \
    --temperature 0.6 --skip-server-setup --num-threads 100

# OSWorld: its run script and flags follow `--`.
.venv-harness/osworld/bin/python -m bench.harness.osworld \
    --osworld-dir .venv-harness/OSWorld --tasks-log bench/results/osworld-calc/tasks.jsonl \
    --server-url http://localhost:8000/v1 --served-model-name deepseek-ai/DeepSeek-R1 --qemu -- \
    scripts/python/run_multienv.py --num_envs 8 --model gpt-deepseek-r1 --provider_name docker \
    --observation_type a11y_tree --domain libreoffice_calc --sleep_after_execution 3 \
    --temperature 0.6 --top_p 0.95 --max_tokens 32768
```

**BFCL.** The OSS handlers answer every turn with one `completions.create`, and BFCL
runs one task per worker thread, so two class-level wrappers cover every local
handler: `OSSHandler.inference` opens the task (the BFCL test id) and
`Completions.create` adds the headers. Prompts, sampling, the 4096-token output cap
and the 100-thread default are BFCL's own. `bfcl-eval` imports `soundfile` without
declaring it; `setup.sh` installs it. BFCL sends the model id from its registry, or
`--local-model-path` when that is given, so serve under that name (`--served-model-name`
takes several). A `.env` in the BFCL project root (`--project-root`, default
`<tasks-log dir>/bfcl-project`) overrides the shell's variables; `web_search` needs
`SERPAPI_API_KEY` in either. On five `multi_turn_base` tasks with Qwen3-1.7B the
captured prompt and output lengths equalled BFCL's own logged `input_token_count` and
`output_token_count` for every call.

**OSWorld.** The run script is executed unchanged, as `__main__`, in OSWorld's
directory (its worker processes are forked, so a different start method is refused),
after three patches: `lib_run_single.run_single_example` opens the task (the example
id); `PromptAgent.call_llm` posts with the headers (OSWorld's agent honours
`OPENAI_BASE_URL` only for a model whose name starts with `gpt`, hence `--model gpt-...`;
`--served-model-name` puts the real name in the request) and turns a null reply, which
R1's reasoning parser leaves when a reply ends inside its thinking, into the empty one
OSWorld's `predict` already handles; with `--qemu`, the `docker` provider becomes
`qemu_provider`. Sampling, observation type, history length and step limit are OSWorld's
own flags. `--sleep_after_execution` is OSWorld's wait after each action and is part of
every measured gap (OSWorld's own default is 0; 3 is the value the simulator's
`--tool-gap osworld-fixed` assumes).

**The QEMU provider** runs `qemu-system-x86_64` directly, one copy-on-write overlay per
VM on the shared, never-written `Ubuntu.qcow2` that OSWorld's own manager downloads, with
user-mode networking forwarding the guest's 5000 (server), 9222 (Chrome) and 8080 (VLC);
there is no container runtime and no KVM requirement. Without `/dev/kvm` the guest runs
under software emulation, slowly, and the boot timeout is 1800 s instead of 300 (see the
module docstring for `OSWORLD_QEMU_CPUS`, `_MEM`, `_ACCEL`, `_BOOT_TIMEOUT`, `_DIR`,
`_BIN`). The image is 11.4 GiB zipped and 22.8 GiB unpacked, in `docker_vm_data/` under
the OSWorld directory; the unpack needs both on disk at once. Exercised so far: the
command line, port binding, readiness timeout and cleanup under software emulation
with QEMU 6.2 on an empty disk, and three providers starting at once on distinct ports.
Not yet exercised: booting the OSWorld image itself. Its boot time, and whether
OSWorld's own setup timeouts hold under emulation, are unknown until a capture runs.
The VM time is not what the simulator is given: OSWorld's waits are fixed there.

### Compare recorded results: `bench validate`

Loads the bench artifacts plus the simulator's `sim.csv` / `sim.log`
for the same workload, computes TTFT / TPOT / end-to-end latency on
both sides under matched definitions, and writes plots + a numeric
summary into a subdirectory of the bench run.

```bash
./bench/validate.sh \
    bench/results/<run_id> \
    outputs/<sim-run>/sim.csv \
    outputs/<sim-run>/sim.log \
    [prefix]
```

`validate.sh` sets `--output-subdir`, `--title`, `--log-level` and
`--cluster-config` from the `OUTPUT_SUBDIR` / `TITLE` / `LOG_LEVEL` /
`CLUSTER_CONFIG` environment variables. The module itself takes all nine
directly:

| Flag | Default | Notes |
| --- | --- | --- |
| `--bench-dir` | required | a finished `bench run` or `bench serve` output directory |
| `--sim-csv` | required | simulator `--output` CSV |
| `--sim-log` | required | simulator stdout, parsed for per-tick running / waiting |
| `--cluster-config` | the sim log's `Cluster config` line | cluster config the simulation ran; names the profile bundles for the kernel check |
| `--output-subdir` | `validation` | subdirectory under `--bench-dir` |
| `--prefix` | `""` | filename prefix for plots and summary |
| `--title` | `vLLM vs LLMServingSim` | plot title suffix |
| `--no-session-makespan` | off | with sessions, compare calls but not whole-session times (below) |
| `--log-level` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |

**Sessions.** When the bench directory has a `calls.jsonl` with sessions (a
`bench serve` capture, or a `bench run` replay of sessions) *and* the simulator's
CSV has the session columns, the summary gains a **Sessions** section and the
output a `sessions.png`; a run without sessions gets neither, and its summary is
unchanged. The simulator replays the captured calls, so every call has a twin: the
two sides are joined on `(session id, call index)` (`session_id` and `call_index`
in vLLM's `calls.jsonl`; `session id` and `sub_request_index` in the simulator's
CSV). The section reports, for the paired calls, the TTFT error (simulated minus
vLLM, signed, in ms and in percent of vLLM), vLLM's `num_cached_tokens` against the
simulator's cached tokens (summed, and the share of calls where they are equal: the
most direct check of the simulator's cache model) and the preemptions. Per session
it gives first call to last, split into LLM time and tool-wait time, defined the
same way on both sides, so `makespan = LLM time + tool time`, with the error in
percent. Calls that finished on one side only, or sessions with different calls on
the two sides, are counted and left out. Nothing is fitted.

Whole-session times are comparable only when the real run waited as long as the
simulator was told to: a BFCL capture (measured waits), or any replay (the same
waits by construction). An OSWorld capture, simulated with OSWorld's fixed waits
because its VMs ran without KVM, is compared per call with `--no-session-makespan`;
compare its replay, run with the same waits and `--max-concurrent-sessions`, for
whole-session times.

Before plotting, `bench validate` checks that the simulation's latencies
describe the kernels the bench ran. For each hardware/model bundle in the
cluster config it compares the run's `kernels` record with the profile: the
backend of each attention-like layer class at the run's TP
(`engine_resolved.per_tp[tp].attention_backends`), and the experts class of
the native MoE contracts for its TP/DP/EP. A difference is logged as a warning
and changes no result. Runs and bundles recorded before these fields existed,
or without a matching native MoE contract, are skipped with an info line.

## Output schema

One completed bench run and its optional validation output:

```text
bench/results/<run_id>/
├── engine_start.json   startup snapshot; not a completed benchmark by itself
├── meta.json           run identity, engine settings, hardware and KV capacity
├── requests.jsonl      token counts, arrival and per-request engine timestamps
├── timeseries.csv      throughput, running/waiting requests and KV utilization
├── routed_experts.npz  --record-routed-experts only: per-request routing arrays
└── validation/         created by bench validate (default filenames below)
    ├── throughput.png
    ├── requests.png
    ├── latency.png
    ├── sessions.png    only for session workloads: paired TTFT, cached tokens, makespan
    └── summary.txt     gains a Sessions section for session workloads
```

`--prefix NAME` prepends `NAME_` to each validation filename. `meta.json`
includes the dataset hash, vLLM version, requested engine kwargs, wall-clock
start/end, resolved `VllmConfig`, device placement and `kv_cache` fields.
New runs also retain `execution`: a read-only worker startup observation of the
effective runner, graph mode and completed capture sizes, qualified by model,
precision and deployment limits. Unsupported or incomplete observations remain
`unknown`; frontend configuration alone is not evidence of completed captures.
The observer runs before workload submission and changes no sampling or graph
settings. Capture lists are not truncated by the generic metadata serializer.
Use `profiler import-execution` to copy a compatible serving observation into a
profile bundle; this does not change its measured CSVs.
New runs also record `kernels`, read independently of `execution` at the same
point: each attention-like layer class with the backend it resolved to (draft
layers marked), and each MoE layer's quant method, experts and prepare/finalize
classes, unique across layers and workers. A worker that cannot be read leaves
it `unknown` with a reason. `bench validate` compares it with the profile.
New runs also record `memory`, under the same rule: each worker's accounting
from vLLM's `determine_available_memory`, under vLLM's names and in global
rank order. The fields are `requested_memory`, `model_memory_usage`,
`total_consumed`, `peak_activation_memory`, `cudagraph_memory_estimate` and
`available_kv_cache_memory_bytes`, which equals
`requested_memory - total_consumed - peak_activation_memory`. Each worker also
records its ranks, startup memory snapshot and cache settings. The profiled
terms are null when `--kv-cache-memory-bytes` made vLLM skip its profiling.
Nothing reads `memory` as an input; it explains a matched simulator `mem_util`.
For new runs, match each simulator instance to its rank in
`kv_cache.capacity.per_engine` only when `capacity.status` is `complete`.
The reviewed vLLM 0.31 client sums connected DP engines in the raw
`kv_cache.num_gpu_blocks` and retains the last READY `block_size`; their
`num_kv_tokens` product is not a general aggregate token capacity. Never divide
the total by DP to invent per-engine budgets. A single-engine run (DP 1) records
`capacity` as `unknown`, because the observer refuses the local DP rank vLLM
sets for one engine; its raw `num_gpu_blocks` sums that one engine and is the
count to match. Equal memory-utilization settings alone do not account for
vLLM's activation budget.

The bounded observer retains native READY payloads during engine construction
and restores the callback before decoding or request submission. It adds no
request instrumentation. Unsupported callback/response APIs, replaced callbacks,
client/topology mismatches and incomplete observations record `status: unknown`,
`per_engine: null` and a reason. Observed versions and callback/response ABI facts
are recorded; compatibility follows the actual callback and response interfaces.
These are startup scheduler-pool facts, not physical GPU memory or later elastic
changes. Historical artifacts keep their original fields and version semantics.

## Latency definitions (sim ↔ bench)

Resolved engine settings are captured before shutdown. Each serving run uses a
fresh output directory: an existing `engine_start.json` is not overwritten.
Validation rejects initialization-only, explicitly aborted and known paced or
synchronized diagnostic runs. Legacy request/timeseries inputs remain readable.
Equal memory-utilization settings do not guarantee equal KV block counts; check
`meta.json` even when using an explicit cache budget. Dummy weights are useful
for controlled diagnostics, not automatically equivalent end-to-end truth.

Both sides report TTFT, TPOT, and end-to-end latency from the same
reference points so diff% is meaningful:

`arrival` below is the dataset's wall-clock arrival shifted into the engine's
monotonic clock domain by the validator. Do not subtract raw `arrival_time`
from an engine timestamp, or substitute `queued_ts`: the latter drops the
frontend-to-engine delay from TTFT. See the [metric definitions](../docs/docs/validation.md#metric-definitions).

| Metric | Definition |
| --- | --- |
| `TTFT`     | `first_token_ts - arrival` (incl. queueing) |
| `TPOT`     | `(last_token_ts - first_token_ts) / (output_toks - 1)`, only when `output_toks > 1` |
| `Latency`  | `last_token_ts - arrival` |

The simulator's `sim.csv` exposes `arrival`, `end_time`, and a per-token
ITL list directly; bench computes the same fields from vLLM's
`RequestStateStats` (`vllm/v1/metrics/stats.py`).

Do not confuse these request metrics or `Total clocks (ns)` with the simulator
log's `Total simulation time`: the latter measures host execution, not modeled
serving latency. Compare it with the same timing boundary and CPU environment;
the reproduction wrapper also incurs startup and teardown time.

Non-speculative head rows count real requests, not CUDA graph padding; idle
DP forwards omit logits and sampling. A scheduling-delay change need not
change the latency summary, so inspect per-request outputs too. Regenerate
the example's validation artifacts whenever its simulation output changes.

## Canonical examples (`bench/examples/`)

Four headline end-to-end validation runs are committed under `bench/examples/`,
keyed by `<hardware>/<model>`: a dense single-GPU baseline, a TP=2 dense
run, and a DP+EP MoE run on RTXPRO6000, plus the same dense baseline on
an RTX 4090. Each example bundles its cluster `config.json`, the vLLM
bench artifacts, the simulator output, and the resulting
`bench validate` summary + plots.

| Example | Parallelism | Workload (300 reqs) | TTFT mean | TPOT mean | Latency mean |
| --- | --- | --- | --- | --- | --- |
| `RTX4090/Llama-3.1-8B` | TP=1 dense | `sharegpt-llama-3.1-8b-300-sps10.jsonl` | +0.5% | +0.4% | +0.5% |
| `RTXPRO6000/Llama-3.1-8B` | TP=1 dense | `sharegpt-llama-3.1-8b-300-sps10.jsonl` | +0.7% | +0.3% | +0.4% |
| `RTXPRO6000/Qwen3-32B` | TP=2 dense | `sharegpt-qwen3-32b-300-sps10.jsonl` | -0.2% | +0.2% | +0.1% |
| `RTXPRO6000/Qwen3-30B-A3B-Instruct-2507` | DP=2, EP=2 MoE | `sharegpt-qwen3-30b-a3b-300-sps10.jsonl` | -0.2% | -0.3% | -0.3% |

Check all fifteen statistics, not just these means. The largest absolute
errors for the RTXPRO6000 Llama, Qwen3-32B and Qwen3-30B references are
0.682%, 0.456% and 1.197%, respectively. These results cover the recorded
workloads and deployment scopes, not every acquired TP or MoE deployment.
Additional stored diagnostics
include a reduced DeepSeek model with larger errors. See the public validation page
for those results and the limits of these workload-specific comparisons.

Diff% is `(sim - vLLM) / vLLM × 100`. All runs use `bf16` weights,
`max_num_batched_tokens=2048` and `block_size=16`; the RTXPRO6000 runs
use `max_num_seqs=128` and the RTX 4090 run `max_num_seqs=256`. The
workloads are generated by
`python -m workloads.generators` (ShareGPT, single-turn, vLLM
free-generation mode). Per-percentile breakdowns
(P50 / P90 / P95 / P99) live in each
`bench/examples/<hardware>/<model>/validation/summary.txt`.

Reproducing a canonical example:

```bash
# Inside the simulator container:
./bench/examples/run.sh                       # all discovered example configs
./bench/examples/run.sh RTXPRO6000/Qwen3-30B-A3B-Instruct-2507   # single example

# Then validate against the committed vLLM artifacts:
./bench/examples/validate.sh
./bench/examples/validate.sh RTXPRO6000/Qwen3-30B-A3B-Instruct-2507
```

`run.sh` reads each example's `meta.json` (engine kwargs + dataset path)
and its own `config.json`. Both wrappers discover `*/*/config.json` rather
than a fixed model list; additional stored diagnostics are included too.
`BLOCK_SIZE` overrides the recorded `kv_cache.block_size`; otherwise the
recorded value is passed to the simulator. If it is missing, the wrapper
omits `--block-size` and lets the simulator resolve its default. Published
examples use repository-relative dataset paths and equivalent canonical model
identifiers in place of machine-local paths. The instance config supplies
the target graph policy and memory settings; the wrapper does not reconstruct
every engine option from metadata. Llama and Qwen3-32B use `mem_util: 0.92`;
Qwen3-30B matches 38,256 recorded KV blocks per rank with
`mem_util: 0.9043190002441406`, while its benchmark retains the recorded 0.92.
To record a new vLLM reference, use `bench/bench.sh` or `python -m bench run`
inside the vLLM environment. These commands do not reconstruct a committed
recording's settings. The CLI exposes only a subset of vLLM options and has
no `--gpu-memory-utilization`; the RTXPRO6000 references record 0.92, while
a new run inherits the installed vLLM default. Match the effective engine
settings, communication policy and observed KV capacity before treating a new
recording as equivalent. `--kv-cache-memory-bytes` can set an explicit budget,
but its resolved capacity must still be verified.

Apart from portable dataset and local model path identifiers, adopted outputs
retain their emitted values and rows, including measurements, engine settings,
hashes, validation results and logs.
