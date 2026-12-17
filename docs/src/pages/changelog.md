---
title: Changelog
description: LLMServingSim release history
---

All notable changes to this project are documented in this file.
This project follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) conventions.

## [Unreleased]

### Added

- `bench validate` compares session workloads call by call. It used to set the
  simulator's TTFT, TPOT and latency beside vLLM's as two distributions, with no
  idea which simulated request was which real one. When the bench directory has a
  `calls.jsonl` with sessions (a `bench serve` capture or a `bench run` replay) and
  the simulator's CSV has the session columns, the summary gains a Sessions section
  and the output a `sessions.png`; a run without sessions gets neither, and the
  committed examples' summaries are unchanged. The two sides are joined on session
  and call index. Per paired call it reports the TTFT error (signed, in ms and in
  percent), vLLM's `num_cached_tokens` against the simulator's cached tokens (summed,
  and the share of calls where they are equal, the most direct check of the
  simulator's cache model) and the preemptions. Per session it reports first call to
  last, split into LLM time and tool-wait time defined the same way on both sides, so
  makespan equals their sum. Whole-session times are comparable only when the real run
  waited as long as the simulator was told to (a BFCL capture, any replay);
  `--no-session-makespan` compares calls only, for an OSWorld capture simulated with
  fixed waits. Nothing is fitted. See
  [Bench CLI → Sessions](https://llmservingsim.ai/docs/reference/bench-cli#sessions).

- `bench run` replays agentic sessions. It used to skip every row with
  `sub_requests`, so a session workload could be simulated but never measured. Each
  call now goes out with its recorded prompt ids and output length pinned, as a flat
  request does, `tool_duration_ns` after the previous call of its session completes,
  the rule the simulator's router applies, and carries its session id.
  `--max-concurrent-sessions N` is the closed loop of the simulator's flag of the
  same name: N workers take the sessions in file order, each waiting its `setup_ns`,
  replaying the session and waiting its `teardown_ns` before the next. `--num-reqs`
  counts lines and `bench-<id>` numbers calls as the simulator does (file order, one
  id per call), so both sides name the same call. Replaying a captured workload with
  the same waits and the same number of sessions at once as the simulation is a
  like-for-like comparison, including whole-session time, with no VMs or search API
  needed during the replay. It writes `calls.jsonl` next to `requests.jsonl` (the
  format `bench serve` uses, without the token ids the dataset already has).
  `--record-routed-experts` is refused with sessions. Checked on the A10G against the
  real Qwen3-1.7B capture it was converted from: same output lengths, the same
  prefix-cache hits on every call, and the 753 ms gap between two sessions that the
  250 ms teardown plus 500 ms setup predict. Flat-only datasets behave as before.

- `python -m workloads.generators capture` turns a `bench serve` capture into the
  agentic workload the simulator replays: one line per task, its calls in order with
  their exact token ids, and the wait between them. The wait after call *j* is the
  engine gap, call *j+1*'s arrival at the engine minus call *j*'s last token on the
  engine clock (the timestamps `bench validate` uses), so it holds everything the
  simulator does not model between two calls: the response, the harness, the tool,
  the next request. Each session's `setup_ns` and `teardown_ns` come from the
  harness's task log (`{"session_id", "start_wall", "end_wall"}` per line).
  `--tool-gap osworld-fixed` replaces the measured waits with OSWorld's own fixed ones
  (3 s between calls, 60 s after the VM resets, 20 s before scoring) for runs whose
  tool time is not realistic, such as OSWorld's VMs under software emulation; the
  measured waits stay beside them (`measured_tool_duration_ns`, `measured_setup_ns`,
  `measured_teardown_ns`), so switching needs no new capture. It refuses overlapping
  calls within a session, ids that do not match the counts, and an existing output
  file; it drops a session with a call that did not finish, because a missing call
  would break its chain, and reports what it dropped and how many calls ended at
  their `max_tokens` cap. It needs neither a tokenizer nor vLLM. On a real capture
  of Qwen3-1.7B the simulator reproduced vLLM's prefix-cache hits exactly. See
  [Agentic sessions](https://llmservingsim.ai/docs/workloads/agentic-sessions#building-your-own-agentic-workload).

- `python -m bench serve` captures what a live agent harness does to vLLM. BFCL
  and OSWorld are Python programs that talk to an OpenAI-compatible server and
  choose each request from the last answer, so their traffic cannot be replayed
  from a file. `bench serve` serves vLLM's own API server on the engine `bench run`
  builds (same compilation settings, stat logger, KV-capacity, `execution` and
  `kernels` records) and records every call on `AsyncLLM.generate`, the method every
  handler ends in, so the harness needs no `return_token_ids` flag and sees nothing
  different. It takes vLLM's `serve` flags unchanged, plus `--output-dir`,
  `--tick-seconds` and `--record-steps`. `calls.jsonl` has one line per call, written
  as it finishes: the exact prompt and output token ids (prompt lengths agree with
  the client's `usage.prompt_tokens`), the session id from `X-Session-ID` and the
  call's position in it, the five engine timestamps `bench validate` uses, vLLM's
  `num_cached_tokens`, preemptions, the requested `max_tokens` and the finish reason.
  `requests.jsonl` repeats the calls in `bench run`'s schema, so `bench validate`
  reads a capture unchanged. `--record-steps` also writes `steps.jsonl`, vLLM's
  per-step prefill and decode requests and tokens; it needs
  `enable_logging_iteration_details`, which changes the engine configuration.
  Stopping the server with Ctrl-C or SIGTERM writes `meta.json` and the rest.
  Depends on vLLM 0.31's `vllm.entrypoints.launchers` modules, which are internal.
  See [Bench CLI → `bench serve`](https://llmservingsim.ai/docs/reference/bench-cli#python--m-bench-serve).

- `bench/harness` runs BFCL and OSWorld against `bench serve` without forking either:
  `python -m bench.harness.bfcl` and `python -m bench.harness.osworld` patch the
  installed harness in memory, then run its real command line (BFCL's `generate`,
  OSWorld's `run_multienv.py`), so every request carries `X-Session-ID` (the task id)
  and `X-Request-Id`, and each run writes `tasks.jsonl` (task start and end, which the
  `capture` converter turns into a session's setup and teardown) and `harness.json`
  (harness version and arguments). `bench/harness/setup.sh bfcl|osworld` creates the
  pinned environments (`bfcl-eval` 2026.3.23; OSWorld at one commit). BFCL works for any
  local handler and category: on five `multi_turn_base` tasks with Qwen3-1.7B the
  captured prompt and output lengths equalled BFCL's own logged token counts for every
  call, and the simulator reproduced vLLM's cached tokens for all 68 calls. For OSWorld,
  `--qemu` replaces the `docker` provider with one that runs QEMU directly (no container
  runtime, no `/dev/kvm` needed, software emulation without it); booting OSWorld's image
  under it has not been exercised yet. `--record-steps` was A/B-tested on a fixed greedy
  load: no change beyond run-to-run spread; its `elapsed_ms` is the engine core's wait for
  the step's model result. See
  [Bench CLI → harness launchers](https://llmservingsim.ai/docs/reference/bench-cli#harness-launchers-benchharness).

- Six `long_wait*` regression scenarios in `serving/validate.sh` pin the idle clock:
  three sessions whose tool waits (0.3 to 4.1 s, none a multiple of 1 ms) leave
  every instance idle, and two flat requests 0.4 ms apart that arrive long after
  everything else is done, on a single instance, tensor and pipeline parallel, data
  parallel with pipeline, MoE data and expert parallel, P/D, and a shared CPU prefix
  pool. They are digested, so every request's pickup time is checked and not only
  the final clock, and so are the periodic heartbeat lines of the log, which
  `bench validate` parses for its running/waiting plots. Their baselines were
  recorded with the idle clock as it is today, stepping 1 ms at a time, to hold a
  change to that clock to identical results.

- `--max-concurrent-sessions N` runs agentic sessions in a closed loop, the way a
  harness with N workers does (BFCL `--num-threads`, OSWorld `num_envs`). Sessions
  used to start only at their recorded `arrival_time_ns`, which is exact only while
  the simulator runs at the speed of the system that recorded them. With the flag,
  the first N sessions in file order start at their `setup_ns`, and each later one
  starts when a session completes, at that completion plus its `teardown_ns` plus the
  next session's `setup_ns`. `setup_ns` and `teardown_ns` are new optional session
  fields (default 0) for the harness's own time around a session, such as a VM reset
  and scoring. A session's `arrival_time_ns` is not used in this mode and a flat
  request in the file is an error. The default, 0, is the open loop and nothing about
  it changes. The `closed_loop` scenario in `serving/validate.sh` guards it: turning
  the feature off changes its clock, and dropping the teardown term changes only its
  digests, which is why the scenario is digested. See
  [Agentic sessions → Closed-loop sessions](https://llmservingsim.ai/docs/workloads/agentic-sessions#closed-loop-sessions).

- A run whose dataset holds agentic sessions now says which session each call
  belongs to. `Request.session_id` and `sub_request_index` were never set, so the
  per-request CSV could not be joined to its sessions. Only for such datasets, the
  CSV gains `session id`, `sub_request_index`, `cached tokens` (the first
  admission's prefix-cache hit, vLLM's `num_cached_tokens`; a resume after a
  preemption does not replace it) and `preemptions`, decided once for the run so
  every instance writes the same header. A per-session summary CSV (`--session-output`,
  by default `<--output stem>_sessions.csv`) gives calls, makespan, LLM time versus
  tool time, token counts and preemptions. Runs without sessions write exactly the
  columns they always did, so no committed example digest moves. The bundled
  `workloads/agentic-mini.jsonl` and the digested `session_output` scenario in
  `serving/validate.sh` guard it. A scenario listed in `DIGESTED` now also checks
  the md5 of its output files, because a total clock cannot show columns or a
  summary. See
  [Reading the output](https://llmservingsim.ai/docs/simulator/reading-output#per-session-summary).

- The workload loader reports a token-id mismatch. With prefix caching on, it logs
  one summary warning per file when `input_tok_ids` or `output_tok_ids` do not match
  `input_toks` or `output_toks`. The prefix-cache hash chain is built from the ids
  alone, so a prompt token without an id can never hit and output ids shorter than
  the output hide cross-turn reuse, and neither raised an error before. Nothing
  about the run changes, so no clock or digest moves; the tracked Qwen SWE-bench
  file, whose ids differ from its counts in every call, now says so. The loader also
  skips blank lines, as the bench loader already did, instead of failing on a
  trailing one unless `--num-reqs` stopped it first. See
  [JSONL format → What the loader does and does not check](https://llmservingsim.ai/docs/workloads/jsonl-format#what-the-loader-does-and-does-not-check).

- `scripts/docker-vllm.sh` runs under podman with `CONTAINER_ENGINE=podman`. GPUs
  become CDI devices (`VLLM_GPUS=all` or indices), the cache directories are
  created first because podman refuses a missing mount source, the SELinux label is
  relaxed for bind mounts, and the image name is fully qualified. `VLLM_GPU_ARGS`
  replaces the GPU flags for hosts that expose GPUs another way, and
  `VLLM_DRY_RUN=1` prints the command, with the token redacted, instead of running
  it. The Docker command line is unchanged. GPU access under podman depends on the
  host's CDI specification and needs a GPU host to check. See
  [Installation → vLLM](https://llmservingsim.ai/docs/getting-started/installation/vllm#using-podman-instead-of-docker).

- vLLM 0.33.0 is available as a second GPU environment, for models that only
  0.33 implements. With `VLLM_VERSION=0.33.0`, `scripts/docker-vllm.sh` launches
  `vllm/vllm-openai:v0.33.0` and `scripts/install-vllm.sh` installs
  `vllm==0.33.0`, each with the `nvidia-nccl-cu13==2.30.7` pin its Torch
  requires. `VLLM_CONTAINER_NAME` and `VLLM_VENV` keep the two versions apart,
  any other version is refused, and the default 0.31.0 command is unchanged.
  The profiler, `bench run` and `bench serve` run the same code on both versions
  and check which vLLM interface is present, not the version number. The bench
  disables only the compiler passes vLLM still declares (0.33 removed
  `fuse_gemm_comms`). `bench serve` takes vLLM's serve-argument helpers from
  wherever the installed version keeps them (0.33 moved them). The attention
  warm-up check reads the metadata argument whether it is passed by name or by
  position. Native expert regions select FP8 backends inside vLLM's config
  context. Checked on an A10G with a reduced DeepSeek-R1: coverage on 0.31 is
  unchanged, an EP2 native MoE slice selects the same Triton experts with
  matching timings on both versions, and `bench run` completes on 0.33. With
  Qwen3-1.7B, `bench serve` records a chat call and every startup record on
  both versions.
  DP>1 native MoE components, the fused-router live MoE adapter, the gated
  DeltaNet/KDA warm-up check and FlashInfer's Hopper sparse-MLA cache still need
  0.31.0, and other catalogs and backends are unchecked on 0.33. See
  [Installation → vLLM → Choosing the vLLM version](https://llmservingsim.ai/docs/getting-started/installation/vllm#choosing-the-vllm-version).

- `VLLM_RUN_ARGS` adds flags to the `scripts/docker-vllm.sh` run command as
  given, for a container that must start the way a vLLM recipe starts its own.
  Beam's H200 recipe runs with `--privileged --ipc=host`, so its container
  starts with `VLLM_RUN_ARGS="--privileged --ipc=host"` beside
  `VLLM_VERSION=0.33.0`. Any `--ipc` flag replaces `--shm-size=16g`, since the
  container then uses the host's `/dev/shm`. Under podman, also add
  `--pids-limit=-1`: podman caps a container at 2048 processes and threads,
  which Docker does not. See
  [Installation → vLLM → Choosing the vLLM version](https://llmservingsim.ai/docs/getting-started/installation/vllm#choosing-the-vllm-version).

- `bench run` and `bench serve` record each GPU's memory accounting from vLLM
  under `memory` in `meta.json` and `engine_start.json`. The fields keep vLLM's
  names: `requested_memory`, the weights (`model_memory_usage`),
  `total_consumed`, `peak_activation_memory`, `cudagraph_memory_estimate` and
  the KV budget `available_kv_cache_memory_bytes`. Each worker also records its
  ranks, startup memory snapshot and cache settings. A third read-only worker
  call reads them once after startup; nothing is measured, and nothing uses them
  as an input. They show what a simulator `mem_util` matched to vLLM's block
  count absorbs. The `mem_util` guide now also covers single-engine runs, whose
  `kv_cache.capacity` reads `unknown`: their raw `kv_cache.num_gpu_blocks` is the
  one engine's count, matched as in the RTX 4090 example. Checked on an A10G with
  vLLM 0.31 and 0.33: the KV budget equals
  `requested_memory - total_consumed - peak_activation_memory` and covers the
  recorded block count. With `--kv-cache-memory-bytes` the profiled terms are
  null. See
  [Bench CLI → Memory metadata](https://llmservingsim.ai/docs/reference/bench-cli#memory-metadata).

- The layer-stack resolver reads a declared `mlp_layer_types` list, as vLLM
  0.33's Beam model does. `dense` is a dense MLP and `sparse` the MoE block, and
  the list wins over `first_k_dense_replace`, `decoder_sparse_step` and
  `moe_layer_freq`. Any other value is refused, such as DeepSeek-V4's `hash_moe`,
  which names a different block. A profiling prefix keeps the first N entries
  of `mlp_layer_types` as it does for `layer_types`, including an explicit
  `hf_overrides` value, because Beam's config class refuses either list at any
  other length. On Beam's published config the resolver gives 3 dense and 49
  MoE layers, and 6 layers reach every block type. No shipped model config
  declares the list, so every existing stack and prefix resolves as before and
  no regression clock moves. See
  [Model config → Per-layer stack fields](https://llmservingsim.ai/docs/reference/model-config#per-layer-stack-fields).

- `--moe-backend` picks vLLM's MoE expert kernel in the profiler and `bench run`,
  as vLLM's own flag does; Beam's vLLM recipe sets `triton`. The profiler boots
  every engine with it, the native MoE engine included, and selects each
  target's per-GPU kernel with it: vLLM copies the setting into each MoE layer's
  config, from which every target is resolved. A value other than `auto` is
  recorded in each MoE table's contract as `expert_region.moe_backend_configured`
  and is part of its identity, so a table measured with another backend is never
  resumed or mixed. Without the flag nothing is recorded, so existing contracts
  and their resumes are unchanged, and the variant folder name never changes.
  `profile.sh` and `bench.sh` forward `MOE_BACKEND`; `bench run` and `bench serve`
  (which already took vLLM's flag) record it in `engine_kwargs`. Checked on an
  A10G with a reduced DeepSeek-R1: without the flag, a slice resumes a table
  measured before this change with nothing to re-measure; with `triton` it is
  refused on that table, and a fresh table records `triton` on vLLM 0.31 and
  0.33, with timings within 1.2% of the automatic choice's, since both run Triton
  experts there. `bench run --moe-backend triton` records it and runs
  `TritonExperts`. See
  [Native MoE components → Choosing the expert kernel](https://llmservingsim.ai/docs/profiler/native-moe-components#choosing-the-expert-kernel).

- A catalog entry can name the layer type it measures with `layer_type`, a
  `layer_types` value such as `sliding_attention`. It then claims only calls made
  inside decoder layers of that type, and its time and per-layer divisor count
  only those layers, as an engine holding only that type would. Beam needs it:
  its sliding-window and full-attention layers run the same `Attention` class
  with the same parameter shapes, so the profiler would otherwise average the
  two kernels into one number and divide by both types' calls. The loader
  requires the entry to appear only in its own type's attention block and a
  binding to be typed or untyped throughout. Catalogs without the field are
  unchanged, down to their acquisition identities. Checked on an A10G: on a
  reduced BF16 Beam under vLLM 0.33 (5 sliding layers and 1 full), the two
  attention kernels came out separately, equal for prefill inside the 512-token
  window (median ratio 0.997) and with sliding decode flat beyond it; on a reduced
  DeepSeek-R1 under vLLM 0.31, the new code resumed dense and attention tables
  measured before the change with nothing to re-measure. See
  [Adding a model architecture → Layer-typed entries](https://llmservingsim.ai/docs/profiler/adding-model-architecture#layer-typed-entries).

- The profiler's synthetic KV pages follow vLLM for sliding-window layers. vLLM's
  `SlidingWindowManager` keeps only the window: a request's blocks wholly below
  `history - (sliding_window - 1)` point at the null block and hold no memory. The
  profiler gave such a group a page for every block of history, as for full
  attention, so on Beam's first 6 layers (5 sliding, 1 full) a long-history shot
  needed up to 6× the pages vLLM uses. It now leaves those blocks null too, and
  sizes the attention engine's KV pool pin with the same count. The kernel reads
  only the window, so this changes which shots fit, not what a shot measures.
  Checked on an A10G with a reduced Beam under vLLM 0.33: the pinned pool fell
  from 7,681 to 3,732 blocks and every timing matched the earlier sweep (median
  ratio 1.000 for both kernels, 5th–95th percentile 0.994–1.007). See
  [Output bundle](https://llmservingsim.ai/docs/profiler/output-bundle).

- A catalog can give the attention sweep a shorter engine with
  `attention_stack: one_per_type`: one layer of each attention type, in order of
  first appearance, each with a dense MLP when the model has dense layers. The
  attention category and the skew sweep on its engine use it; other categories
  keep the shortest prefix of the checkpoint's layers. Beam's prefix for
  attention is layers 0–5, five sliding layers and three MoE layers that every
  attention shot would run without measuring; one per type is
  `[sliding_attention, full_attention]` with dense MLPs. The checkpoint must
  declare `layer_types` and `mlp_layer_types` for every layer; an explicit
  `--num-hidden-layers` or depth/schedule `--hf-override` keeps the prefix. The
  stack joins the attention and skew acquisition identities, checked by the
  worker against the model it built, so a table measured on the prefix engine is
  never resumed on this one, and the engine never describes the bundle in
  `meta.yaml`. Catalogs without the field keep their engines and identities.
  Checked on an A10G with a reduced Beam under vLLM 0.33: both attention kernels
  matched the six-layer prefix's timings (median ratio 1.000, 5th–95th percentile
  0.990–1.010), the sweep ran 1.6–1.9× faster, the pinned pool fell to 1,772
  blocks, and the run resumed its own table and refused the prefix engine's. See
  [Adding a model architecture → One layer per attention type](https://llmservingsim.ai/docs/profiler/adding-model-architecture#one-layer-per-attention-type).

- Beam-1.0 can be profiled on vLLM 0.33: a catalog, `profiler/models/beam.yaml`,
  and two model configs, `reflection/Beam-1.0-501B-A23B-FP8` (the checkpoint's
  `config.json`, declaring the FP8 KV cache of its vLLM recipe; see below) and
  `reflection/Beam-1.0-6L16E`, a reduced BF16 Beam
  (6 layers, 16 experts) for rehearsing on one 24 GB GPU. Beam launches most
  per-layer work from Triton functions, not modules, so the catalog binds the
  Q/K norm with RoPE or SSMax, the attention output gate, the dense MLP's
  SiLU-and-multiply, layer 0's input norm and the logit softcap as callables,
  and the per-layer sandwich norms as methods of `BeamDecoderLayer`. The
  sliding-window and full-attention kernels are separate typed entries, timed
  on a one-per-type engine. `python -m serving` runs it: each layer reads its
  own type's attention table, sliding-window reads are capped at the window per
  request, and the native MoE contract records Beam's fp32 router
  (`gate_weight_dtype`, written only when the router's dtype differs from the
  input's, so earlier contracts keep their identity). A reduced Beam profiled on
  an A10G simulates 30 ShareGPT requests to completion, also with its KV pool cut
  to 2,123 blocks (4 preemptions, no leaked blocks). Checked
  on an A10G with the reduced config: `profiler coverage` binds 99.6–99.8% of
  each regime's CUDA time, the rest being the model runner's unscoped input
  preparation; every entry's calls per forward match vLLM's source; and a dense
  and per-sequence slice publishes the same per-call values as coverage, with
  the projections and `lm_head` reading their weights at 74–84% of the card's
  600 GB/s at one token. See
  [Adding a model architecture](https://llmservingsim.ai/docs/profiler/adding-model-architecture#when-you-need-a-new-yaml).

- Native MoE components measure compressed-tensors FP8 experts with per-channel
  weight scales and dynamic per-token activations, the scheme Beam-1.0-501B-A23B-FP8
  ships, on the modular path of an EP > 1 target, as block FP8 already was. The new
  format, `compressed-tensors-w8a8-fp8`, mirrors vLLM's
  `CompressedTensorsW8A8Fp8MoEMethod`: seeded weights get one `amax / 448` scale
  per output row, written by vLLM's `per_block_cast_to_fp8` with a one-row block;
  vLLM's FP8 oracle selects the kernel with the per-channel weight and per-token
  activation keys and vLLM CUTLASS allowed; and the quantization config carries
  per-token and per-channel scales. The one-time fp32 output check and the timed
  DP1 input quantization work as for block FP8, and serving accepts both DP1
  preparations for the new format. Per-tensor and block compressed-tensors
  schemes, FP8 at DP > 1 and compressed-tensors shared experts are refused.
  Checked on an A10G without an engine, under vLLM 0.31 and 0.33: the seeded
  scales follow the rule exactly and dequantize to within 2.5% of the seeded
  values; vLLM's quantization config builder, given the format's scales,
  produces per-token, per-channel FP8 with no block shape; and block FP8 keeps
  its layer state and configuration. The A10G cannot run FP8 expert kernels, so
  the format first runs a kernel on Hopper. See
  [Native MoE components → Compressed-tensors per-channel FP8](https://llmservingsim.ai/docs/profiler/native-moe-components#compressed-tensors-per-channel-fp8).

- Native MoE components cover expert parallelism off, vLLM without
  `--enable-expert-parallel`, where every GPU holds every expert at `1/TP` of its
  width, routes all tokens and all-reduces the output over TP. `--ep 1` selects that
  target for each TP > 1, DP1 pair (`MoeTarget(tp=N, dp=1, ep=1)`), beside full EP;
  without `--ep` only full EP is planned, as before. Rank 0 is measured, since every
  rank runs the same shapes. The expert configuration is vLLM's own for that layout,
  so it derives the `I/TP` width and selects the expert kernel for it; quantized and
  shared experts take the modular path, the shared expert at `1/TP` width.
  `profile-moe-ranks.sh` accepts `EP=1` at `DP=1`. The simulator reads that table for
  an instance with `ep_size: 1` at TP > 1: every TP rank gets the same expert block,
  routed at EP1, and the block closes with the TP all-reduce of `[tokens, hidden]`.
  Expert parallelism off at DP > 1, widths that do not divide by TP and block-FP8
  shards that split blocks are refused. Checked on an A10G: the reduced Beam's TP2 and
  TP8 tables and the reduced DeepSeek-R1's TP2 table, shared expert included, match an
  fp32 computation over the same sharded weights to 0.42%, as the full-EP ranks do;
  TP8 takes 0.27 of TP2's time at one weight read, with both at 77-82% of the card's
  memory bandwidth; and the simulated R1 at TP2 with `ep_size: 1` emits two identical
  expert blocks closed by the all-reduce. See
  [Native MoE components → Expert parallelism off](https://llmservingsim.ai/docs/profiler/native-moe-components#expert-parallelism-off).

- The simulator sizes compressed-tensors checkpoints with FP8 weights scaled per
  output channel and dynamic per-token FP8 activations, as vLLM stores them: FP8
  values plus one fp32 scale per row of each rank's shard, for linears and experts.
  Their `ignore` list may only leave unquantized the LM head, the token embedding and
  the MoE router gate, matched the way vLLM matches it; other compressed-tensors
  schemes and ignore entries are refused at startup, as before. A config without a
  floating dtype is sized at bf16, which is what vLLM resolves on Ampere and newer
  GPUs, where activations used to fall back to the weight width. A catalog `moe`
  entry can declare `router_weight_dtype`, the dtype a model builds its router at:
  Beam's is fp32. The Beam catalog's new layer names are sized after vLLM's Beam
  modules, its sliding-window attention reading at most `sliding_window` cached keys
  per sequence. Beam-1.0-501B-A23B-FP8 comes to 501.27B parameters, its published
  size, and 58.83 GiB of weights per GPU at TP8/EP8. No shipped configuration changes:
  every other config declares a floating dtype, and Kimi-K3's MXFP4 compressed-tensors
  scheme stays refused. See
  [KV cache and memory → Model weights per GPU](https://llmservingsim.ai/docs/simulator/scheduling/kv-cache-and-memory#1-model-weights-per-gpu).

- `reflection/Beam-1.0-501B-A23B-FP8` declares an FP8 KV cache in its
  `quantization_config.kv_cache_scheme` (8-bit float, per tensor, symmetric),
  carrying the `--kv-cache-dtype fp8` of Beam's vLLM recipe, which the checkpoint
  leaves to the flag. The simulator takes no dtype input, so the cache precision
  comes from the config, as the FP8 KV cache example describes: it reads the
  `compressed-tensors-kvfp8` bundle and sizes the cache at one byte per element.
  vLLM treats the declaration as it treats the flag, and with no KV scales in a
  checkpoint both use unit scales. Profile Beam with `--kv-cache-dtype fp8`, since
  the profiler names its folder from the flag. `profiler plan-skew` now reads the
  folder `profile` writes for the same flags, so `--kv-cache-dtype`, `--dtype` and
  `--variant` select it as they do for `profile`; it used to ignore all but
  `--variant`. Serving names an `fp8_e5m2` KV variant `-kvfp8e5m2`, as the profiler
  does. The FP8 KV cache example's config excerpt now carries the `strategy` and
  `symmetric` fields vLLM requires. See
  [FP8 KV cache](https://llmservingsim.ai/docs/examples/memory-tiers/fp8-kv-cache).

- The simulator holds a sliding-window model's KV cache the way vLLM 0.33's hybrid KV
  cache manager does, rather than charging every layer for every token. Layers form
  vLLM's KV cache groups, which share one block pool; Beam-1.0's 9 full and 43
  sliding layers become one full group and five sliding groups. A sliding group frees
  the blocks below its window before each allocation, counting only processed tokens,
  since a step still in flight reads them. The full-sequence admission gate caps a
  sliding group at vLLM's per-request reservation, and a prefix hit has to suit every
  group: the full layers' cached prefix, cut to where the window's preceding blocks are
  still cached. Pipeline parallelism, P/D, `--prefix-storage CPU`/`CXL`, speculative decoding and
  attention offloading are refused at startup for such a model. Models without
  sliding-window layers keep their single block table, so no recorded result moves.
  The KV cache manager's self-test checks each rule on hand-derived cases, and Beam at
  TP8 on an H200 with an FP8 cache gets 2,048,705 blocks of 9 layers' pages. See
  [KV cache and memory](https://llmservingsim.ai/docs/simulator/scheduling/kv-cache-and-memory#sliding-window-layers-kv-cache-groups).

- A ShareGPT workload for Beam-1.0-501B-A23B-FP8,
  `workloads/sharegpt-beam-1.0-501b-a23b-300-sps10.jsonl`, with its generator
  template `workloads/examples/gen-beam-1.0-501b-a23b.sh`. Beam's tokenizer is
  Qwen3's with 12 special tokens added after Qwen3's last ID, and each request of
  the Qwen3 ShareGPT workload encodes to the same token IDs with it, so the file is
  a copy of `sharegpt-qwen3-30b-a3b-300-sps10.jsonl`, as the Qwen3-32B file is. See
  [Workloads](https://llmservingsim.ai/docs/workloads/overview#bundled-workload-files).

- An A10G test bundle for Beam-1.0-6L16E, the reduced BF16 Beam, and four
  `serving/validate.sh` scenarios that run it: `sliding` (TP1),
  `saturated_sliding` (TP1 with the 16,384-block pool vLLM held under a 1 GiB KV
  budget), `sliding_tp_ep` (TP2 with EP2, Beam's recipe layout) and
  `sliding_tp_ep_off` (TP2 with expert parallelism off). Each moves, or stops,
  when a Beam fix is reverted: per-layer MLPs from `mlp_layer_types`, Beam's layer
  sizes and fp32 router weight, the hybrid KV manager's window freeing and its
  startup check, and experts sharded over TP. The bundle,
  `profiler/perf/A10G/reflection/Beam-1.0-6L16E/bf16`, holds TP1 and TP2 tables
  measured under vLLM 0.33, with a skew fit at TP1 only, and
  `profiler/perf/A10G/hardware.yaml` records the card's spec with no interconnect,
  since the host has one GPU. Profiler-side changes, the per-request
  sliding-window read size and FP8 sizing stay unguarded; see
  [Validating changes](https://llmservingsim.ai/docs/contributor/validating-changes#when-the-existing-scenarios-dont-cover-what-you-changed).

- `profiler/profile-beam-h200.sh` profiles Beam-1.0-501B-A23B-FP8 on 8×H200
  under vLLM 0.33. It is staged like the DeepSeek-R1 driver and uses the same
  limits: 16384 tokens, 513 sequences, and the whole context window as the
  attention reach. Every command carries the `--kv-cache-dtype fp8 --moe-backend
  triton` of Beam's vLLM recipe, so the output is the `compressed-tensors-kvfp8`
  folder the simulator reads. Both of the recipe's single-node layouts get MoE
  tables: `STAGE=moe` measures TP8 with EP8 and `STAGE=fast` TP8 with expert
  parallelism off. Skew is measured at TP8 only, the one degree Beam runs at.
  `configs/cluster/beam_single_instance.json` (TP8, EP8) and
  `beam_tp8_ep1_single_instance.json` (TP8, expert parallelism off) carry the R1
  configs' H200 settings; each layout's `mem_util` is to be calibrated to its
  bench run. Nothing has run on an H200 yet, and no regression scenario uses
  these configs.

- Native MoE sweeps check their largest expert point against free memory before
  timing any point. The weight banks that keep the weights cold and a scratch
  reserve that grows with the row count must fit, and a point that does not now
  fails in the first minute, with the banks, reserve and free memory, instead of
  when the sweep reaches it. See
  [Native MoE components → Memory preflight](https://llmservingsim.ai/docs/profiler/native-moe-components#memory-preflight).

- The engine that runs attention and the skew sweep pins its KV pool to what the
  plan can use. vLLM gives the pool everything its utilization leaves, and the
  temporaries of a shot that carries history (MLA's context decompression, a wide
  decode batch's split buffers) need the room the plan's own KV never touches. The
  bound is computed from the limits alone, so the plan, its resume keys and the
  recorded engine limits come from the natural boot and do not change; only the
  engine that fires the shots is rebooted, once, with the pool sized from the
  worker's own page accounting (hybrid models' recurrent state pages included).
  A pool that would not be smaller keeps the natural engine. An out-of-memory error
  names the flags that shrink the plan. `profile-deepseek-h200.sh` takes
  `GPU_MEMORY_UTILIZATION`. See
  [KV pool and memory during a sweep](https://llmservingsim.ai/docs/profiler/running#kv-pool-and-memory-during-a-sweep).

- Profiles record the KV cache dtype vLLM resolved,
  `engine_resolved.per_tp[tp].kv_cache_dtype`, read in the worker after the
  model is built, and the simulator sizes the KV cache from it. vLLM picks the
  format per attention backend: sparse MLA (DeepSeek-V3.2, GLM-5) caches
  `fp8_ds_mla` under `FLASHINFER_MLA_SPARSE_SM120` but bf16 (`auto`) under
  `FLASHMLA_SPARSE`, which the checkpoint alone cannot tell apart. A recorded
  `auto` is the floating dtype and any `fp8*` format one byte per element.
  Bundles without the field, every shipped one included, keep the
  config-derived rule, so no regression clock or example moves. See
  [Output bundle → engine_resolved](https://llmservingsim.ai/docs/profiler/output-bundle#engine_resolved).
- Regression scenarios that move when the MLA sizing, host-copy, P/D and
  runner fixes below are reverted. `saturated_mla` and `saturated_mla_pp` fill
  the KV cache of the reduced 16-layer DeepSeek-V3.2 checkpoint at PP1 and PP4,
  `mla_pp_cpu_pool` builds its shared CPU prefix pool, `pd_mla` runs it as a
  prefill/decode pair over a deliberately slow link, and `moe_pp_v2_runner`
  declares Model Runner V2 for a MoE pipeline. The shared expert's TP split and
  an MLA cache's single host copy at TP > 1 still need a TP > 1 MLA bundle. See
  [Validating changes](https://llmservingsim.ai/docs/contributor/validating-changes).
- Native MoE component acquisition for FP8 experts of an EP > 1 target at DP1.
  vLLM's `Fp8MoEMethod` checkpoints (block scales, dynamic activations) now take
  the modular path, so each rank is timed with the kernel vLLM selects for the
  target — FlashInfer CUTLASS for block FP8 on Hopper — rather than the EP1
  engine's. Seeded weights are stored in the checkpoint's FP8 block layout, one
  kernel call is checked against an fp32 reference before any timing, and the
  DP1 input quantization is timed inside `experts`. Serving loads these tables
  with either preparation label. Per-tensor and static FP8, and FP8 at DP > 1,
  are refused. See
  [Native MoE components → FP8 experts](https://llmservingsim.ai/docs/profiler/native-moe-components#fp8-experts-on-the-modular-path).
- `--moe-ranks` for `slice --group moe`: measure only the listed EP ranks, so
  one process per GPU can acquire a native MoE target in parallel on one output
  root. Each rank keeps its own table and lock. A rank outside every selected
  target fails before engine startup. Once every rank of a deployment is
  published, a CPU-only rank cross-check logs each rank's time ratio to the
  other ranks at the same points; it reports and changes no data. The default
  remains one process measuring every rank in turn.
  `profiler/profile-moe-ranks.sh` runs one deployment's ranks for any MoE
  model (`MODEL`, `HARDWARE`, `TP`, `DP`; EP is TP×DP), one process per
  visible GPU, each GPU taking several ranks in turn when there are fewer GPUs
  than ranks. See
  [Native MoE components → Acquire](https://llmservingsim.ai/docs/profiler/native-moe-components#acquire-a-deployment-matched-table).
- Native MoE component acquisition for the shared expert of an EP > 1 target.
  A model with a shared expert, such as DeepSeek-V3/R1, gets a `shared_experts`
  component, timed on the rank's local rows. The runner's own module is copied
  with both linears rebuilt at a TP rank's width, using the same vLLM classes
  and quantization. One call is checked against an fp32 reference. The copy is
  timed with the runner's routed scale and add. Admission goes by module
  structure, not model family. Sequence-parallel MoE and gated shared experts
  are refused, and models without a shared expert keep unchanged contracts.
  Serving charges the component on local rows after the routed experts and
  before the TP reduction. The serial charge is an upper bound where vLLM
  overlaps the shared expert. No shipped bundle has such a table yet; its
  regression scenario will come with the first DeepSeek-R1 bundle. See
  [Native MoE components → Shared experts](https://llmservingsim.ai/docs/profiler/native-moe-components#shared-experts-on-the-modular-path).
- Per-request expert routing, recorded on the bench and replayed by the
  simulator. `bench run --record-routed-experts` (`RECORD_ROUTED_EXPERTS=1` in
  `bench.sh`) saves every request's routing to `routed_experts.npz`: the top-k
  expert IDs of each processed token at every layer, keyed by `request_id`,
  through vLLM's own `enable_return_routed_experts` capture. It needs no source
  patch and works with CUDA graphs; vLLM requires Model Runner V2 and prefix
  caching and refuses it at PP > 1 or with Nixl P/D. `meta.json` describes the
  capture. Runs stay usable as latency references; an A10G test moved mean
  latencies by under 1%, and the docs advise rechecking on the target.
  `--expert-routing-policy CAPTURED --routed-experts <run dir>` replays it: each
  MoE layer routes the token positions its step schedules (every member's in a
  DP+EP round), with block copy off. A capture that does not match the dataset
  and `--num-reqs` is refused at startup, as are agentic sessions and
  speculative decoding or sub-batch interleaving on MoE instances. Padding rows
  carry no captured routing; vLLM's grouped top-k router (DeepSeek/GLM) still
  routes them on the modeled backend, and that work is not charged. No
  regression scenario carries a capture yet; one will come with the first
  DeepSeek-R1 bundle. See [Bench CLI](https://llmservingsim.ai/docs/reference/bench-cli)
  and [MoE expert routing → CAPTURED](https://llmservingsim.ai/docs/simulator/moe-expert-routing#captured-the-workloads-own-routing).

- Kernel records on both sides of a benchmark comparison. `bench run` records
  `kernels` in `meta.json`: each attention-like layer class with the backend it
  resolved to, and each MoE layer's quant method, experts and prepare/finalize
  classes. New profiles record `attention_backends` per TP under
  `engine_resolved`. `bench validate` compares them for every bundle in the
  cluster config (`--cluster-config`, by default the sim log's header) and
  warns when the benchmark ran other attention backends or MoE experts than the
  profile measured; plots and summaries are unchanged. Older runs and bundles
  are skipped. See
  [Bench CLI → Kernel check](https://llmservingsim.ai/docs/reference/bench-cli#kernel-check).
- A warning when an attention lookup goes past what was profiled. The simulator
  now says once per kernel, TP and axis when a query passes the profiled top of
  the prefill-chunk, prefill-key, decode-count or decode-KV axis, naming the flag
  that widens it. The startup warning compares only the runtime limits, so a
  trace whose context outran `--attention-max-kv` was extrapolated silently.
  Lookups and every regression clock are unchanged, and enabled skew fits stay
  valid. See
  [Troubleshooting → Attention lookup above the profiled range](https://llmservingsim.ai/docs/getting-started/troubleshooting#attention-lookup-above-the-profiled-range).

### Changed

- A MoE instance with `ep_size: 1` at TP > 1 now needs a native table with experts
  sharded over TP, and stops with the `slice` command that acquires it when the bundle
  has none. It used to fall back to the whole-block `moe.csv`, which charged every GPU
  the full width of whole experts and closed the block without vLLM's TP all-reduce.
  No regression scenario or bench example uses that layout. The cluster README's
  description of `deepseek_r1_tp8_ep1_single_instance.json` now names the table it
  needs.

- Idle time is skipped instead of stepped through. While nothing runs, ASTRA-Sim
  advances the simulated clock 1 ms at a time and the frontend answers "pass" to
  every step, for every idle NPU: a tool wait of 60 s was 60,000 rounds of messages.
  The documented jump to the next arrival never took effect, because the next report
  overwrote it with ASTRA-Sim's own clock. The frontend now keeps an offset on top of
  that clock and adds the gap to it when nothing is waiting, running or in flight on
  any instance and no data-parallel round is queued. The jump stays on the same 1 ms
  grid, stops at the step that picks the next arrival up and stops short of the next
  periodic log boundary, and the `pass <deadline>` sent to ASTRA-Sim is converted back
  to its clock, so results are unchanged: the eight digested scenarios reproduce every
  clock, per-request, per-session and heartbeat digest recorded with the old stepping,
  and so do the power and energy lines. A mostly-idle run is about three times faster
  (a closed loop with 60 s of setup and 20 s of teardown per task: 17.7 s to 5.6 s on one
  instance, 33.9 s to 9.7 s with tensor and pipeline parallel). Python only: no change to
  ASTRA-Sim and no rebuild. See
  [Request lifecycle → Stage 2](https://llmservingsim.ai/docs/simulator/request-lifecycle#stage-2-waiting-for-arrival-time).

- A long session run holds less memory and does less work per step. The scheduler
  no longer walks every indexed block hash of the cache pool on each step to fill
  `Batch.kv_size`, which nothing reads. The token ids a call carries are dropped
  once their last reader is done with them: a row's ids once the call is released
  to a scheduler (immediately when prefix caching is off, since they are never
  read), and a finished request's ids and block hashes at completion. A prefill
  instance still keeps them, because it hands the request to a decode instance.
  Results do not change. The whole workload file is still read up front, so the
  peak is reached at load, at roughly one Python int (about 36 bytes) per token id,
  and falls as calls finish. See
  [Agentic sessions → Gotchas](https://llmservingsim.ai/docs/workloads/agentic-sessions#gotchas).

- Native MoE component acquisition picks the expert format from the routed
  experts' own vLLM quant method instead of the checkpoint's quantization
  config, so experts a quantized checkpoint leaves unquantized (on
  `Fp8Config`'s ignore list) take the unquantized modular path rather than the
  live one. Each format is one class in `profiler/core/hooks/moe_quant.py`
  (unquantized and FP8), mirroring vLLM's per-format oracle steps, and FP8
  weights use the platform's FP8 dtype. Unquantized contracts are unchanged,
  so existing tables stay valid. See
  [Native MoE components → Expert formats](https://llmservingsim.ai/docs/profiler/native-moe-components#expert-formats).
- Detect MLA with vLLM 0.31's own `use_mla` rule — the text tower's model type
  on vLLM's MLA list, a causal model, and `kv_lora_rank` — instead of
  `kv_lora_rank` alone. One helper, `kv_cache_layout`, now decides the latent
  cache shape, the MLA layer shapes and the host copy's replicated layout
  together. Where the rule and `kv_lora_rank` disagree, the model is refused at
  startup instead of being sized as grouped-query attention: a DeepSeek-V4
  config, which vLLM serves with MLA but which has no `kv_lora_rank`, and a
  `kv_lora_rank` under a model type vLLM does not serve with MLA. Every shipped
  model keeps its cache shape, and no regression clock or example moves. See
  [KV cache & memory → KV is not one shape](https://llmservingsim.ai/docs/simulator/scheduling/kv-cache-and-memory#kv-is-not-one-shape).
- The DeepSeek-R1 cluster configs (`configs/cluster/deepseek_r1_*.json`) state
  their H200 memory and model runner. `npu_mem.mem_size` is 140.4 GiB, the
  total `nvidia-smi` lists for an H200, until an H200 profile records CUDA's
  own total; `mem_util` is 0.92, vLLM's default since 0.20, instead of the
  simulator's 0.9, and is not fitted to a benchmark (the cluster-config guide
  now says to state 0.92 for any vLLM 0.20+ deployment); and
  `cudagraph.runner: "v2"` makes graph padding and pipeline admission follow
  the Model Runner V2 that vLLM 0.31 serves R1 with. R1's KV pool at TP8/EP8
  grows from 47.4 to 49.6 GiB per GPU. No regression scenario uses these
  configs.
- `profiler/profile-deepseek-h200.sh` acquires the TP8/EP8 MoE tables.
  `STAGE=moe` runs them through `profiler/profile-moe-ranks.sh` (`EP`,
  default 8), one process per visible GPU (`CUDA_VISIBLE_DEVICES=0` measures
  every rank on one GPU), and fails if any rank fails; `STAGE=full` now runs
  fast, moe and skew in turn.
  `SMOKE=1` also measures EP8 rank 0's MoE components and writes a scratch
  output root, so its tiny grid no longer blocks the real run from resuming.
  It runs verbose by default (`VERBOSITY=--silent` overrides), because the expert
  and shared-expert output checks log from inside the vLLM worker and appear in
  no other mode.
  `STAGE=skew` no longer passes `--ep 1`, which the CLI refuses with
  `--only-skew`. The attention chunk factor returns to the profiler default
  2.0, and the script's comments no longer describe nearest-neighbour lookup
  or MoE priced from an EP1 table. The untested `TARGET=v4flash` branch is
  removed. The attention and skew reach is no longer pinned to 32768: the
  script leaves `--attention-max-kv` to the profiler's default, R1's whole
  context window, so a trace that reaches tens of thousands of tokens is
  measured instead of extrapolated (`ATTENTION_MAX_KV` still bounds a trial
  run). The limits are 16384 tokens and 513 sequences (were 4096 and 256):
  vLLM's offline H200 default fits a 10K-token prompt in one step, and a mixed
  (prefill plus decode) shot needs one request more than its decodes, so mixed
  shots reach only the largest decode-count grid value below the profile's cap
  (181 at 256, 362 at 512, 512 at 513). Above that a mixed lookup is flat in the
  decode count, so profile above the runtime cap and run the bench and simulator
  at 512 or fewer. The script documents a staged run:
  a trial at 2048/128 is extended by the default run, which skips what the trial
  measured for the ordinary tables, while skew and the native MoE tables run once
  at the final limits.
- Native MoE expert components are timed once per point and published as
  measured. The lower-bank control pass and its 3% stability gate are removed:
  GPUs are not deterministic, so a gate that allowed no miss refused whole
  tables (on an A10G, a few of about 690 Qwen3-30B points jump between two
  timings), only after the run had finished, and a rerun reused the same raw
  rows and refused again. The measured arm is unchanged (same banks, rotation
  cycles, warmup and forwards), so each point costs one timed pass instead of
  two. New contracts carry policy `single-pass-rotated-weight-cycles` and no
  `conditioning_summary`; the shipped Qwen3-30B tables, policy
  `rotated-weight-cycles`, still load and no regression clock moves. Nothing
  rejects two processes sharing a GPU any more, so give each its own, and
  judge a table by `rank_cross_check`. Remeasure a published bundle into a new
  output root, because resume refuses to continue under the changed policy. See
  [Native MoE components](https://llmservingsim.ai/docs/profiler/native-moe-components).

### Fixed

- The native MoE memory guard told users to lower `--gpu-memory-utilization`, which
  the component engine ignores (its KV cache has a fixed size). The error now reports
  the banks, scratch reserve and free memory, and names `--max-num-batched-tokens`.

- Decide sequence-parallel MoE with one rule,
  `moe_deployment.sequence_parallel_moe`, shared by the memory model, the native
  MoE tables and the profiler. The memory model used to read a missing catalog
  flag as "not sequence-parallel" while the other two refused it; a TP>1 × DP>1
  MoE deployment without an audited `sequence_parallel` flag is now refused
  everywhere. DeepSeek-V3/R1's catalog declares `sequence_parallel` and
  `attention_sequence_parallel`, as vLLM 0.31's `deepseek_v2.py` runs it, so
  R1 at TP8 × DP2 holds its shared expert whole (43.54 GiB per GPU, not 41.46)
  and is refused before its first trace: attention-wide sequence parallelism is
  not implemented yet. `deepseek_r1_dp_ep.json` is kept for when it is. No
  regression clock or example moves. See
  [Parallelism mechanics](https://llmservingsim.ai/docs/simulator/parallelism-mechanics#attention-wide-sequence-parallelism).
- Size tensors between layers at the checkpoint's floating (activation) dtype
  instead of its weight dtype: layer inputs and outputs, pipeline-stage
  transfers, TP collectives, MoE dispatch, combine and restore payloads and,
  on a quantized checkpoint without a KV scheme, the KV cache. A quantized
  checkpoint such as DeepSeek-R1 (FP8 weights, W8A8 GEMMs, bf16 between layers)
  had all of these at 1 byte per element, and the native MoE check refused its
  bf16 component tables. The token-id input is now a fixed 4 bytes per token,
  vLLM's int32 input-ID buffer, instead of a multiple of a dtype width, which
  gave FP8 checkpoints 2 bytes. Unquantized checkpoints are unchanged.
  `sparse_mla` (+0.025%) and `spec_sparse_mla` (+0.055%) move because
  DeepSeek-V3.2's FP8 pipeline-stage transfers double; the
  DeepSeek-V3.2-Exp-16L64E example moves by at most 3.4 µs per request. See
  [CLI flags → Precision](https://llmservingsim.ai/docs/reference/cli-flags#precision).
- Size per-GPU weights as vLLM stores them, per role and with their
  quantization scales. On a quantized checkpoint the layers vLLM never
  quantizes — embeddings, the LM head, norms, the MoE router gate and linears
  it builds without a quant config, such as DeepSeek-V3.2's indexer key
  projection — keep the floating dtype; FP8 linears and experts add one fp32
  scale per `weight_block_size` block; a shared expert is TP-sharded under
  expert parallelism too (replicated only under sequence-parallel MoE) instead
  of held whole on every rank; and an MLA layer also holds the `W_UK` / `W_UV`
  copies vLLM derives from `kv_b_proj`. DeepSeek-V4's MXFP4 routed experts
  (`expert_dtype`) are sized at 4 bits plus one 1-byte scale per 32 values.
  DeepSeek-R1 at TP8/EP8 comes to 79.53 GiB per GPU instead of 81.04 GiB.
  Unquantized checkpoints without MLA or a shared expert are unchanged, and no
  example output moves: the DeepSeek-V3.2-Exp-16L64E example's KV pool shrinks
  from 48,802 to 45,452 blocks without saturating. See
  [KV cache & memory → Model weights](https://llmservingsim.ai/docs/simulator/scheduling/kv-cache-and-memory#1-model-weights-per-gpu).
- Refuse, at startup, a checkpoint whose weight quantization cannot be sized
  — any `quant_method` other than `fp8`, or an `fp8` ignore list — instead of
  sizing it as bf16. Kimi-K3 (compressed-tensors) is unaffected: it runs only
  through its native duration-only trace replay, which sizes weights from the
  observed native layouts.
- Follow the instance's declared or observed `cudagraph.runner` in the
  scheduler's async-scheduling rule at `pp_size > 1`. vLLM 0.31 runs Model
  Runner V2 for every model unless an unsupported feature forces V1, but the
  scheduler applied vLLM 0.28's rule (V2 only for non-MoE, non-hybrid stacks)
  even when a MoE or hybrid instance declared `runner: "v2"`. Without a
  declared or observed runner the 0.28 rule still applies, so no regression
  clock moves. See
  [Continuous batching](https://llmservingsim.ai/docs/simulator/scheduling/continuous-batching).
- Size host prefix-storage copies (`--prefix-storage CPU` / `CXL`) the way
  vLLM's native offloading stores them. An MLA cache at TP > 1 and PP 1 is
  written by TP rank 0 only and held once; a replicated cache otherwise once
  per TP rank instead of once per GPU. A shared pool for an MLA model at
  TP > 1 or PP > 1 used to stop at startup because the pool and its
  instances disagreed on the block size, and each GPU's recall now loads the
  single host copy. GQA models are unchanged and no regression clock moves.
  See [KV cache & memory](https://llmservingsim.ai/docs/simulator/scheduling/kv-cache-and-memory).
- Count only one pipeline stage's layers in a GPU's replicated KV caches (MLA
  latents, sparse-indexer keys). TP does not divide them, but a PP stage holds
  only its own layers' caches, and every GPU was charged all of them:
  DeepSeek-R1's KV pool came out 1.97× too small at TP8/PP2 and 7.62× at
  TP1/PP8. A GPU now holds the fullest stage, `ceil(layers / pp)` layers (the
  window `get_weight()` uses), plus the drafter's layers. GQA caches and PP1
  runs are unchanged. The PP sparse scenarios' pools grow 12–26× (DeepSeek-V3.2,
  GLM-5) and 2.2–2.6× (MiniMax-M3) without saturating, so no regression clock
  moves. See
  [KV cache & memory → KV is not one shape](https://llmservingsim.ai/docs/simulator/scheduling/kv-cache-and-memory#kv-is-not-one-shape).
- Ship the KV cache on P/D runs for blocks without a `qkv_proj` row. The
  prefill trace put each layer's KV send only on `qkv_proj` and the Chakra
  converter sent only after layers named `*v_proj`, so MLA models
  (DeepSeek-R1, DeepSeek-V3.2, GLM-5) and MiniMax-M3's sparse layers moved no
  KV from prefill to decode at all. Such a block now carries the send on its
  last row in the catalog's `attention` category (`attention`,
  `sparse_attention`, or DeepSeek-V3.2's native `dsa_attention_tail`), sized
  from the layer's own cache shape (an MLA latent is whole on every TP rank,
  so each rank ships all of it). A prefill layer that caches KV but has no
  such row is refused instead of shipping nothing. The converter recognises a
  send by `comm_type` `NONE` with `comm_size` above 0, and the simulator
  refuses that pair on any row but the chosen carrier. GQA P/D graphs are
  byte-identical and no regression clock moves. Reinstall Chakra
  (`scripts/compile.sh`) to pick up the converter. See
  [Trace format → comm_size without a collective](https://llmservingsim.ai/docs/reference/trace-format#comm_size-without-a-collective).
- Bind DeepSeek-V3/R1's MLA query up-projection alone (`mla_q_b_proj`), and
  claim the MLA wrapper's own copy kernel (`mla_glue`). vLLM 0.31 calls
  `q_b_proj` in the MLA wrapper on every step but `kv_b_proj` only inside
  `MLAAttention`, for prefill. The catalog's merged `mla_b_proj` therefore also
  claimed the `kv_b_proj` GEMM that `attention` owns: `profiler coverage`
  reported that shared CUDA activity in prefill and mixed batches, and
  acquisition rejects it. The wrapper's write of the rotated query half back
  into `q` was CUDA work no entry measured. `kv_b_proj`'s weight moves to the
  `attention` row, so this leaves DeepSeek-R1's per-GPU weight unchanged. The
  DeepSeek-V3.2 and GLM-5 catalog keeps vLLM 0.28's merged
  `mla_b_proj`, and no regression clock moves. See
  [KV cache & memory → Model weights](https://llmservingsim.ai/docs/simulator/scheduling/kv-cache-and-memory#1-model-weights-per-gpu).
- Stop refusing native MoE expert queries that lie inside the measured support.
  SciPy's point location can return a neighbour of the simplex that holds a query
  when simplices are thin, and the lookup then raised "no nonnegative
  interpolation weights" (about 5 in a million random feasible queries on the R1
  EP8 plan; default BALANCED routing never hit it). When the returned simplex
  fails the weight test, the lookup now tests every simplex and refuses only if
  none holds the point, so it still never extrapolates. Answers the old lookup
  gave are unchanged, and no regression clock moves. See
  [Native MoE components](https://llmservingsim.ai/docs/profiler/native-moe-components).
- A full `profile` no longer leaves its bundle inconsistent when the native MoE
  step fails or is refused. MoE ran before the TP-stable copies and `meta.yaml`, so
  re-running at larger limits (which a changed MoE plan refuses, as it needs a
  new output root) skipped both: TP-stable layers in the other TP folders kept the
  earlier run's points, and `meta.yaml` kept its limits and attention grid. MoE
  now runs last. The refusal still ends the run with its error. See
  [Running the profiler → Extending a sweep to larger limits](https://llmservingsim.ai/docs/profiler/running#extending-a-sweep-to-larger-limits).

## [v1.3.0] - 2026-10-19

Version 1.3.0 upgrades profiling and benchmarking to vLLM 0.31.0 / CUDA 13
and accelerates acquisition with a lightweight profiler. It adds Kimi-K3
catalog and duration-replay integration, improves DeepSeek-V3.2, MiniMax-M3
and Qwen hybrid-model handling, and refreshes Llama and Qwen profiles and
benchmark accuracy ([#77](https://github.com/casys-kaist/LLMServingSim/pull/77)).
The shipped simulator remains the Python frontend with ASTRA-Sim; the
native simulator and replacement network backend are not part of this update.

### Added

- Kimi-K3 configuration and catalog with admitted local eager profiling,
  configuration-derived KDA/MLA/residual geometry and opt-in contextual duration
  replay. Ordinary serving, resident-capacity admission and distributed accuracy
  are not certified by this path. Native DeepSeek-V3.2 acquisition similarly
  uses an explicit duration-only replay contract.
- Declarative function, method and native-operator capture boundaries, exact
  invocation contexts and coordinated fused/unfused component layouts. CUDA
  activity supplies latency; CPU scopes establish ownership only.
- Recorded worker CUDA-graph observations and CPU-only `import-execution` for
  matching profile bundles. Explicit instance settings remain authoritative.

### Changed

- Align Docker and bare-metal GPU environments on vLLM 0.31.0 / CUDA 13.
  Remove the upstream-fixed SM120 sparse-MLA backport; retain the MiniMax-M3
  MTP namespace patch and optional diagnostic patches.
- Replace layerwise tracing with lightweight PyTorch/Kineto capture for
  ordinary and skew profiling, including CUDA copies and memsets. Keep eager
  measurements distinct from target graph replay and its execution-shape rules.
- Reduce recorded Qwen3-32B TP2 end-to-end skew acquisition from 17 h 12 min
  to 2 h 41 min (roughly 7x), for approximately 25,500 batch configurations
  with nine timed forwards each. This includes preparation, timing, extraction
  and checkpoint writing within the skew stage, not the entire profiling sweep.
- Include serving capture coordinates in acquisition grids. Uncovered ranges
  default to geometric factor 2, with square-root-of-two attention request
  spacing; users can override the factors and target `--cudagraph` settings.
  Match observed policies when available and model MRV1/MRV2 dispatch separately.
- Default new MoE acquisition to eager native components at DP1. Select
  deployments with `--tp`, `--dp` and optional `--ep`; independently sample
  input rows, active local experts and local assignments. Preserve native
  quantized weights/backends in admitted local execution. Historical
  whole-block tables remain readable, but are no longer acquired.
- Consolidate measurement methods, runtime facts and per-TP publication records
  in the variant-root `meta.yaml`; CSVs hold coordinates and timings. Use
  descriptive policy names and semantic/API/backend guards instead of exact
  library-version or source-hash execution vetoes.
- Preserve vLLM's default benchmark communication-backend choice, with explicit
  custom-all-reduce opt-out. Keep all-reduce/RMS and GEMM/communication compiler
  fusions disabled and retain observed settings and inherited environment.
- Refresh RTXPRO6000 Llama and Qwen TP1/TP2 profiles, primitive-calibrated
  hardware links and official benchmark artifacts. Maximum absolute errors
  across the fifteen TTFT, TPOT and latency statistics are 0.682% for Llama
  TP1, 0.456% for Qwen3-32B TP2 and 1.197% for Qwen3-30B TP1/DP2/EP2;
  these results apply to the recorded workloads and deployment configurations.
  See the [validation results](https://llmservingsim.ai/docs/validation).

### Fixed

- Forward the ShareGPT generator's repetition-penalty option to vLLM sampling,
  including its default of `1.1`; `1.0` disables the penalty. Existing workload
  files are unchanged; newly generated outputs can differ.
- Preserve attention head widths, explicit layer-type prefixes, nested config
  overrides, dense-MLP TP widths and checkpoint precision through native config
  reloads; reject ambiguous catalog claims.
- Allocate synthetic histories from the shared physical KV pool without
  overwriting null or other groups' pages. Prepare typed/packed MLA/indexer
  caches, native packed dummy experts and KDA buffers under their layout rules.
- Correct GPU-activity ownership and Phi-MoE residual accounting; restore the
  Qwen GDN output-projection TP reduction. Bind MiniMax-M3 sparse lookups to
  measured backend semantics and correct indexer/sparse-attention trace bytes.
- Preserve TP-stable replicas and acquisition provenance during resumes.
  Protect CSV replacement with pending checksums, recover completed skew plans,
  reject infeasible shots before GPU execution and retain native routing work.
- Cache native MoE tables and interpolation support across batches without
  changing routing or simulated timings. Keep local input rows distinct from
  routed expert assignments.
- Record source-qualified per-engine KV capacity for DP benchmarks instead of
  interpreting the client aggregate as an individual scheduler pool.
- Correct CLI examples, defaults and rejected combinations across the guides;
  distinguish catalog availability, duration replay and validated serving.
  Clarify flat-only benchmark replay, reference capacity matching, decode-only
  PIM offloading, inherited memory fields and backend write requirements.

### Upgrade notes

- Existing timings keep their original provenance. Changed acquisition
  geometry, methods or layouts require remeasurement, not metadata relabelling.
  New component bundles must cover the deployment; historical MoE fallback
  requires an existing whole-block table.
- Replace `--moe-ep-degrees` with `--ep`. Skew metadata is root-only;
  the old `skew.meta.yaml` fallback and old policy-name aliases are removed.
  Raw repetition checkpoints still support acquisition resume.
- Kimi and native DeepSeek duration replay are not a substitute for a
  distributed serving benchmark. CUDA-work sums also do not model concurrent
  branch elapsed latency. Consult the [bundle](https://llmservingsim.ai/docs/profiler/output-bundle)
  and [MoE](https://llmservingsim.ai/docs/profiler/native-moe-components) contracts
  before using a newly acquired architecture.

## [v1.2.0] - 2026-10-06

Version 1.2.0 expands serving simulation, profiling and validation across dense,
MoE and sparse/hybrid models. Major changes include reworked scheduling and
tiered KV caching, TP/PP/DP/EP execution and communication corrections,
model-aware attention/skew and deployment-aware MoE profiling, and
speculative-decoding support.

Trace reuse and streamlined ASTRA-Sim/Chakra integration reduce simulation
overhead. Hardware profiling, RTX 4090 support, refreshed benchmark examples
and documentation accompany the vLLM 0.28.0 compatibility upgrade
([#76](https://github.com/casys-kaist/LLMServingSim/pull/76)).

Accuracy claims apply to the recorded bundles and workloads on the
[validation page](https://llmservingsim.ai/docs/validation), not every supported
architecture or newly acquired profile.

Existing checkouts must update the pinned submodules and rebuild ASTRA-Sim and
Chakra; see the [update instructions](https://llmservingsim.ai/docs/contributor/pr-workflow#publishing-submodule-changes).

### Added

- Architecture catalogs, tensor sizing and execution paths for DeepSeek-V3.2,
  GLM-5, MiniMax-M3 and Qwen3.5/3.6/3.8 families, including sparse and hybrid
  linear attention. See the [sparse](https://llmservingsim.ai/docs/examples/model-families/sparse-attention)
  and [hybrid](https://llmservingsim.ai/docs/examples/model-families/hybrid-linear-attention) guides
  for requirements and validation limits.
- Modern-family profile bundles and a reduced DeepSeek-V3.2 diagnostic checkpoint
  and benchmark; these do not establish full-scale DeepSeek accuracy.
- Speculative decoding with configurable acceptance policies, multi-query
  attention profiles and MTP drafter time and memory accounting.
  [Usage and profile requirements](https://llmservingsim.ai/docs/examples/advanced/speculative-decoding).
- Deployment-matched DP+EP MoE component profiles with explicit TP/DP geometry,
  eager and CUDA graph measurements, resumable acquisition and coverage checks.
  Missing deployment coverage warns and falls back to the legacy EP table;
  invalid execution contracts and out-of-range component queries are rejected.
  [Supported contracts](https://llmservingsim.ai/docs/profiler/native-moe-components).
- Dynamic heterogeneous skew acquisition from token, request and KV bounds,
  with per-forward timings, resumable progress and CPU-only `plan-skew` and
  `refit-skew` commands.
- Standalone `profiler hardware` acquisition and shared `hardware.yaml` defaults
  for device specifications and measured NCCL links, with assumptions identified
  separately. Explicit cluster settings take precedence.
- Per-instance runtime overrides and capacity-normalized least-load routing,
  plus per-dimension link settings with matching collective dimensions
  ([#33](https://github.com/casys-kaist/LLMServingSim/pull/33),
  [#37](https://github.com/casys-kaist/LLMServingSim/pull/37),
  [#38](https://github.com/casys-kaist/LLMServingSim/pull/38)).
- Run-isolated backend inputs through `--run-id` and `--inputs-root`, output-path
  substitution and automatic cleanup of transient inputs; use `--save-trace-text`
  or `--keep-inputs` to retain readable traces or backend replay artifacts
  ([#43](https://github.com/casys-kaist/LLMServingSim/pull/43),
  [#51](https://github.com/casys-kaist/LLMServingSim/pull/51)).
- Optional per-operation analytical Ring links for AllReduce, AllGather and
  ReduceScatter, measured by hardware profiling. Cluster overrides take precedence
  over hardware defaults; unspecified operations retain the common link.
  [Configuration](https://llmservingsim.ai/docs/reference/cluster-config#collective-specific-links).
- Tiered KV block pools with chained prefix hashes, memory-utilization controls,
  full-sequence admission checks and startup capacity reporting.
- Optional MoE gate-statistics recording and `CUSTOM` routing from measured
  distinct-expert curves. Diagnostic gate recordings are not latency references.
- RTX 4090 Llama-3.1-8B TP1 profiles and a recorded benchmark example, contributed
  by [@Arifuzzamanjoy](https://github.com/Arifuzzamanjoy)
  ([#59](https://github.com/casys-kaist/LLMServingSim/pull/59)).
  RTX 4090 TP2 configs remain templates until that degree is profiled.
- Profiler coverage checks for missing or over-matched catalog bindings, and
  `serving/validate.sh` regression checks against recorded clocks and examples.
- Benchmark configuration-only checks, eager/dummy execution controls, explicit
  KV capacity and tokenizer-free startup, plus opt-in step-shape and expert
  diagnostics. Preemption and computed-versus-cached prompt work are recorded.
- An opt-in resource watchdog for child processes, memory, swap, timeouts and
  selected GPU telemetry; GPU selection through `VLLM_GPUS` in the vLLM launcher.
- Public documentation with local search, model-family guides and rendered-site
  checks. Release notes summarize final changes and link to detailed guides.
- A [contributors page](https://github.com/casys-kaist/LLMServingSim/blob/main/CONTRIBUTORS.md)
  crediting community code, documentation and issue analysis.

### Changed

- Upgrade profiling and benchmarking from vLLM 0.19.0 to 0.28.0, including V1/V2
  runner and MoE-router integration. Benchmark recording defaults to NCCL-only
  collectives and preserves effective engine, compilation and placement settings.
- Measure ordinary and skew latency using per-call CUDA activity unions.
  Initialize assigned KV pages with vLLM's deterministic dummy initializer outside
  timing; CPU preparation and gaps are not added to simulated GPU work.
- Derive profiling coverage and category-specific layer counts from the model and
  resolved engine limits; the default attention KV reach follows model context.
  Checkpoint ordinary sweeps and preserve unswept categories, TP/EP coverage,
  query-length axes and authoritative main-engine geometry during partial refreshes.
- Densify default token and sequence grids, including whole-block MoE, and use
  configurable square-root-of-two attention axes. Skew density remains separately
  configurable; denser acquisition increases profiling time.
- Align `profile.sh` with CLI defaults and expose TP/DP and skew-only options.
  `profile-all.sh` accepts per-model overrides and reports failed jobs without
  abandoning the remaining campaign.
- Share per-layer stack and catalog resolution between profiler and simulator,
  using one catalog per model family rather than per checkpoint shape.
  Account for MLA, sparse-indexer caches, linear-attention state and the heaviest
  pipeline stage instead of assuming a uniform dense model.
- Use linear attention-grid interpolation and query-weighted prefill coordinates.
  Skew uses per-kernel, reference-aligned offline tables with bounded runtime
  lookup; absent skew data applies no correction.
  [Calibration and migration](https://llmservingsim.ai/docs/profiler/skew-alpha-fit).
- Bound sparse-attention lookup by each kernel's checkpoint-defined key reach,
  while indexer work still scales with the full history. Apply caps before
  aggregating requests; the longest sequence is not always the slowest reference.
- Key whole-block MoE profiles by EP degree, gathered token count and distinct
  active experts. Select an exact EP table when available, otherwise warn and
  use the nearest measured degree rather than interpolating across EP.
- Align continuous batching, preemption and prefix-cache recovery with vLLM.
  Hybrid prefix-cache chunks respect state-page boundaries; CUDA graph padding
  and DP synchronization remain separate from real attention and head geometry.
- Model asynchronous-scheduling admission lookahead, with per-instance control
  and idle recovery, instead of admitting every arrival at batch completion.
- Generalize the PIM latency estimate using head count, head dimension and GQA
  ratio. This remains a baseline-scaled estimate, not independent measurements
  for every architecture ([#45](https://github.com/casys-kaist/LLMServingSim/pull/45)).
- Reduce simulation overhead with in-process Chakra conversion, reusable graphs,
  lazy profile loading and fewer idle backend handshakes
  ([#67](https://github.com/casys-kaist/LLMServingSim/pull/67)).
- Organize benchmark examples by hardware/model with recorded configs and KV
  block sizes. Refresh RTXPRO6000 Llama and NCCL-only Qwen references, native
  Qwen3-30B component tables, hardware links and validation artifacts; keep the
  RTX 4090 vLLM 0.19.0 reference identified separately.

### Fixed

- Prevent pipeline deadlocks by splitting traces at transformer-block boundaries,
  and prevent duplicate request completion with multiple in-flight batches
  ([#55](https://github.com/casys-kaist/LLMServingSim/issues/55),
  [#62](https://github.com/casys-kaist/LLMServingSim/issues/62)).
  Reported by [@hu-op1](https://github.com/hu-op1) and
  [@hsule](https://github.com/hsule). Reject PP stages exceeding the layer count
  and unsupported PP with sub-batching; regenerate old PP traces with stage boundaries.
- Fix dense DP validation and DP+TP/PP synchronization when members drain
  unevenly, and isolate collectives between independent non-DP instances.
  Snapshot speculative state per batch to prevent rollback deadlocks.
  DP synchronization reports: [@hsule](https://github.com/hsule),
  [#65](https://github.com/casys-kaist/LLMServingSim/issues/65).
- Correct prefix-hit accounting, preemption, cross-tier allocation/eviction and
  sub-batch geometry. Preserve TTFT across recomputation and correct P/D handoff
  accounting; transfer per-rank K+V bytes rather than the full QKV activation.
  Cache fixes include contributions from @horser1, @shermanjlim and @Veilwalker
  ([#49](https://github.com/casys-kaist/LLMServingSim/pull/49)).
- Include TP embedding reduction and logits gathering with correct vocabulary
  padding and tensor sizes. Idle DP forwards omit the head; terminal host stores
  contain output token IDs rather than logits.
- Preserve ordered MoE tensor collectives and dependencies through Chakra and
  dimension-scoped backend numbering. Correct global EP-rank lookup,
  round-robin token assignment, group-limited distinct-expert routing and
  small-batch rounding that could incorrectly charge zero expert work.
- Fit collective links using ASTRA-Sim's Ring phases, rank count, GiB/s units
  and separate local reduction costs; record fit residuals and assumptions.
  Primitive calibration does not model exact grouped NCCL execution.
- Correct vLLM 0.28 timing normalization, top-level deduplication and CUDA
  ownership, including whole-block MoE invocation counts. Capture the V2
  sampler through the layerwise profiler without adding GPU computation.
- Measure Qwen3 query/key normalization per TP degree instead of copying TP1
  timings, and shard linear-attention state consistently during TP emulation.
  Preserve resolved KV block sizes separately for each TP degree.
- Retain native top-k work in forced-routing MoE profiles and avoid
  double-counting sparse-indexer kernels. Re-profile older forced-routing or
  hybrid MoE tables and affected sparse-indexer glue rows.
- Preserve profiled decode request boundaries, fractional resume coordinates,
  multi-query feasibility and skew batch identity. Reject incompatible or
  corrupt acquisitions instead of silently resuming them.
- Correct per-kernel attention/skew lookup, regime-dependent linear attention,
  MTP attribution, quantization/variant resolution and architecture-specific
  tensor sizes. Disabling block-copy optimization now retains every layer.
- Restore MiniMax-M3 MTP startup and SM120 sparse-MLA prefill through targeted
  vLLM patches; correct container dependencies and Chakra protobuf compatibility.
- Repair the first-node dependency in PIM graphs, absolute cluster-config paths
  and runtime argument shadowing.
- Anchor benchmark TTFT and end-to-end latency at request arrival using an
  estimated epoch-to-monotonic clock offset; retain the queued-time fallback
  when conversion is unavailable. TPOT still uses token timestamps.
- Correct benchmark KV utilization and throughput reporting, preserve engine
  metadata before shutdown, and reject incomplete or perturbed validation inputs.
- Correct architecture-schema examples
  ([#52](https://github.com/casys-kaist/LLMServingSim/issues/52)), README layouts,
  setup instructions and documentation rendering. Complete CLI indexes and
  align option defaults and subcommand scope. Align MTP costs, shipped
  sparse profiles, accelerator-acquisition scope and metric definitions with
  current code; keep public guides focused on supported behavior and limits.

### Removed

- Legacy skew fitting and lookup on the enabled simulator path; use
  `profiler refit-skew` for compatible raw data. Incompatible acquisition
  protocols require remeasurement, not a CSV format conversion.
- Simulator `--dtype` / `--kv-cache-dtype` flags; dtypes now come from the model
  config. Profiler and benchmark
  precision options remain available.
- `--prioritize-prefill` and its instance override; requests follow the unified
  continuous-batching scheduler.
- The catalog `sequence:` format; use `blocks:` and `shared:`. Replace custom
  imports of the old radix-tree cache with the tiered block-pool APIs.

### Security

- Update documentation dependencies: `fast-uri` to at least 3.1.2
  (CVE-2026-6321 / CVE-2026-6322), `@babel/plugin-transform-modules-systemjs`
  to at least 7.29.4 (CVE-2026-44728), `serialize-javascript` to at least 7.0.5
  and `uuid` to at least 14.0.0 for their security fixes.

## [v1.1.0] - 2026-04-26

### Added
- New vLLM-based layerwise profiler (`profiler/`) replacing `llm_profile/`. Drives
  vLLM's built-in `layerwise_profile()` through a worker extension to capture per-layer
  CUDA kernel timings from real execution paths, dispatching on the HF config's
  `model_type` against YAML catalogs in `profiler/models/`. Each run emits a per-category
  CSV bundle under `perf/<hw>/<model>/<variant>/tp<N>/`, latencies in microseconds. The
  base methodology — a worker extension plus TP=N emulation on one GPU via `hf_overrides`
  — is adapted from [@waneon](https://github.com/waneon)
- Unified 4D attention profiling (`attention.csv`) replacing the earlier
  prefill/decode-separated scheme with a single table over
  `prefill_chunk × kv_prefill × n_decode × kv_decode` that matches what
  vLLM's chunked-prefill scheduler actually produces each step.
  Geometric axes with `ATTENTION_CHUNK_FACTOR` / `ATTENTION_KV_FACTOR`
  (default 2.0 = doubling) tune density against profile time
- Skew profiling + 5-axis alpha fit for heterogeneous-decode attention
  (`profiler/core/skew.py`, `fit_alpha.py`). The sweep fires bimodal decode batches,
  measures `(t_mean, t_max, t_skew)` per case and fits a per-bucket alpha by weighted
  least squares; at query time the simulator blends two uniform lookups through it to
  recover the FlashAttention tile-padding / SM-imbalance penalty the uniform grid cannot
  see. Axis ablation on ~13k samples picked 5 axes over the earlier 3 (test p50/p90
  ≈ 2.7% / 14.8% vs 3.5% / 16.4% at TP=1)
- Data-derived bucket axes for the skew fit: one bucket per unique profiled value for
  `n` and `kp` (plus sentinel and overflow), log-4x bins for `kv_big`, a fixed
  normalised scheme for `skew_rate`, raw `pc`. Written to
  `meta.yaml::skew_fit.bucket_axes` and read from there, so widening the sweep lights up
  finer resolution with no simulator code change
- Per-axis skew density knobs: `SKEW_N_FACTOR` / `SKEW_PC_FACTOR` /
  `SKEW_KP_FACTOR` / `SKEW_KVS_FACTOR` (CLI: `--skew-*-factor`, default
  2.0 = doubling). Crank higher to coarsen a given axis and cut profile
  time; effective values land in `meta.yaml::skew_profile.factors`
- Per-TP `skew_fit.csv` file spills the full per-bucket alpha table out
  of `meta.yaml` so the latter stays readable (~100 lines vs ~3100 lines
  for Qwen3-32B at 2 TPs). `meta.yaml::skew_fit.per_tp[tp].bucket_table`
  points at `tp<N>/skew_fit.csv`; the simulator hydrates it back into
  `alpha_by_bucket` on `_load_perf_db()`
- Compact `attention_grid` / `skew_profile` grid specs in `meta.yaml`
  (e.g. `"0, 16-2048 x2"` instead of the full value list)
- RTXPRO6000 (NVIDIA RTX PRO 6000 Blackwell) hardware support: 96 GB, 1597 GB/s,
  600W TDP
- DP+EP (Data Parallel + Expert Parallel) support with ASTRA-Sim ALLTOALL synchronization
  via `involved_dim` dimension scoping. Instances with the same `dp_group` share a single
  ASTRA-Sim process; the 2D topology `[tp_size, dp_group_size]` enables per-dimension
  collective routing (ALLREDUCE on TP dim, ALLTOALL on DP dim)
- Wave synchronization for DP groups: Python-side `dp_pending` barrier ensures all instances
  schedule before trace generation. ALLTOALL `comm_size` synchronized to `max(total_len)`
  across the group. Dummy batches keep idle instances participating in ALLTOALL sync
- `single_node_moe_dp_ep_instance.json` cluster config for MoE with DP+EP
  (2 instances, TP=1, EP=2, same DP group)
- Agentic session support for closed-loop workloads (e.g., SWE-bench). The new JSONL
  format uses `sub_requests` arrays with `tool_duration_ns` to model dependency chains
  where each LLM call waits for the previous one to complete plus tool execution time.
  The router dynamically releases sub-requests as their predecessors finish, enabling
  accurate simulation of multi-step agentic workflows
- `--num-reqs` CLI argument (replaces `--num-req`), default changed from 100 to 0
  (load all entries from dataset). For agentic datasets, counts sessions not sub-requests
- Example SWE-bench agentic dataset (`workloads/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl`)
- Qwen3-32B and Qwen3-30B-A3B-Instruct-2507 model configs with explicit `head_dim`
  support for models where `head_dim != hidden_size // num_attention_heads`
- FP8 KV cache simulation support (`--kv-cache-dtype fp8`): selects `profile_fp8.csv`
  for compute latency lookup and halves KV cache memory usage in the memory model
- FP8 KV cache profiling support (`kv_cache_dtype: "fp8"` in receipts, outputs
  `profile_fp8.csv`)
- Chunked prefill support (enabled by default, matching vLLM v1) with
  `--long-prefill-token-threshold` for per-request token cap per step
  (chunked prefill core by [@HyunsuYEE](https://github.com/HyunsuYEE))
- Chunked prefill compatible with prefix caching (RadixAttention)
- Prefix cache lock tracking (`_prefix_locked`) to prevent incorrect eviction during
  multi-chunk prefill
- Non-Docker vLLM installer (`scripts/install-vllm.sh`) using `uv` with
  precompiled vLLM 0.19.0 wheels ([@junwha](https://github.com/junwha))
- End-to-end vLLM benchmark + simulator validation suite (`bench/`, invoked as
  `python -m bench {run,validate}`). `bench run` replays a workload through a real
  `AsyncLLM` with `output_toks` pinned via
  `SamplingParams(min_tokens=N, max_tokens=N, ignore_eos=True)`, so it is directly
  comparable to the simulator's view of the same dataset, and records per-tick
  scheduler stats plus `RequestStateStats`.
  `bench validate` diffs a finished run against `sim.csv` / `sim.log` and emits
  throughput, running/waiting and TTFT/TPOT/latency-CDF plots with a numeric summary
- Workload generators (`workloads/generators/`, invoked as
  `python -m workloads.generators sharegpt …`). Multi-turn ShareGPT parser with running
  context accumulation, default source `shibing624/sharegpt_gpt4`. Tokenizer-only by
  default, or `--use-vllm` to drive an offline batched `vllm.LLM` for free-generated
  outputs; optional `--fix-len` and `--pulse` (bursty arrival) modes
- Per-model invocation templates under `workloads/examples/`
  (`gen-llama-3.1-8b.sh`, `gen-qwen3-30b-a3b.sh`, `gen-qwen3-32b.sh`)
- Module READMEs for `bench/`, `scripts/` (top-level wrappers for the
  vLLM and simulator container launchers, the bare-metal vLLM installer,
  and the ASTRA-Sim build)
- Rich-backed logger shared between simulator, profiler and bench
  (`serving/core/logger.py` and siblings). Keeps the original
  `[HH:MM:SS.mmm] [Component] [node=X,inst=Y] LEVEL msg` shape and public API, adding
  `.success()` / `.summary()`, banner / input-config / rule printers and
  `stage()` / `progress()` context managers. Colour renders in interactive terminals
  while redirected output stays clean plain text (`FORCE_COLOR=1` forces it). Banners,
  the heartbeat status tree, `format_prefix_info()`, `print_result()` and
  `print_power_summary()` move onto the helpers; `serving/utils.py` loses its ANSI
  colour wrappers
- READMEs for `configs/model/`, `configs/pim/`, `workloads/`, `serving/`
- `.gitignore` entries for AI agent cache files (`.claude/`, `.cursor/`, `.copilot/`,
  `.codex/`, `.aider*`, `.continue/`)

### Fixed
- Skew sweep feasibility filter used strict `n_reqs >= max_num_seqs` and
  dropped every `n = MSQ` case (including the pure-decode corner the
  attention sweep was already allowing). Relaxed to `>` to match
  attention and unlock pure `n = MSQ` shots. Mixed-regime `n = MSQ`
  (requires MSQ+1 requests) still filtered; profile with `MAX_NUM_SEQS`
  one above runtime MSQ to cover that corner too
- Missing `prefix_match` call on non-chunked prefill path: prefix cache hits were not
  detected for full prefill requests, preventing prefix caching benefits when chunked
  prefill was disabled ([@junwha](https://github.com/junwha))
- Typo in timer reference in legacy Mixtral profiler model
  ([@junwha](https://github.com/junwha))
- Prompt throughput now includes prefix cache hit tokens. Previously only actually
  computed prefill tokens were counted, making throughput appear lower than vLLM's
  reported prompt throughput when prefix caching was active
- Prefix cache `is_init` never cleared for full prefix cache hits, causing
  `total_requested_tokens` to inflate on every decode step and `lock_ref` leaks
- Prefix cache `lock_prefix` not called for full prefix hits, causing memory leaks
  at simulation end
- MoE expert latency aggregated both EP ranks onto one GPU (2x overestimate);
  now each GPU uses only its own rank's tokens and activated experts
- MoE weight calculation in `memory_model.py` now uses `ep_size` (not `tp_size`)
  for expert weight sharding
- Status print timing: only prints on start NPU to avoid transient "0 running" states
- `system.json` collective implementations now match topology dimensions (2 entries
  for 2D topologies) — previously 1 entry caused ASTRA-Sim to create only 1 dimension
- DP group termination: instances wait for all DP members to finish before marking done
- `argparse` `allow_abbrev=False` to prevent silent prefix matching of wrong arguments
- Add missing `return parser.parse_args()` in legacy profiler layers/main.py
  (reported and fixed by [@junwha](https://github.com/junwha), [@gleb-kun](https://github.com/gleb-kun))

### Changed
- `--fp` flag replaced with `--dtype` (vLLM-style: `float16`, `bfloat16`, `float32`,
  `int8`)
- `--gen` flag replaced with `--skip-prefill` for clarity
- `--request-routing-policy` default changed from `RR` to `LOAD` (vLLM-style weighted
  least-loaded). Requests are now routed in real-time based on current system state
  instead of upfront assignment
- `--expert-routing-policy` `FAST` renamed to `COPY` for clarity (enables block copy)
- Cluster config: `npu_num`/`npu_group` replaced with `tp_size`/`pp_size`/`ep_size`/`dp_group`.
  Partial configs supported (e.g., `num_npus=4, tp_size=2` infers `pp_size=2`).
  TP and EP share the same GPU set; DP via multiple instances with same `dp_group`
- MoE modeling: per-EP-rank latency lookup (`key_0=local_tokens, key_1=activated_experts`),
  even expert-to-rank partitioning, ASTRA-Sim ALLTOALL with `involved_dim` for cross-DP sync
- MoE `calculate_sizes`: uses `moe_intermediate_size` (per-expert FFN dim) separate from
  `intermediate_size` (dense FFN dim)
- `calculate_sizes` parameter renamed: `tp` → `parallel` (generic for TP or EP)
- Trace `comm_type` now supports dimension scoping: `ALLREDUCE:1,0`, `ALLTOALL:0,1`
- Network topology for DP groups: `npus_count: [tp_size, dp_group_size]` with per-dimension
  collective implementations in `system.json`
- Removed analytical ALLTOALL workaround functions (`_inflate_comm_size`,
  `_ring_alltoall_time_ns`, `_bw_gb_to_bpns`) — replaced by native ASTRA-Sim ALLTOALL
- `link_bw`/`link_latency` removed from `TraceCtx` and `generate_trace` (no longer needed
  for analytical fallback)
- Latency lookup extrapolates beyond profiled range instead of clamping for improved
  accuracy on large batch sizes
- Profiler rewritten from PyTorch Profiler + scikit-learn predictor to direct vLLM
  `layerwise_profile()` approach. Architecture yamls live in `profiler/models/`
  keyed on the HF config's `model_type`; CLI flags match vLLM (`--dtype`,
  `--kv-cache-dtype`, `--max-num-batched-tokens`, `--max-num-seqs`, `--tp`,
  `--variant`). Docker pinned to vLLM v0.19.0 (`vllm/vllm-openai:v0.19.0` or
  `v0.19.0-cu130` for CUDA 13.x)
- Old profiler preserved under `profiler/v0/` for reference
- Layer names unified between profiler and simulator: `qkv_projection`, `o_projection`,
  `ffn1`, `ffn2`, `attention`, `layernorm` (old names removed)
- `memory_model.py` updated to use explicit `head_dim` and `q_dim`/`kv_dim` for correct
  tensor size computation on models like Qwen3
- `trace_generator.py` rewritten with composable helpers (`TraceCtx`, `BatchCtx`,
  `_emit_layer`, `_emit_pre_attn_layers`, `_emit_post_attn_layers`) and unified profile
  CSV lookup with 2D bilinear interpolation
- Sampler output location changed to `REMOTE` (was on `lm_head`) to match Chakra
  converter's MEM_STORE node placement
- Removed `--enable-attn-prediction` flag (scikit-learn predictor replaced by direct
  profiled latency lookup)
- Cluster configs updated to RTXPRO6000 hardware specs
- `AGENTS.md` expanded with full repo structure, simulation flow, trace format
  documentation, and additional pitfalls
- `--max-batch` renamed to `--max-num-seqs` (default: 128, matching vLLM);
  now limits total running requests across inflight batches
- `--enable-chunked-prefill` now enabled by default (matching vLLM v1);
  use `--no-enable-chunked-prefill` to disable
- `--enable-prefix-caching` now enabled by default (matching vLLM v1);
  use `--no-enable-prefix-caching` to disable
- Scheduler rewritten to use vLLM-style token-budget-based allocation for both
  chunked and non-chunked prefill paths (`schedule_base`, `schedule_with_prefix`)
- KV cache block allocation uses vLLM-style cumulative ceiling division
- Radix tree `cache_unfinished_req` now uses `num_computed_tokens` instead of
  `req.input`, enabling correct incremental caching across chunks
- Prefix cache memory accounting changed to free-before-allocate order
- Hash-to-length map in `memory_model.py` changed from `{hash: tlen}` to
  `{hash: [tlen, refcount]}` to handle duplicate block hashes
- All `Request` attributes now properly initialized in `__init__`; removed
  `getattr` fallbacks throughout scheduler and radix tree
- Directory restructuring:
  - `cluster_config/` → `configs/cluster/`
  - `model_config/` → `configs/model/`
  - `pim_config/` → `configs/pim/`
  - `dataset/` → `workloads/` (the directory holds ShareGPT-style
    request workloads consumed by the simulator and bench)
  - `output/` → `outputs/`
  - `script/` → `scripts/`
  - `llm_profile/` → `profiler/legacy_profiler/` (later moved to `profiler/v0/`)
- Top-level package layout finalized as Python-style sibling modules:
  `inference_serving/` → `serving/` (internals under `serving/core/`, entrypoint
  `serving/__main__.py`, invoked as `python -m serving …`); `llm_profiler/` →
  `profiler/` (collapsing the duplicated package layer, internals under
  `profiler/core/`); `bench/` added with the same shape; `workloads/` ships the ShareGPT
  generator under `workloads/generators/`, deliberately not named `datasets/` so the
  HuggingFace library imports cleanly. Module-specific shell scripts live at the module
  home (`profiler/profile.sh`, `bench/bench.sh`, `serving/run.sh`); only cross-cutting
  environment / build helpers stay in `scripts/`
- Evaluation configs moved from `config/` to `configs/` subdirectories within each
  figure folder
- `run.sh` updated with reorganized examples and commented out unavailable MoE config

### Removed
- `internal/` directory (debug docs and scheduler tests moved or removed)
- `scripts/` batch experiment scripts (superseded by `run.sh` examples)
- `evaluation/` directory (preserved on `ispass26-artifact` branch)
- `--enable-attn-prediction` flag and scikit-learn attention predictor
- `--fp` flag (replaced by `--dtype`)
- `--gen` flag (replaced by `--skip-prefill`)
- `--expert-routing-policy FAST` (renamed to `COPY`)
- `serving/attn_utils.py` (stale scikit-learn attention feature helper)
- `npu_num`/`npu_group` config fields (replaced by `tp_size`/`pp_size`/`ep_size`)
- `--num-req` flag (replaced by `--num-reqs`)
- Analytical ALLTOALL workaround functions (`_inflate_comm_size`, `_ring_alltoall_time_ns`)
- `evaluation/` directory (preserved on `ispass26-artifact` branch)

---

## [v1.0.0] - 2026-02-25

### Added
- Multi-instance simulation with configurable request routing policies (Round Robin, Random, Custom)
- Prefill/Decode (P/D) disaggregation support across instances
- Mixture of Experts (MoE) support with expert parallelism, expert offloading, and configurable
  routing policies (Round Robin, Random, Fast, Custom)
- Prefix caching using RadixAttention (based on SGLang), with support for second-tier prefix cache
  pooling across CPU and CXL memory (`--enable-prefix-caching`, `--enable-prefix-sharing`)
- Sub-batch interleaving to overlap prefill and decode phases within an iteration
  (`--enable-sub-batch-interleaving`)
- Attention latency predictor using scikit-learn for real-time per-request estimation
  (`--enable-attn-prediction`)
- Power and energy modeling per node covering NPU, CPU, DRAM, interconnect, NIC, and storage
- CXL memory expansion support with configurable bandwidth and latency
- Enhanced PIM (Processing-In-Memory) model with per-device INI configuration (`configs/pim/`)
- Cluster-level configuration system (`configs/cluster/*.json`) that consolidates all hardware,
  topology, and placement parameters into a single file
- Per-layer weight, KV cache, and expert placement rules in cluster config
- Additional latency metrics: ITL (Inter-Token Latency) and p99 for TTFT, TPOT, ITL
- Hardware performance profiles for TPU-v6e-1
- Batch experiment scripts for systematic evaluation (`scripts/`)
- Artifact evaluation scripts and reference results (`evaluation/`)
- `llm_profile` integrated as a local module with support for MoE models and power profiling

### Changed
- All hardware and topology parameters are now specified via `cluster_config` JSON files;
  per-invocation hardware arguments (`--model_name`, `--hardware`, `--npu_num`, etc.) are removed
- Command-line argument style changed from underscore to hyphen (e.g., `--cluster-config`,
  `--num-req`, `--block-size`)
- Dataset format changed from `.tsv` to `.jsonl`
- Build process consolidated into `./compile.sh` and `./docker.sh`
- Performance model directory relocated from `perf_model/` to `llm_profile/perf_models/`
- `serving/` modules renamed for clarity:
  - `control.py` → `controller.py`
  - `generate_graph.py` → `graph_generator.py`
  - `generate_trace.py` → `trace_generator.py`
  - `config_generator.py` → `config_builder.py`
  - `pim.py` → `pim_model.py`
- Fix incorrect `evict_size` accumulation

### Removed
- `trace_test/` directory (superseded by `evaluation/` scripts)
- Direct per-invocation hardware arguments (`--model_name`, `--hardware`, `--npu_num`,
  `--npu_group`, `--npu_mem`, `--remote_bw`, `--link_bw`)

---

## [v0.2.1] - 2025-07-18

### Added
- `llm_profile` module with PyTorch Profiler for GPU layer and attention latency measurement
- Llama-3.1-8B-Instruct model support (replaces GPT-3 6.7B as the default model)
- Hugging Face model configuration support for easy addition of new models

### Changed
- Function names standardized to snake_case (e.g., `createNetworkConfig` → `create_network_config`,
  `calculateSizes` → `calculate_sizes`)
- Model configuration files updated to Llama-3.1-8B-Instruct format

### Fixed
- Collective operation stall caused by unresolved dependencies in the ASTRA-Sim workload graph
- Network dimension calculation for full pipeline parallelism (`npus_per_dim` formula corrected)

---

## [v0.2.0] - 2025-06-04

### Changed
- ASTRA-Sim submodule updated to latest version (branch `v0.2.0`)
- Chakra updated to latest version
- Network configuration format changed from JSON to YAML
- `local_bw` and `remote_bw` parameters replaced with `link_latency`
- Conda environment dependencies updated and simplified

---

## [v0.1.0] - 2025-01-03

### Added
- GPU performance model based on TensorRT-LLM profiling (replaces NPU simulator)
- Auto config generator for network and memory configurations
- New parameters: `--hardware`, `--local_bw`, `--remote_bw`, `--link_bw`, `--fp`
- Additional metrics: `queuing_delay`, TTFT, TPOT
- Verbose logging option for detailed execution output

### Changed
- ASTRA-Sim submodule branch updated from `artifact` to `v0.1.0`
- Output format changed from TSV to CSV

### Removed
- Polymath and codelets_src submodules (NPU simulator components replaced by performance model)

---

## [artifact] - 2024-06-23

### Added
- Initial project release as IISWC 2024 artifact: "LLMServingSim: A HW/SW Co-Simulation Infrastructure for LLM Inference Serving at Scale"
- NPU simulator-based co-simulation infrastructure (ASTRA-Sim + Polymath + codelets_src)
- Evaluation scripts and benchmark results
- Conda environment configuration (`environment.yml`)
