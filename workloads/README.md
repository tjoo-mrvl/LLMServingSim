# workloads

Request workloads consumed by `python -m serving --dataset <...>` and by
`python -m bench run --dataset <...>`. Static `.jsonl` files live at the
top level; the `generators/` subpackage produces fresh ones on demand
and the `examples/` folder ships ready-to-edit invocation templates.

## Layout

```text
workloads/
├── *.jsonl                    workload files (flat or agentic; see Format)
├── generators/                JSONL generators
│   ├── __main__.py            python -m workloads.generators <name> ...
│   ├── sharegpt.py            multi-turn ShareGPT parser (tokenizer + optional vLLM)
│   └── capture.py             bench serve capture -> agentic sessions (no tokenizer, no vLLM)
└── examples/                  ready-to-edit per-model invocation templates
    ├── gen-beam-1.0-501b-a23b.sh
    ├── gen-llama-3.1-8b.sh
    ├── gen-qwen3-30b-a3b.sh
    └── gen-qwen3-32b.sh
```

## Format

Datasets are stored as `.jsonl` files (one JSON object per line). Two formats are supported:

### Flat requests (e.g., ShareGPT)

Each line is an independent request:

| Field | Type | Description |
| --- | --- | --- |
| `input_toks` | Integer | Number of input (prompt) tokens |
| `output_toks` | Integer | Number of output (generated) tokens |
| `arrival_time_ns` | Integer | Request arrival time in nanoseconds |
| `input_tok_ids` | List[Integer] | (optional) Token IDs of the input sequence for prefix cache matching |
| `output_tok_ids` | List[Integer] | (optional) Token IDs of the output sequence |

```json
{"input_toks": 128, "output_toks": 512, "arrival_time_ns": 0, "input_tok_ids": [1, 2, 3]}
```

### Agentic sessions (e.g., SWE-bench)

Each line is a session with chained LLM calls. The simulator respects dependency chains:
each sub-request is submitted only after the previous one completes plus the tool duration.

| Field | Type | Description |
| --- | --- | --- |
| `session_id` | String | Unique session identifier |
| `arrival_time_ns` | Integer | Session start time in nanoseconds. Not used with `--max-concurrent-sessions` |
| `setup_ns` | Integer | (optional, default 0) Closed loop only: harness time before the first call |
| `teardown_ns` | Integer | (optional, default 0) Closed loop only: harness time after the last call, before the slot is free |
| `sub_requests` | List[Object] | Ordered chain of LLM calls |

Each sub-request has:

| Field | Type | Description |
| --- | --- | --- |
| `input_toks` | Integer | Number of input tokens for this LLM call |
| `output_toks` | Integer | Number of output tokens for this LLM call |
| `tool_duration_ns` | Integer | Time to wait after this call completes before the next can start (0 for last) |
| `input_tok_ids` | List[Integer] | (optional) Token IDs for prefix cache matching |
| `output_tok_ids` | List[Integer] | (optional) Token IDs of the output |

```json
{
  "session_id": "task-0-run0",
  "arrival_time_ns": 4059740,
  "sub_requests": [
    {"input_toks": 1472, "output_toks": 133, "tool_duration_ns": 127348767},
    {"input_toks": 1582, "output_toks": 125, "tool_duration_ns": 0}
  ]
}
```

Both formats can coexist in the same file. Format is auto-detected by the presence
of the `sub_requests` key.

## Provided datasets

### ShareGPT traces

Generated on demand by `python -m workloads.generators sharegpt --model <hf-id>
--num-reqs <n> --sps <r> --output workloads/<name>.jsonl` (see `generators/`).
The required `--output` selects the destination. Files follow the flat-request format with `input_tok_ids`
populated for prefix-cache hashing.

`sharegpt-beam-1.0-501b-a23b-300-sps10.jsonl` is for `reflection/Beam-1.0-501B-A23B-FP8`.
Beam's tokenizer is Qwen3's with 12 special tokens for its chat and tool-call format,
numbered after Qwen3's last ID, and each request of `sharegpt-qwen3-30b-a3b-300-sps10.jsonl`
encodes to the same token IDs with it. The Beam file is therefore a copy of that file, as
`sharegpt-qwen3-32b-300-sps10.jsonl` is. `examples/gen-beam-1.0-501b-a23b.sh` holds its
generator command.

### SWE-bench agentic traces

Agentic sessions derived from real SWE-bench coding tasks with LLM calls chained
by tool calls (bash, grep, file edits). Each session is a complete coding task
consisting of multiple LLM sub-requests (6--20 per session) interleaved with tool
executions.

| File | Sessions | Sub-reqs | Avg sub-reqs/sess | Rate (sess/s) | Model |
| --- | --- | --- | --- | --- | --- |
| `swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl` | 50 | 765 | 15.3 | 0.2 | Qwen3-30B-A3B |

**There is no SWE-bench generator**; this file was produced out of band and
committed. Sessions captured from a live harness (BFCL, OSWorld) come from
`python -m workloads.generators capture`, described below. To build any other
agentic workload, emit the JSONL directly — the schema is above, and the format
reference is
[Workloads → JSONL format](https://llmservingsim.ai/docs/workloads/jsonl-format).

### Other

| File | Description |
| --- | --- |
| `example_trace.jsonl` | Small example trace for quick testing |
| `agentic-mini.jsonl` | Four short agentic sessions (four calls each, two pairs sharing a system prompt) and one flat request, 52 KB. Token ids match the counts and each call's prompt starts with the previous call's prompt and output. It exists for the `session_output` and `closed_loop` regression scenarios in `serving/validate.sh`, which check the session columns, the per-session summary and the closed loop. Its sessions carry `setup_ns` and `teardown_ns`, which only the closed loop reads |
| `agentic-long-wait.jsonl` | Three sessions with tool waits of 0.3 to 4.1 s (none a multiple of 1 ms) and two flat requests 0.4 ms apart at 9 s, 14 KB, ids consistent with the counts. It leaves every instance idle for long stretches and exists for the six `long_wait*` regression scenarios, which pin the simulated clock and every request's timing while nothing runs |

## Generating workloads

Workloads are produced via the `generators/` subpackage, which uses the
target model's tokenizer to populate `input_tok_ids` (so prefix-cache
hashes are stable) and Poisson-distributed arrivals at the requested
rate. The default source dataset is `shibing624/sharegpt_gpt4` (HF
hub); pass `--source` to override with another HF id or a local file.

The simplest path is to copy one of the templates under `examples/`,
edit the model / sps / num-reqs as needed, and run it from inside the
vLLM Docker (`scripts/docker-vllm.sh`):

```bash
./workloads/examples/gen-qwen3-32b.sh
# or override the model on the command line:
MODEL="my-org/my-model" ./workloads/examples/gen-qwen3-32b.sh
```

For ad-hoc invocations:

```bash
python -m workloads.generators sharegpt \
    --model Qwen/Qwen3-32B \
    --num-reqs 300 --sps 10 --seed 42 \
    --output workloads/sharegpt-qwen3-32b-300-sps10.jsonl \
    --use-vllm --vllm-tp 2 --vllm-dtype bfloat16
```

`--use-vllm` drives a real vLLM `LLM` engine in offline batched mode to
fill `output_tok_ids` with the model's natural responses (free
generation). Without it, `output_tok_ids` come straight from the
ShareGPT assistant turn.

The source, length and arrival options are:

| Group | Flags |
| --- | --- |
| Required | `--model`, `--num-reqs`, `--sps`, `--output` |
| Source and sampling | `--source`, `--seed`, `--max-sessions` |
| Length filters | `--min-input-toks`, `--max-input-toks`, `--min-output-toks`, `--max-output-toks`, `--max-kv-toks` |
| Fixed random lengths | `--fix-len`, `--fix-input-length`, `--fix-output-length` |
| Arrival patterns | `--first-arrival-sec`, `--pulse`, `--pulse-n`, `--pulse-delay-sec`, `--pulse-poisson` |

`--fix-len` generates random token IDs at the requested lengths; it does not
read or pad ShareGPT conversations and skips `--use-vllm`. The full reference
linked below describes defaults and interactions.

Free-generation options:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--use-vllm` | off | enable free generation |
| `--vllm-tp` | `1` | `tensor_parallel_size` for the offline engine |
| `--vllm-dtype` | `bfloat16` | weight dtype |
| `--vllm-max-num-seqs` | `1024` | `max_num_seqs`, high on purpose — this is a throughput job |
| `--vllm-max-num-batched-tokens` | `16384` | `max_num_batched_tokens`, likewise |
| `--vllm-max-model-len` | model's max | override `max_model_len` |
| `--vllm-temperature` | `0.0` | `0` = greedy, so generation is reproducible for a seed |
| `--vllm-repetition-penalty` | `1.1` | Passed to `SamplingParams.repetition_penalty`; `1.0` disables the penalty, values above `1.0` discourage repetition without guaranteeing EOS or output length |

These are settings for the generation job, not for the simulated run:
the generator records only token counts and ids, so a high
`--vllm-max-num-seqs` here says nothing about what `--max-num-seqs` the
workload should be simulated at.

Full flag reference:
[Workloads → ShareGPT generators](https://llmservingsim.ai/docs/workloads/sharegpt-generators).

To create a workload manually, write JSON objects to a `.jsonl` file
following the format above and pass the file path via `--dataset` to
`python -m serving` or `python -m bench run`.

### From a live harness: `capture`

`python -m workloads.generators capture` turns what `python -m bench serve`
recorded while a harness (BFCL, OSWorld) ran into an agentic workload: one line
per task, its calls in order with their exact token ids, and the wait the harness
spent between them. It needs neither a tokenizer nor vLLM, so it runs in the
simulator environment.

```bash
python -m workloads.generators capture --capture-dir bench/results/bfcl-multi-turn \
    --output workloads/bfcl-multi-turn.jsonl
```

The wait after call *j* is the **engine gap**: call *j+1*'s arrival at the engine
minus call *j*'s last token, both on the engine clock (the timestamps `bench
validate` uses; their offset is estimated as `bench validate` does). It holds
everything between the two calls that the simulator does not model: the response
travelling back, the harness parsing it, the tool running, the next request
travelling out. Setup and teardown come from the harness's own task log, one JSON
line per task, `{"session_id", "start_wall", "end_wall"}` in wall-clock seconds
(`--task-log`, default `<capture-dir>/tasks.jsonl`): setup is the first call's
arrival minus `start_wall`, teardown `end_wall` minus the last call's completion.
The launchers in `bench/harness` write that log (and the session headers the
capture files calls under); see the
[bench README](../bench/README.md#run-bfcl-and-osworld-against-it-benchharness).

| Flag | Default | Notes |
| --- | --- | --- |
| `--capture-dir` | required | a `bench serve` output directory |
| `--output` | required | refused if it exists, unless `--force` |
| `--task-log` | `<capture-dir>/tasks.jsonl` if present | without one, sessions have no `setup_ns` / `teardown_ns` |
| `--tool-gap` | `measured` | `osworld-fixed` replaces the measured waits with OSWorld's own: `--osworld-step-wait-s` (3) between calls, `--osworld-setup-wait-s` (60) before the first, `--osworld-teardown-wait-s` (20) after the last. Use it where tool time is not realistic, such as OSWorld's VMs under software emulation without KVM |
| `--clock-skew-ms` | `5` | a measured gap this far below zero is clock-alignment noise and becomes 0; a larger negative gap is an error |

The measured values are always kept beside the ones used
(`measured_tool_duration_ns`, `measured_setup_ns`, `measured_teardown_ns`), so
switching modes needs no new capture. Each call also carries its
`capture_request_id`. The simulator ignores these extra fields.

The converter refuses a capture whose sessions overlap (one session id used by
concurrent calls, or clocks that do not line up). A session with a call that did
not finish (the client went away, or an error) is **dropped whole**, because a
missing call would break its chain; the dropped sessions and calls without an
`X-Session-ID` are listed in its report, which also counts the calls that ended at
their `max_tokens` cap rather than by the model stopping.
