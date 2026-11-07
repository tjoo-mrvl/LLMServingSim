---
sidebar_position: 4
title: Agentic sessions
---

# Agentic sessions

A standard inference benchmark like ShareGPT models *independent*
prompts: each request is one prompt → one response, and the next
request is unrelated to the previous one. Real production traffic
for **agents** doesn't look like this.

A coding agent (Cursor, Aider, or SWE-bench solvers) runs a tight
loop: ask the LLM what to do → run a tool (compile, test, search) →
feed the result back → ask the LLM the next thing → run another tool
→ ... A request budget for "1000 SWE-bench problems" is really 1000
*sessions*, each with 5–50 chained LLM calls and tool waits in
between.

That's what the **agentic** workload format is for.

## The format

Each JSONL line is one session:

```json
{
  "session_id": "session_42",
  "arrival_time_ns": 4059740,
  "sub_requests": [
    {"input_toks": 1472, "output_toks": 133, "tool_duration_ns": 127348767},
    {"input_toks": 1582, "output_toks": 125, "tool_duration_ns": 197295027},
    {"input_toks": 1734, "output_toks": 77,  "tool_duration_ns": 0}
  ]
}
```

Three sub-requests, with `tool_duration_ns` between each, that's the
simulated time spent running tools (test runner, web fetch, file
search) between LLM calls. The simulator doesn't simulate the tool
itself, it just waits.

Full schema reference is on
**[JSONL format → Agentic format](./jsonl-format#agentic-format)**.

## How the simulator handles dependency chains

When the workload is loaded, **only the first sub-request** of each
session is added to `Router._pending_requests`. The rest live in
`Router._deferred_sessions`, keyed by session id.

```mermaid
sequenceDiagram
    autonumber
    participant L as Loader
    participant R as Router
    participant Sc as Scheduler
    participant Clock as Simulated clock
    L->>R: load (only sub_request[0] enqueued)
    Note over R: sub_request[1..] deferred
    Clock->>R: arrival_time_ns reached
    R->>Sc: add_request(sub_request[0])
    Sc->>Sc: schedule, run, finish
    Sc->>R: notify_request_completed(sub_0)
    Note over R: release sub_request[1] with<br/>arrival = completion + tool_duration_ns
    Clock->>R: that arrival reached
    R->>Sc: add_request(sub_request[1])
    Note over R,Sc: ...continue until sub_requests empty
```

`Router.has_deferred_sessions()` keeps the main loop from exiting
while sessions still have deferred calls, including tool waits between
sub-requests. A tool duration after the final call is ignored.

For the full lifecycle, see
**[Simulator → Request lifecycle](/docs/simulator/request-lifecycle#agentic-sessions-when-stage-10-is-not-the-end)**.

## Bundled SWE-bench example

The repo ships
`workloads/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl`: 50 SWE-bench
sessions for `Qwen3-30B-A3B-Instruct-2507`, arriving at 0.2
sessions/second.

The file holds 765 calls, about 15 per session (the first session has
20). Prompts run from about 1.2K to 21.6K tokens (mean about 5.7K) and
tool durations from 0 to about 33 s. Its token ids are 141 short of
`input_toks` in every call, and its output ids cover 0-95% of
`output_toks`, so the loader logs a mismatch warning for it and its
prefix-cache hits follow the ids, not the counts (see
**[JSONL format → What the loader does and does not check](./jsonl-format#what-the-loader-does-and-does-not-check)**).

Run it with the bundled DP+EP MoE config:

```bash
python -m serving \
  --cluster-config 'configs/cluster/single_node_moe_dp_ep_instance.json' \
  --block-size 16 \
  --dataset 'workloads/swe-bench-qwen3-30b-a3b-50-sps0.2.jsonl' \
  --output 'outputs/swebench_run.csv' \
  --num-reqs 1
```

`--num-reqs 1` means one *session* (which expands to 20
calls for this file's first session). Bump it for longer runs.

## Reading the results

With sessions in the dataset, the per-request CSV gains `session id`,
`sub_request_index`, `cached tokens` and `preemptions` columns, and a
per-session summary is written next to it (`--session-output`): calls,
makespan, LLM time versus tool time, token counts and preemptions. Each
call's `TTFT` and `latency` are measured from the moment it was
released, so the tool wait is *not* in them; it is in the session's
`tool time`. See **[Reading the output](/docs/simulator/reading-output#per-session-summary)**.

For a small file to try this on, `workloads/agentic-mini.jsonl` has four
short sessions and one flat request, with token ids consistent with the
counts, and two pairs of sessions sharing a system prompt, so
cross-session prefix hits show up in `cached tokens`. The regression
scenario `session_output` runs it.

## Building your own agentic workload

**From a live harness** (BFCL, OSWorld), use the capture path: run the
harness, through its launcher in `bench/harness` (session headers and a task
log, see [Bench CLI → harness launchers](/docs/reference/bench-cli#harness-launchers-benchharness)),
against `python -m bench serve`, which records every call with
its exact token ids, then
`python -m workloads.generators capture --capture-dir <run> --output <file>`.
The converter takes the wait between calls from the engine's own
timestamps and each session's setup and teardown from the harness's task
log. See **[Bench CLI → `bench serve`](/docs/reference/bench-cli#python--m-bench-serve)**
and the `capture` section of `workloads/README.md`.

For any other source there is no bundled generator for the agentic
format; chain extraction depends on your data. The pattern:

1. **Extract sessions from your trace source.** For SWE-bench, that's
   one session per problem; for browser-agent traces, one session per
   user task.
2. **For each session, extract the per-call (prompt, response) pairs
   and tool durations.** Tool duration is wall-clock time between
   the assistant message and the next user message in the trace.
3. **Tokenize prompts** with the simulator's target model's
   tokenizer. Optionally tokenize responses too if you want
   downstream analysis.
4. **Write one JSONL line per session** with the schema from
   [JSONL format → Agentic](./jsonl-format#agentic-format).

A minimal Python sketch:

```python
import json
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-30B-A3B-Instruct-2507")

with open("workloads/my-agentic.jsonl", "w") as f:
    for session_id, calls in extract_sessions_from_my_data():
        sub_requests = []
        for prompt, response, next_call_delay_ns in calls:
            ids_in = tok.encode(prompt)
            ids_out = tok.encode(response)
            sub_requests.append({
                "input_toks": len(ids_in),
                "output_toks": len(ids_out),
                "input_tok_ids": ids_in,
                "output_tok_ids": ids_out,
                "tool_duration_ns": next_call_delay_ns,
            })
        # last sub-request has no follow-up
        if sub_requests:
            sub_requests[-1]["tool_duration_ns"] = 0

        f.write(json.dumps({
            "session_id": session_id,
            "arrival_time_ns": session_start_ns(session_id),
            "sub_requests": sub_requests,
        }) + "\n")
```

Adjust the `extract_sessions_from_my_data()` and
`session_start_ns()` to your dataset.

## Picking arrival rates

Agentic workloads are usually **much sparser** than ShareGPT-style
workloads in arrival rate, because each session lasts much longer
in simulator-time:

| Workload | Typical sps | Why |
| --- | --- | --- |
| ShareGPT | 5-20 | Each request finishes in 1-5 seconds; high arrival rate keeps the scheduler busy |
| Agentic SWE-bench | 0.1-0.5 | Each session can run for 30-120 seconds; even 0.2 sps overlaps many sessions |

The bundled SWE-bench file uses `sps=0.2`. With 50 sessions arriving
over 250 simulator-seconds and each running ~60 seconds, you get
~12 sessions active concurrently, a realistic load.

## Closed-loop sessions

By default sessions start at their recorded `arrival_time_ns`: an
**open loop**. That is exact only while the simulator runs at the speed
of the system the times were recorded on. A benchmark harness does not
work that way. BFCL runs a fixed number of tasks at once
(`--num-threads`) and OSWorld a fixed number of VMs (`num_envs`); when a
task ends, its worker takes the next one. Start times follow from how
fast earlier tasks were served.

`--max-concurrent-sessions N` runs the dataset that way:

- the first N sessions, in file order, start at their `setup_ns`;
- each later session starts when a session completes, at that
  completion + its `teardown_ns` + the next session's `setup_ns`;
- a session's own `arrival_time_ns` is not used, and a flat request in
  the file is an error (it has no slot to take).

`setup_ns` and `teardown_ns` are the harness's own time around a
session, for example an OSWorld VM reset before the first call and the
scoring after the last. Both default to `0`. They are session-level
fields, and the per-session summary shows the result: for a session that
took over a slot, its `first arrival` minus the `last end` of the session
that held the slot is that session's teardown plus its own setup.

```bash
python -m serving \
  --cluster-config configs/cluster/single_node_single_instance.json \
  --dataset workloads/agentic-mini.jsonl --num-reqs 4 \
  --max-concurrent-sessions 2 --output outputs/closed_loop.csv
```

`--num-reqs 4` stops before the file's flat request. With 2 slots, the
third session starts when the first one completes. The same file at
`1`, `2` and `4` slots finishes in about 6.9, 3.6 and 1.9 simulated
seconds. The closed loop also suits what-if runs at other concurrency
levels: concurrency is the input, not start times that encode the speed
of the system that recorded them.

## Mixing flat + agentic in one file

The loader handles per-line auto-detection, so you can have:

```jsonl
{"input_toks": 100, "output_toks": 50, "arrival_time_ns": 0}
{"session_id": "s0", "arrival_time_ns": 1000000, "sub_requests": [{"input_toks": 200, "output_toks": 100, "tool_duration_ns": 0}]}
{"input_toks": 150, "output_toks": 80, "arrival_time_ns": 2000000}
```

Useful when you want a sanity-baseline of independent prompts mixed
with agentic sessions.

## Gotchas

1. **The last sub-request's `tool_duration_ns` is ignored.** It is
   read, but `notify_request_completed` only uses the release time when
   there is a next sub-request; on the last one it deletes the session
   and discards the value. A non-zero tail does **not** keep the
   session alive or make the simulator wait. Setting it to `0` is
   convention, not a requirement — and the field is optional anywhere
   in the chain, defaulting to `0`.
2. **Session arrival_time_ns is for the *first* sub-request.**
   Subsequent sub-requests have their arrival times computed at run
   time as `previous_completion + tool_duration_ns`. With
   `--max-concurrent-sessions` it is not used at all; see
   [Closed-loop sessions](#closed-loop-sessions).
3. **Pre-tokenize for prefix caching, and include the outputs.**
   Agentic sessions have *very* high prefix overlap between
   sub-requests, since each call carries the system prompt plus every
   previous turn. Without `input_tok_ids` a request gets an empty hash
   chain, which disables prefix caching for it outright — not a coarser
   match, zero hits. And because turn N+1's prompt contains turn N's
   *output*, `output_tok_ids` are what make the cross-turn reuse
   visible; the chain is built over `input_hash_ids + output_hash_ids`.
   See **[JSONL format → Why token IDs matter](./jsonl-format#why-token-ids-matter)**.
4. **Sessions are scheduled to whichever instance is least loaded
   at the time of *each* sub-request's release.** A long agent run
   could hop between instances in a multi-instance config. If you
   want sticky session-to-instance affinity, use `CUSTOM` routing
   (see `serving/core/router.py`).
5. **Memory follows the token ids.** The loader reads the whole file
   before the run starts, so the peak is reached at load, at roughly one
   Python integer (about 36 bytes, an estimate) per token id: a trace of
   thousands of calls at tens of thousands of tokens each takes
   gigabytes. The ids are then released as the run goes: a call's ids
   once it has been handed to a scheduler (at load, when prefix caching
   is off and they are never read), and a finished request's ids and
   block hashes at completion. A prefill instance in a P/D pair keeps its
   ids, because the decode instance hashes the request again.

## What's next

- **[Simulator → Request lifecycle](/docs/simulator/request-lifecycle)**
  what happens at runtime when the simulator processes a session.
- **[Examples → DP+EP MoE](/docs/examples/parallelism/dp-ep-moe)** -
  uses the bundled SWE-bench agentic workload.
