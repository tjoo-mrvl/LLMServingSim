"""``bench serve`` capture -> agentic session workload.

Turns what ``python -m bench serve`` recorded while a harness (BFCL, OSWorld)
ran into the agentic JSONL the simulator replays: one line per task, its calls in
order with their exact token ids, and the wait the harness spent between them.
No tokenizer or vLLM is needed: the ids are the engine's own, in ``calls.jsonl``.

Input, from the capture directory::

    calls.jsonl   one line per call (bench serve)
    tasks.jsonl   optional, written by the harness wrappers (bench/harness): one
                  line per task, {"session_id", "start_wall", "end_wall", ...},
                  wall-clock seconds. Gives each session's setup and teardown.

The wait after call *j* is the **engine gap**: call *j+1*'s arrival at the engine
minus call *j*'s last token, both on the engine clock, the same timestamps
``bench validate`` uses. It therefore holds everything between the two that the
simulator does not model: the response travelling back, the harness parsing it,
the tool running (a Python function, a web fetch, a VM step), the next request
travelling out. The simulator releases call *j+1* at call *j*'s completion plus
this wait, so a simulated TTFT, measured from release, compares directly with
the measured one.

``--tool-gap osworld-fixed`` replaces the measured waits with the harness's own
fixed ones, for runs whose tool time is not realistic (OSWorld's VMs under
software emulation, with no KVM): ``sleep_after_execution`` between calls, the
sleep after the VM resets before the first call, and the sleep before scoring
after the last. The measured values are kept next to them
(``measured_tool_duration_ns``, ``measured_setup_ns``, ``measured_teardown_ns``),
so switching back needs no new capture.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

NS = 1_000_000_000

# OSWorld's own fixed waits (desktop_env, lib_run_single.py, and the
# --sleep_after_execution the harness is run with).
OSWORLD_STEP_WAIT_S = 3.0
OSWORLD_SETUP_WAIT_S = 60.0
OSWORLD_TEARDOWN_WAIT_S = 20.0


class CaptureError(Exception):
    """The capture cannot be turned into a faithful workload."""


def register_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--capture-dir", required=True,
                   help="a bench serve output directory (needs calls.jsonl)")
    p.add_argument("--task-log", default=None,
                   help="the harness's task log; default <capture-dir>/tasks.jsonl "
                        "when it exists. Without one, sessions get no setup/teardown")
    p.add_argument("--output", required=True, help="the workload JSONL to write")
    p.add_argument("--force", action="store_true", help="overwrite --output")
    p.add_argument("--tool-gap", choices=("measured", "osworld-fixed"), default="measured",
                   help="'measured': the engine gap. 'osworld-fixed': OSWorld's own "
                        "waits (see the module docstring); the measured gaps are kept "
                        "in measured_* fields either way")
    p.add_argument("--osworld-step-wait-s", type=float, default=OSWORLD_STEP_WAIT_S,
                   help="osworld-fixed: wait between calls, the harness's "
                        "sleep_after_execution (default %(default)s)")
    p.add_argument("--osworld-setup-wait-s", type=float, default=OSWORLD_SETUP_WAIT_S,
                   help="osworld-fixed: wait after the VM resets, before the first call "
                        "(default %(default)s)")
    p.add_argument("--osworld-teardown-wait-s", type=float, default=OSWORLD_TEARDOWN_WAIT_S,
                   help="osworld-fixed: wait before scoring, after the last call "
                        "(default %(default)s)")
    p.add_argument("--clock-skew-ms", type=float, default=5.0,
                   help="a measured gap this far below zero is clock-alignment noise and "
                        "becomes 0; a larger negative gap means the calls of one session "
                        "overlapped and is an error (default %(default)s)")


def _read_jsonl(path: Path) -> list[dict]:
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def convert(calls: list[dict], tasks: dict[str, dict], *, tool_gap: str = "measured",
            osworld_waits: tuple[float, float, float] = (
                OSWORLD_STEP_WAIT_S, OSWORLD_SETUP_WAIT_S, OSWORLD_TEARDOWN_WAIT_S),
            clock_skew_ms: float = 5.0) -> tuple[list[dict], dict]:
    """Group calls into sessions. Returns ``(rows, report)``; raises CaptureError."""
    report = {"calls": len(calls), "calls_without_session": 0, "sessions_dropped": {},
              "clamped_gaps": 0, "unfinished_calls": 0}

    # Engine-clock alignment, as bench validate does it: arrival is wall clock,
    # the other timestamps are monotonic, and the smallest queued - arrival is
    # the best estimate of their offset (the call whose pickup delay was least).
    stamped = [c for c in calls if c.get("queued_ts") is not None and c.get("arrival_time") is not None]
    if not stamped:
        raise CaptureError("no call carries engine timestamps")
    offset = min(c["queued_ts"] - c["arrival_time"] for c in stamped)

    by_session: dict[str, list[dict]] = {}
    for call in calls:
        if call.get("session_id") is None:
            report["calls_without_session"] += 1
            continue
        by_session.setdefault(call["session_id"], []).append(call)

    kept = {}
    for session_id, session_calls in by_session.items():
        session_calls.sort(key=lambda c: c["call_index"])
        unfinished = [c for c in session_calls if c["status"] != "finished"]
        if unfinished:
            report["unfinished_calls"] += len(unfinished)
            report["sessions_dropped"][session_id] = (
                f"{len(unfinished)} of its {len(session_calls)} calls did not finish "
                f"({', '.join(sorted({c['status'] for c in unfinished}))}); a missing call "
                f"would break the chain")
            continue
        kept[session_id] = session_calls
    if not kept:
        raise CaptureError("no session survived: " + ("; ".join(
            f"{s}: {why}" for s, why in report["sessions_dropped"].items())
            or "the capture has no call with a session id (X-Session-ID)"))

    step_wait, setup_wait, teardown_wait = osworld_waits
    skew_ns = clock_skew_ms * 1e6
    t0 = min(c["arrival_time"] + offset for cs in kept.values() for c in cs)
    rows = []
    gaps_ns, setups_ns, teardowns_ns = [], [], []
    for session_id, session_calls in kept.items():
        subs = []
        for j, call in enumerate(session_calls):
            if len(call["input_tok_ids"]) != call["input_toks"] or len(call["output_tok_ids"]) != call["output_toks"]:
                raise CaptureError(f"{session_id} call {j}: token ids do not match the counts")
            measured = 0
            if j + 1 < len(session_calls):
                nxt = session_calls[j + 1]
                gap = ((nxt["arrival_time"] + offset) - call["last_token_ts"]) * NS
                if gap < -skew_ns:
                    raise CaptureError(
                        f"{session_id}: call {j + 1} reached the engine {-gap / 1e6:.1f} ms "
                        f"before call {j} finished. One session id is being used by calls "
                        f"that overlap, or the clocks do not line up")
                if gap < 0:
                    report["clamped_gaps"] += 1
                measured = max(0, round(gap))
                gaps_ns.append(measured)
            sub = {
                "input_toks": call["input_toks"],
                "output_toks": call["output_toks"],
                "input_tok_ids": call["input_tok_ids"],
                "output_tok_ids": call["output_tok_ids"],
                "tool_duration_ns": measured,
                "measured_tool_duration_ns": measured,
                "capture_request_id": call["request_id"],
            }
            if tool_gap == "osworld-fixed":
                sub["tool_duration_ns"] = round(step_wait * NS) if j + 1 < len(session_calls) else 0
            subs.append(sub)

        first, last = session_calls[0], session_calls[-1]
        row = {"session_id": session_id,
               "arrival_time_ns": max(0, round(((first["arrival_time"] + offset) - t0) * NS))}
        task = tasks.get(session_id)
        if task is not None:
            setup = max(0, round((first["arrival_time"] - task["start_wall"]) * NS))
            teardown = max(0, round((task["end_wall"] - last["done_wall"]) * NS))
            setups_ns.append(setup)
            teardowns_ns.append(teardown)
            row["setup_ns"], row["teardown_ns"] = setup, teardown
            row["measured_setup_ns"], row["measured_teardown_ns"] = setup, teardown
        if tool_gap == "osworld-fixed":
            row["setup_ns"] = round(setup_wait * NS)
            row["teardown_ns"] = round(teardown_wait * NS)
        row["sub_requests"] = subs
        rows.append(row)

    rows.sort(key=lambda r: (r["arrival_time_ns"], r["session_id"]))
    lengths = [c["finish_reason"] for cs in kept.values() for c in cs]
    report.update(
        sessions=len(rows), calls_kept=sum(len(r["sub_requests"]) for r in rows),
        finished_by_length=sum(1 for r in lengths if r == "length"),
        gap_ns=_stats(gaps_ns), setup_ns=_stats(setups_ns), teardown_ns=_stats(teardowns_ns),
        tool_gap=tool_gap, clock_offset_s=offset)
    return rows, report


def _stats(values: list[int]) -> dict | None:
    if not values:
        return None
    return {"n": len(values), "min": min(values), "median": round(statistics.median(values)),
            "max": max(values)}


def run(args: argparse.Namespace) -> int:
    capture = Path(args.capture_dir)
    calls_path = capture / "calls.jsonl"
    if not calls_path.exists():
        print(f"{calls_path} not found: --capture-dir must be a bench serve output directory",
              file=sys.stderr)
        return 2
    output = Path(args.output)
    if output.exists() and not args.force:
        print(f"{output} exists; pass --force to overwrite it", file=sys.stderr)
        return 2

    task_log = Path(args.task_log) if args.task_log else capture / "tasks.jsonl"
    tasks = {}
    if task_log.exists():
        tasks = {t["session_id"]: t for t in _read_jsonl(task_log)}
    elif args.task_log:
        print(f"{task_log} not found", file=sys.stderr)
        return 2

    try:
        rows, report = convert(
            _read_jsonl(calls_path), tasks, tool_gap=args.tool_gap,
            osworld_waits=(args.osworld_step_wait_s, args.osworld_setup_wait_s,
                           args.osworld_teardown_wait_s),
            clock_skew_ms=args.clock_skew_ms)
    except CaptureError as exc:
        print(f"cannot convert {capture}: {exc}", file=sys.stderr)
        return 1

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    _print_report(report, output, bool(tasks))
    return 0


def _print_report(report: dict, output: Path, had_task_log: bool) -> None:
    def ms(stat):
        return ("n/a" if stat is None else
                f"min {stat['min'] / 1e6:.1f}, median {stat['median'] / 1e6:.1f}, max {stat['max'] / 1e6:.1f} ms")

    print(f"wrote {report['sessions']} sessions, {report['calls_kept']} calls -> {output}")
    print(f"  tool gap: {report['tool_gap']}; measured gaps: {ms(report['gap_ns'])}")
    if had_task_log:
        print(f"  measured setup: {ms(report['setup_ns'])}; teardown: {ms(report['teardown_ns'])}")
    else:
        print("  no task log: sessions have no setup_ns / teardown_ns")
    if report["calls_without_session"]:
        print(f"  {report['calls_without_session']} calls had no X-Session-ID and were left out")
    for session_id, why in report["sessions_dropped"].items():
        print(f"  dropped session {session_id}: {why}")
    if report["clamped_gaps"]:
        print(f"  {report['clamped_gaps']} gaps were within clock-alignment noise below zero and became 0")
    if report["finished_by_length"]:
        print(f"  {report['finished_by_length']} of {report['calls_kept']} calls ended at their "
              f"max_tokens cap (finish_reason length), not by the model stopping")
