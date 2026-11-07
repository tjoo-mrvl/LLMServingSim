"""The Sessions section of ``bench validate``.

``bench validate`` compares the simulator with vLLM as two piles of numbers: the
distribution of TTFT, TPOT and latency, with no idea which simulated request is
which real one. A workload of sessions can do better, because the simulator
replays the captured calls, so every call has a twin. The key is the session and
the call's position in it, which both sides carry: ``session_id`` and
``call_index`` in vLLM's ``calls.jsonl`` (written by ``bench serve`` and by a
``bench run`` replay), ``session id`` and ``sub_request_index`` in the
simulator's per-request CSV.

For every pair: how far the simulated TTFT is from the real one, how many prompt
tokens each side served from its prefix cache (the most direct check of the
simulator's cache model), and the preemptions. For every session: first call to
last, split into the time spent in LLM calls and the time spent waiting between
them, defined identically on both sides, so ``makespan == llm time + tool time``.

Whole-session numbers are only comparable when the real run waited as long as the
simulator was told to. That holds for a BFCL capture (measured waits) and for any
replay (same waits by construction); it does not for an OSWorld capture simulated
with fixed waits. ``compare_makespan=False`` leaves them out.

Nothing here fits anything: it reports.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from bench.core.plots import _mean, _percentile


def load_calls(path: Path) -> list[dict] | None:
    """The capture's calls, or None when there is no ``calls.jsonl`` with sessions."""
    if not path.exists():
        return None
    with path.open() as stream:
        calls = [json.loads(line) for line in stream if line.strip()]
    return calls if any(c.get("session_id") is not None for c in calls) else None


def _real_calls(calls: list[dict], arrival_ts, offset) -> dict:
    """``{(session, index): call}`` for the calls that finished and carry timestamps.

    ``arrival_ts`` and ``offset`` are validate's own anchor and clock offset, so a
    call's TTFT here is the one the distribution comparison uses."""
    out = {}
    for call in calls:
        if call.get("session_id") is None or call.get("status", "finished") != "finished":
            continue
        arr, _ = arrival_ts(call, offset)
        if arr is None or call.get("first_token_ts") is None or call.get("last_token_ts") is None:
            continue
        out[(call["session_id"], call["call_index"])] = {
            "arrival": arr, "first": call["first_token_ts"], "last": call["last_token_ts"],
            "cached": call.get("cached_tokens"), "preemptions": call.get("preemptions") or 0,
        }
    return out


def build(calls: list[dict], sim_rows: list[dict], *, arrival_ts, offset,
          compare_makespan: bool = True) -> dict:
    """Pair the two sides. ``sim_rows`` are validate's parsed simulator CSV rows."""
    real = _real_calls(calls, arrival_ts, offset)
    sim = {(r["session_id"], r["index"]): r for r in sim_rows if r.get("session_id")}
    keys = sorted(set(real) & set(sim))
    pairs = []
    for key in keys:
        r, s = real[key], sim[key]
        pairs.append({
            "key": key,
            "real_ttft": (r["first"] - r["arrival"]) * 1e3,
            "sim_ttft": s["ttft_ns"] / 1e6,
            "real_cached": r["cached"], "sim_cached": s["cached_tokens"],
            "real_preempt": r["preemptions"], "sim_preempt": s["preemptions"],
        })

    sessions = []
    if compare_makespan:
        by_real, by_sim = {}, {}
        for (sid, idx), r in real.items():
            by_real.setdefault(sid, {})[idx] = r
        for (sid, idx), s in sim.items():
            by_sim.setdefault(sid, {})[idx] = s
        for sid in sorted(set(by_real) & set(by_sim)):
            rc, sc = by_real[sid], by_sim[sid]
            if sorted(rc) != sorted(sc):        # a call missing on one side: not comparable
                continue
            order = sorted(rc)
            r_arr = [rc[i]["arrival"] for i in order]
            r_end = [rc[i]["last"] for i in order]
            s_arr = [sc[i]["arrival_ns"] / 1e9 for i in order]
            s_end = [sc[i]["end_ns"] / 1e9 for i in order]
            sessions.append({
                "session": sid, "calls": len(order),
                "real_makespan": (r_end[-1] - r_arr[0]) * 1e3,
                "sim_makespan": (s_end[-1] - s_arr[0]) * 1e3,
                "real_llm": sum(e - a for a, e in zip(r_arr, r_end)) * 1e3,
                "sim_llm": sum(e - a for a, e in zip(s_arr, s_end)) * 1e3,
                "real_tool": sum(r_arr[j + 1] - r_end[j] for j in range(len(order) - 1)) * 1e3,
                "sim_tool": sum(s_arr[j + 1] - s_end[j] for j in range(len(order) - 1)) * 1e3,
            })
    return {"pairs": pairs, "sessions": sessions, "compare_makespan": compare_makespan,
            "real_only": len(set(real) - set(sim)), "sim_only": len(set(sim) - set(real)),
            "real_calls": len(real), "sim_calls": len(sim)}


def _row(label: str, values: Sequence[float], fmt: str) -> str:
    if not values:
        return f"{label:<30}" + "".join(f"{'n/a':>11}" for _ in range(5))
    stats = (_mean(values), _percentile(values, 50), _percentile(values, 90),
             _percentile(values, 95), _percentile(values, 99))
    # A sign goes before the width in a format spec: "+.1f" -> ">+11.1f".
    spec = f">+11{fmt[1:]}" if fmt.startswith("+") else f">11{fmt}"
    return f"{label:<30}" + "".join(f"{s:{spec}}" for s in stats)


def format_section(report: dict) -> str:
    """The text appended to summary.txt."""
    pairs, sessions = report["pairs"], report["sessions"]
    lines = ["", "Sessions", "--------"]
    lines.append(f"{len(pairs)} calls paired on (session, call index): vLLM has {report['real_calls']}, "
                 f"the simulator {report['sim_calls']}; {report['real_only']} only in vLLM, "
                 f"{report['sim_only']} only in the simulator.")
    if not pairs:
        return "\n".join(lines) + "\n"

    header = f"{'Per call, paired':<30}{'Mean':>11}{'Median':>11}{'P90':>11}{'P95':>11}{'P99':>11}"
    lines += ["", header, "-" * len(header)]
    err = [p["sim_ttft"] - p["real_ttft"] for p in pairs]
    lines.append(_row("TTFT sim - vLLM (ms)", err, "+.1f"))
    lines.append(_row("|TTFT error| (ms)", [abs(e) for e in err], ".1f"))
    lines.append(_row("|TTFT error| (% of vLLM)",
                      [abs(p["sim_ttft"] - p["real_ttft"]) / p["real_ttft"] * 100
                       for p in pairs if p["real_ttft"] > 0], ".1f"))

    cached = [p for p in pairs if p["real_cached"] is not None]
    if cached:
        real_sum = sum(p["real_cached"] for p in cached)
        sim_sum = sum(p["sim_cached"] for p in cached)
        equal = sum(1 for p in cached if p["real_cached"] == p["sim_cached"])
        diff = (sim_sum - real_sum) / real_sum * 100 if real_sum else float("nan")
        lines += ["", f"Cached prompt tokens, summed over calls: vLLM {real_sum}, simulator {sim_sum} "
                      f"({diff:+.1f}%)",
                  f"Calls whose cached tokens are equal on both sides: {equal} of {len(cached)} "
                  f"({equal / len(cached) * 100:.1f}%)",
                  _row("cached sim - vLLM (tokens)",
                       [p["sim_cached"] - p["real_cached"] for p in cached], "+.1f")]
    lines.append(f"Preemptions, summed over calls: vLLM {sum(p['real_preempt'] for p in pairs)}, "
                 f"simulator {sum(p['sim_preempt'] for p in pairs)}")

    if not report["compare_makespan"]:
        lines += ["", "Whole-session times are not compared (--no-session-makespan): the real "
                      "run's waits are not the ones the simulator was given."]
    elif sessions:
        lines += ["", f"Per session ({len(sessions)} sessions with the same calls on both sides), "
                      f"seconds; makespan = LLM time + tool time",
                  f"{'':<22}{'vLLM':>12}{'Sim':>12}{'Diff%':>10}", "-" * 56]
        for label, key in (("Makespan", "makespan"), ("LLM time", "llm"), ("Tool time", "tool")):
            for stat, fn in (("Mean", _mean), ("Median", lambda v: _percentile(v, 50)),
                             ("P90", lambda v: _percentile(v, 90))):
                real_v = fn([s[f"real_{key}"] / 1e3 for s in sessions])
                sim_v = fn([s[f"sim_{key}"] / 1e3 for s in sessions])
                diff = (sim_v - real_v) / real_v * 100 if real_v else float("nan")
                lines.append(f"{label + ' ' + stat:<22}{real_v:>12.2f}{sim_v:>12.2f}{diff:>+9.1f}%")
        lines += ["", _row("|makespan error| (%)",
                          [abs(s["sim_makespan"] - s["real_makespan"]) / s["real_makespan"] * 100
                           for s in sessions if s["real_makespan"] > 0], ".1f")]
    return "\n".join(lines) + "\n"


def plot(report: dict, output_dir: Path, prefix: str, title: str) -> Path | None:
    """One figure: paired TTFT, paired cached tokens and, if compared, session makespan."""
    pairs, sessions = report["pairs"], report["sessions"]
    if not pairs:
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("TTFT per call (ms)", [p["real_ttft"] for p in pairs], [p["sim_ttft"] for p in pairs], True)]
    cached = [p for p in pairs if p["real_cached"] is not None]
    if cached:
        panels.append(("Cached prompt tokens per call", [p["real_cached"] for p in cached],
                       [p["sim_cached"] for p in cached], False))
    if report["compare_makespan"] and sessions:
        panels.append(("Session makespan (s)", [s["real_makespan"] / 1e3 for s in sessions],
                       [s["sim_makespan"] / 1e3 for s in sessions], True))

    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.5), squeeze=False)
    for ax, (label, real, sim, log) in zip(axes[0], panels):
        ax.scatter(real, sim, s=12, alpha=0.6)
        hi = max(max(real), max(sim), 1e-9)
        lo = min(x for x in list(real) + list(sim) if x > 0) if log and any(x > 0 for x in real) else 0
        ax.plot([lo, hi], [lo, hi], color="k", linewidth=0.8, linestyle="--")
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
        ax.set_xlabel(f"vLLM: {label}")
        ax.set_ylabel(f"Simulator: {label}")
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Sessions, paired per call — {title}")
    fig.tight_layout()
    name = f"{prefix}_sessions.png" if prefix else "sessions.png"
    out = output_dir / name
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
