"""Per-session summary of a run whose dataset holds agentic sessions.

One row per session, built from the finished requests of every instance. All
times are simulated nanoseconds, the clock of the per-request CSV.
"""

import csv
import os

COLUMNS = [
    'session id',
    'calls',
    'first arrival',        # the first call's arrival
    'last end',             # the last call's completion
    'makespan',             # last end - first arrival
    'llm time',             # sum over calls of (end_time - arrival), queueing included
    'tool time',            # sum over gaps of (next call's arrival - this call's end)
    'prompt tokens',
    'cached tokens',        # served from the prefix cache at each call's first admission
    'computed prompt tokens',  # prompt tokens - cached tokens
    'output tokens',
    'preemptions',
]


def default_session_output_path(output_file):
    """``<output stem>_sessions<ext>``, next to the per-request CSV."""
    stem, ext = os.path.splitext(output_file)
    return f'{stem}_sessions{ext or ".csv"}'


def session_rows(schedulers):
    """One summary row per session, ordered by first arrival then session id.

    ``makespan == llm time + tool time`` for a session whose calls run one after
    another, which is how sessions are released: the sum telescopes. Computed
    tokens ignore recomputation after a preemption (``preemptions`` says whether
    there was any); they are the prompt tokens the cache did not supply at the
    first admission.
    """
    by_session = {}
    for sched in schedulers:
        for req in sched.done:
            if req.session_id is not None:
                by_session.setdefault(req.session_id, []).append(req)

    rows = []
    for session_id, reqs in by_session.items():
        reqs.sort(key=lambda r: r.sub_request_index)
        first_arrival = reqs[0].arrival
        last_end = max(r.end_time for r in reqs)
        llm_time = sum(r.end_time - r.arrival for r in reqs)
        tool_time = sum(nxt.arrival - cur.end_time for cur, nxt in zip(reqs, reqs[1:]))
        prompt = sum(r.input for r in reqs)
        cached = sum(r.first_prefix_cache_hit or 0 for r in reqs)
        rows.append([
            session_id, len(reqs), first_arrival, last_end, last_end - first_arrival,
            llm_time, tool_time, prompt, cached, prompt - cached,
            sum(r.output - r.input for r in reqs),
            sum(r.num_preemptions for r in reqs),
        ])
    rows.sort(key=lambda row: (row[2], row[0]))
    return rows


def save_session_output(schedulers, path):
    """Write the summary. A relative path is repository-relative, as for ``--output``."""
    if not os.path.isabs(path):
        path = f'../{path}'
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows(session_rows(schedulers))
