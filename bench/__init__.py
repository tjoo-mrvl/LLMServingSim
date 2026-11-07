"""End-to-end vLLM benchmark + simulator validation.

``python -m bench run``
    Run a vLLM serving benchmark against a given dataset/model/engine config
    and write per-request timestamps + per-tick metrics under bench/results/.

``python -m bench serve``
    Serve a model with vLLM's own OpenAI server on the same engine ``run``
    builds, and record every call a client makes: exact prompt and output token
    ids, engine timestamps, prefix-cache hit, preemptions. For harnesses (BFCL,
    OSWorld) that decide each request from the last answer and so cannot be
    replayed from a file.

``python -m bench validate``
    Compare a finished bench run against simulator output for the same
    dataset/cluster, produce throughput / running-waiting / latency-CDF
    plots and a numeric TTFT/TPOT/throughput summary.

Module map:
    __main__.py                 CLI dispatch (run / serve / validate)
    core/                       internals
        runner.py               AsyncLLM driver (vLLM v1)
        serve.py                bench serve: vLLM's API server on bench's engine
        call_recorder.py        records every call the server serves (calls.jsonl)
        recorder.py             writes meta.json / requests.jsonl / timeseries.csv
        stat_logger.py          custom vLLM StatLoggerBase that fills timeseries
        validate.py             bench-vs-sim comparison
        session_report.py       paired per-call / per-session Sessions section
        plots.py                throughput / running-waiting / latency-CDF helpers
        logger.py               Rich-based logger + stdio capture
    harness/                    launchers that run BFCL and OSWorld against bench serve
        bfcl.py, osworld.py     session headers and a task log around the harness's own CLI
        qemu_provider.py        OSWorld VM provider that runs QEMU directly
        setup.sh                the pinned harness environments
    bench.sh                    host-side ``python -m bench run`` wrapper
    validate.sh                 host-side ``python -m bench validate`` wrapper
    results/                    output: bench/results/<run_id>/

Output schema (one bench run)::

    bench/results/<run_id>/
      meta.json              run metadata (model, vLLM version, engine kwargs,
                             dataset hash, wall-clock start/end)
      requests.jsonl         one row per request: arrival_time, queued_ts,
                             scheduled_ts, first_token_ts, last_token_ts,
                             input_toks, output_toks
      timeseries.csv         per-tick: t, prompt_throughput, gen_throughput,
                             running, waiting, kv_cache_pct
"""

__version__ = "0.1.0"
