"""CLI dispatch: ``python -m bench {run,serve,validate} ...``"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    # `serve` takes vLLM's own serve flags, which need vLLM to even parse, so it
    # is dispatched before this parser sees the arguments. `bench run` and
    # `bench validate` keep working without vLLM installed.
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        from bench.core.serve import main as serve_main
        return serve_main(sys.argv[2:])

    parser = argparse.ArgumentParser(prog="bench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run a vLLM benchmark and record results")
    from bench.core.runner import register_args as run_register
    run_register(p_run)

    # Listed for --help only; see the dispatch above.
    sub.add_parser("serve", add_help=False,
                   help="Serve a model with vLLM's OpenAI server and record every call "
                        "(takes vLLM's serve flags; `bench serve --help` lists them)")

    p_val = sub.add_parser("validate", help="Compare a bench run against simulator output")
    from bench.core.validate import register_args as val_register
    val_register(p_val)

    args = parser.parse_args()

    if args.cmd == "run":
        from bench.core.runner import run as run_bench
        return run_bench(args)
    if args.cmd == "validate":
        from bench.core.validate import run as run_validate
        return run_validate(args)

    parser.error(f"Unknown command: {args.cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
