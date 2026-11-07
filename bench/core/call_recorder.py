"""Record every call a vLLM server serves, with its exact token ids and timings.

``bench serve`` runs vLLM's own OpenAI app on the engine ``bench run`` builds,
and the harnesses that talk to it (BFCL, OSWorld) are unmodified apart from a
session header. The server's request handlers all end in
``AsyncLLM.generate(prompt, sampling_params, request_id, ..., session_id=...)``,
so observing that one method sees every call after the chat template and the
tokenizer have run: the prompt is already token ids, the session id has already
been read from ``X-Session-ID``, and the outputs are the engine's own. Nothing
is asked of the client, and what the client receives is not touched.

Two files are written, one line per call, as each call finishes (so a killed
run keeps what it had, and the ids are not held in memory)::

    calls.jsonl     the full record: ids, timestamps, cache hit, preemptions
    requests.jsonl  bench run's schema (request_id, counts, five timestamps),
                    so ``bench validate`` reads a capture like any bench run
"""

from __future__ import annotations

import asyncio
import functools
import json
import time
from pathlib import Path
from typing import Any

CALLS_FILE = "calls.jsonl"
REQUESTS_FILE = "requests.jsonl"

# RequestStateStats fields, as bench run records them. arrival_time is the
# front end's wall clock; the others are the engine core's monotonic clock.
_TIMESTAMPS = ("arrival_time", "queued_ts", "scheduled_ts", "first_token_ts",
               "last_token_ts")


def _prompt_ids(prompt: Any) -> list[int] | None:
    """The token ids of the prompt a handler passed to ``generate``, if it has them."""
    if isinstance(prompt, dict):
        ids = prompt.get("prompt_token_ids")
    else:
        ids = getattr(prompt, "prompt_token_ids", None)
    return list(ids) if ids is not None else None


class CallRecorder:
    """Wrap ``AsyncLLM.generate`` and write one record per call."""

    def __init__(self, output_dir: Path, include_ids: bool = True):
        # A replay (``bench run`` on sessions) already holds every id in its
        # dataset, so it leaves them out of calls.jsonl; a capture is where they
        # come from and keeps them.
        self.include_ids = include_ids
        self.output_dir = Path(output_dir)
        # 'x': never append to or overwrite another capture's files.
        self._calls = (self.output_dir / CALLS_FILE).open("x")
        self._requests = (self.output_dir / REQUESTS_FILE).open("x")
        self._session_calls: dict[str, int] = {}
        self._patched: tuple[Any, Any] | None = None
        self.num_calls = 0
        self.num_aborted = 0

    # -- installation -------------------------------------------------------

    def install(self, async_llm_cls: Any) -> None:
        """Replace ``generate`` on the class, for this process, until ``uninstall``."""
        if self._patched is not None:
            raise RuntimeError("CallRecorder is already installed")
        original = async_llm_cls.generate
        self._patched = (async_llm_cls, original)
        async_llm_cls.generate = self.wrap(original)

    def uninstall(self) -> None:
        if self._patched is not None:
            cls, original = self._patched
            cls.generate = original
            self._patched = None

    def close(self) -> None:
        self.uninstall()
        self._calls.close()
        self._requests.close()

    # -- the wrapper --------------------------------------------------------

    def wrap(self, original: Any) -> Any:
        recorder = self

        @functools.wraps(original)
        async def generate(engine, prompt, sampling_params, request_id, **kwargs):
            record = recorder._start(prompt, sampling_params, request_id,
                                     kwargs.get("session_id"))
            status = "finished"
            try:
                async for output in original(engine, prompt, sampling_params,
                                             request_id, **kwargs):
                    recorder._observe(record, output, sampling_params)
                    yield output
            except (asyncio.CancelledError, GeneratorExit):
                # The client went away and vLLM aborted the request.
                status = "aborted"
                raise
            except BaseException:
                status = "error"
                raise
            finally:
                recorder._finish(record, status)

        return generate

    # -- one call -----------------------------------------------------------

    def _start(self, prompt, sampling_params, request_id, session_id) -> dict:
        call_index = None
        if session_id is not None:
            call_index = self._session_calls.get(session_id, 0)
            self._session_calls[session_id] = call_index + 1
        return {
            "request_id": request_id,
            "session_id": session_id,
            "call_index": call_index,
            "max_tokens": getattr(sampling_params, "max_tokens", None),
            "submit_wall": time.time(),
            "input_tok_ids": _prompt_ids(prompt),
            "output_tok_ids": [],
            "finish_reason": None,
            "cached_tokens": None,
            "metrics": None,
        }

    def _observe(self, record: dict, output: Any, sampling_params: Any) -> None:
        if record["input_tok_ids"] is None and getattr(output, "prompt_token_ids", None):
            record["input_tok_ids"] = list(output.prompt_token_ids)
        if output.outputs:
            completion = output.outputs[0]
            # DELTA yields only the new ids; CUMULATIVE and FINAL_ONLY yield all
            # of them so far. A streaming request is DELTA, a plain one FINAL_ONLY.
            kind = getattr(getattr(sampling_params, "output_kind", None), "name", "")
            if kind == "DELTA":
                record["output_tok_ids"].extend(completion.token_ids)
            else:
                record["output_tok_ids"] = list(completion.token_ids)
            if completion.finish_reason is not None:
                record["finish_reason"] = completion.finish_reason
        if getattr(output, "num_cached_tokens", None) is not None:
            record["cached_tokens"] = output.num_cached_tokens
        if getattr(output, "metrics", None) is not None:
            record["metrics"] = output.metrics

    def _finish(self, record: dict, status: str) -> None:
        metrics = record.pop("metrics")
        stamps = {name: getattr(metrics, name, None) for name in _TIMESTAMPS}
        input_ids = record["input_tok_ids"] or []
        output_ids = record["output_tok_ids"]
        full = {
            **{k: record[k] for k in ("request_id", "session_id", "call_index")},
            "input_toks": len(input_ids),
            "output_toks": len(output_ids),
            **({"input_tok_ids": input_ids, "output_tok_ids": output_ids}
               if self.include_ids else {}),
            "max_tokens": record["max_tokens"],
            "finish_reason": record["finish_reason"],
            "status": status,
            "cached_tokens": record["cached_tokens"],
            "preemptions": getattr(metrics, "num_preemptions", None),
            "submit_wall": record["submit_wall"],
            "done_wall": time.time(),
            **stamps,
        }
        self._calls.write(json.dumps(full, separators=(",", ":")) + "\n")
        self._calls.flush()
        self._requests.write(json.dumps({
            "request_id": record["request_id"],
            "input_toks": len(input_ids),
            "output_toks": len(output_ids),
            **stamps,
        }, separators=(",", ":")) + "\n")
        self._requests.flush()
        self.num_calls += 1
        if status != "finished":
            self.num_aborted += 1
