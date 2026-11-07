import bisect
import json
import random
from collections import deque
from .logger import get_logger


def _new_id_stats():
    return dict(with_ids=0, mismatched=0, in_short=0, in_long=0,
                out_short=0, out_long=0)


class Router:
    def __init__(
            self,
            num_instances,
            schedulers, req_num,
            routing_policy="RR",
            seed=42,
            max_concurrent_sessions=0
    ):
        self.schedulers = schedulers
        self.num_instances = num_instances
        self.prefill_schedulers = [s for s in schedulers if s.pd_type != "decode"]
        self.prefill_instances = len(self.prefill_schedulers)
        self.decode_schedulers = [s for s in schedulers if s.pd_type == "decode"]
        self.decode_instances = len(self.decode_schedulers)
        self.req_num = req_num
        self.routing_policy = routing_policy.upper()
        self.seed = seed
        self._rnd = random.Random(seed) if seed is not None else random
        self.prefill_rr_counter = 0
        self.decode_rr_counter = 0

        # Pending requests (loaded but not yet routed)
        self._pending_requests = []
        self._pending_idx = 0
        self._enable_prefix_caching = False
        self._is_init = True
        self._id_stats = None   # token-id vs count tally while a file loads
        self._has_sessions = False

        # Closed loop: at most this many sessions run at once, as a harness with
        # that many workers would run them (BFCL --num-threads, OSWorld num_envs).
        # 0 is the open loop, where every session starts at its own
        # arrival_time_ns. The sessions beyond the limit wait in the backlog, in
        # file order, for a slot to free.
        self.max_concurrent_sessions = max_concurrent_sessions
        self._session_backlog = deque()  # ids of sessions waiting for a slot
        self._sessions_started = 0

        # Agentic session dependency tracking
        self._deferred_sessions = {}     # session_id -> session state dict
        self._request_to_session = {}    # request_id -> (session_id, sub_request_index)
        self._next_request_id = 0        # monotonic counter for unique request IDs

        if self.routing_policy == "RR":
            self._select_instance = self._rr_select
        elif self.routing_policy == "RAND":
            self._select_instance = self._rand_select
        elif self.routing_policy == "LOAD":
            self._select_instance = self._least_load_select
        elif self.routing_policy == "CUSTOM":
            self._select_instance = self._custom_select
        else:
            raise ValueError(f"Unknown routing_policy '{routing_policy}'. "
                             "Supported: RR, RAND, LOAD, CUSTOM")
        self.logger = get_logger(self.__class__)

    # -----------------------------------------------------------------------
    # Instance selection policies
    # -----------------------------------------------------------------------

    def _get_counter(self, role):
        return self.decode_rr_counter if role == "decode" else self.prefill_rr_counter

    def _set_counter(self, role, value):
        if role == "decode":
            self.decode_rr_counter = value
        else:
            self.prefill_rr_counter = value

    def _rr_select(self, schedulers, role):
        num_instances = len(schedulers)
        idx = self._get_counter(role) % num_instances
        self._set_counter(role, idx + 1)
        return idx

    def _rand_select(self, schedulers, role):
        return self._rnd.randrange(len(schedulers))

    def _least_load_select(self, schedulers, role):
        """vLLM-style least-loaded routing, normalized by instance capacity."""
        best_idx = 0
        best_score = float('inf')
        num_instances = len(schedulers)
        start = self._get_counter(role) % num_instances
        for offset in range(num_instances):
            idx = (start + offset) % num_instances
            sched = schedulers[idx]
            waiting = len(sched.waiting)
            running = len(sched.running)
            raw_score = waiting * 4 + running
            capacity = getattr(sched, "max_num_seqs", 0)
            score = raw_score
            if capacity not in (0, float('inf')):
                score = raw_score / capacity
            if score < best_score:
                best_score = score
                best_idx = idx
        self._set_counter(role, (best_idx + 1) % num_instances)
        return best_idx

    def _custom_select(self, schedulers, role):
        raise NotImplementedError("Implement custom routing policy.")

    # -----------------------------------------------------------------------
    # Request loading and real-time routing
    # -----------------------------------------------------------------------

    def load_requests(self, path, enable_prefix_caching=False, is_init=True):
        """Load requests from dataset into pending queue (not yet routed).

        Supports two JSONL formats:
        - Flat: {"input_toks", "output_toks", "arrival_time_ns", ...}
        - Agentic session: {"session_id", "arrival_time_ns", "sub_requests": [...]}

        For agentic sessions, only the first sub-request is added to the
        pending queue. Subsequent sub-requests are released dynamically
        via notify_request_completed() when predecessors finish.

        With ``max_concurrent_sessions`` the dataset must hold sessions only:
        the first N start at their ``setup_ns`` and the rest wait for a slot,
        so a session's own ``arrival_time_ns`` is not used.
        """
        dataset_name = path
        path = f'../{path}'
        self._enable_prefix_caching = enable_prefix_caching
        self._is_init = is_init
        loaded_lines = 0
        # The ids are only read when prefix caching is on, so only then is a
        # mismatch with the counts worth reporting.
        self._id_stats = _new_id_stats() if enable_prefix_caching else None

        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue    # a trailing blank line is not a request
                if self.req_num > 0 and loaded_lines >= self.req_num:
                    break
                row = json.loads(line)
                if 'sub_requests' in row:
                    self._load_agentic_session(row, enable_prefix_caching)
                else:
                    if self.max_concurrent_sessions:
                        raise ValueError(
                            f"--max-concurrent-sessions replays sessions only, and "
                            f"{dataset_name} has a flat request (a row without "
                            f"sub_requests). Remove it, or run without the flag.")
                    self._load_flat_request(row, enable_prefix_caching)
                loaded_lines += 1

        # Sort pending requests by arrival time (agentic first sub-requests
        # may interleave with flat requests)
        self._pending_requests.sort(key=lambda r: r['arrival_time_ns'])

        self.logger.info("Loaded %d requests into pending queue "
                         "(%d agentic sessions deferred)",
                         len(self._pending_requests),
                         len(self._deferred_sessions))
        if self.max_concurrent_sessions:
            self.logger.info("Closed loop: %d sessions start now, %d wait for a slot "
                             "(--max-concurrent-sessions %d)",
                             self._sessions_started, len(self._session_backlog),
                             self.max_concurrent_sessions)
        self._warn_token_id_mismatch(dataset_name)

    def _tally_token_ids(self, call):
        """Compare one call's id lists with its counts, for the load summary.

        Advisory only: what the simulator does with the ids is unchanged. A call
        without ``input_tok_ids`` is deliberately count-only and is not tallied.
        """
        stats = self._id_stats
        if stats is None or not call.get('input_tok_ids'):
            return
        stats['with_ids'] += 1
        n_in_ids = len(call['input_tok_ids'])
        n_out_ids = len(call.get('output_tok_ids') or ())
        in_short = n_in_ids < int(call['input_toks'])
        in_long = n_in_ids > int(call['input_toks'])
        out_short = n_out_ids < int(call['output_toks'])
        out_long = n_out_ids > int(call['output_toks'])
        stats['in_short'] += in_short
        stats['in_long'] += in_long
        stats['out_short'] += out_short
        stats['out_long'] += out_long
        stats['mismatched'] += in_short or in_long or out_short or out_long

    def _warn_token_id_mismatch(self, dataset_name):
        """One warning per file when its ids do not match its counts.

        The prefix-cache hash chain is built from the ids alone
        (``kv_cache_manager.request_block_hashes``): the counts only cap how far
        a lookup may reach. A prompt token without an id can therefore never hit
        or be stored, and output ids shorter than the output hide the reuse of
        generated text by the next turn. Both change the simulated hit rate
        without any error, which is why this is reported.
        """
        stats, self._id_stats = self._id_stats, None
        if stats is None or not stats['mismatched']:
            return
        self.logger.warning(
            "%s: token ids differ from the counts in %d of %d calls that carry "
            "ids. Prefix caching hashes only the ids, so the simulated hit "
            "rate follows them and not the counts. Input ids shorter than "
            "input_toks: %d calls, longer: %d. Output ids shorter than "
            "output_toks (or missing): %d calls, longer: %d.",
            dataset_name, stats['mismatched'], stats['with_ids'],
            stats['in_short'], stats['in_long'],
            stats['out_short'], stats['out_long'])

    def _load_flat_request(self, row, enable_prefix_caching):
        """Load a single flat request into pending queue."""
        self._tally_token_ids(row)
        req_id = self._next_request_id
        self._next_request_id += 1
        req_data = {
            'index': req_id,
            'input_toks': int(row['input_toks']),
            'output_toks': int(row['input_toks'] + row['output_toks']),
            'arrival_time_ns': int(row['arrival_time_ns']),
        }
        if enable_prefix_caching:
            req_data['input_hash_ids'] = row.get('input_tok_ids', [])
            req_data['output_hash_ids'] = row.get('output_tok_ids', [])
        self._pending_requests.append(req_data)

    def _load_agentic_session(self, row, enable_prefix_caching):
        """Load an agentic session: first sub-request to pending, rest deferred."""
        sub_reqs = row['sub_requests']
        if not sub_reqs:
            return 0
        self._has_sessions = True
        for sub in sub_reqs:
            self._tally_token_ids(sub)
        session_id = row.get('session_id', f'session_{self._next_request_id}')
        base_id = self._next_request_id
        self._next_request_id += len(sub_reqs)
        closed_loop = bool(self.max_concurrent_sessions)
        # Closed loop never reads it: the session starts when a slot is free.
        arrival_ns = None if closed_loop else int(row['arrival_time_ns'])

        # Store session state for dependency chain. setup_ns and teardown_ns are
        # the harness's own time before the first call and after the last one
        # (VM reset, scoring); they are read in the closed loop only.
        session = {
            'sub_requests': sub_reqs,
            'next_index': 0,  # _start_session queues index 0 and sets this to 1
            'id_base': base_id,
            'setup_ns': int(row.get('setup_ns', 0)),
            'teardown_ns': int(row.get('teardown_ns', 0)),
        }
        self._deferred_sessions[session_id] = session

        if closed_loop and self._sessions_started >= self.max_concurrent_sessions:
            # No slot yet: this session starts when an earlier one completes.
            self._session_backlog.append(session_id)
            if not enable_prefix_caching:
                for sub in sub_reqs:
                    self._drop_token_ids(sub)
            return len(sub_reqs)

        # Open loop: the session's own arrival time. Closed loop: a slot is free
        # from the start, so the session begins once its setup is done.
        self._start_session(session_id, session,
                            session['setup_ns'] if closed_loop else arrival_ns,
                            insert_sorted=False)
        return len(sub_reqs)

    def _start_session(self, session_id, session, arrival_ns, insert_sorted):
        """Queue a session's first call at ``arrival_ns`` and take a slot.

        At load the rows are sorted afterwards (``insert_sorted=False``); a
        session that starts mid-run goes in at its place in the unconsumed part.
        """
        sub_reqs = session['sub_requests']
        first = sub_reqs[0]
        base_id = session['id_base']
        req_data = {
            'index': base_id,
            'input_toks': int(first['input_toks']),
            'output_toks': int(first['input_toks'] + first['output_toks']),
            'arrival_time_ns': arrival_ns,
            'session_id': session_id,
            'sub_request_index': 0,
        }
        if self._enable_prefix_caching:
            req_data['input_hash_ids'] = first.get('input_tok_ids', [])
            req_data['output_hash_ids'] = first.get('output_tok_ids', [])
        if insert_sorted:
            self._insert_pending_sorted(req_data)
        else:
            self._pending_requests.append(req_data)
        self._request_to_session[base_id] = (session_id, 0)
        session['next_index'] = 1  # index 0 is queued now
        self._sessions_started += 1

        # The ids now live in req_data alone. Without prefix caching they are
        # never read, so no sub-request keeps them while it waits to be released.
        # A later sub-request's ids are dropped when it is released.
        for sub in (sub_reqs if not self._enable_prefix_caching else sub_reqs[:1]):
            self._drop_token_ids(sub)

    @staticmethod
    def _drop_token_ids(call):
        """Forget a call's id lists once their only reader has them.

        The router keeps every loaded row for the whole run (``_pending_requests``
        by index, ``_deferred_sessions`` until a session ends), so ids left in a
        row are held until the run ends even after the call has finished. The
        row keeps its counts and ``tool_duration_ns``, which are read later.
        """
        call.pop('input_tok_ids', None)
        call.pop('output_tok_ids', None)

    def route_arrived_requests(self, current_time_ns):
        """Route requests that have arrived by current_time_ns to instances.

        Called at the start of each iteration in the main simulation loop.
        Returns the number of newly routed requests.
        """
        routed = 0
        while self._pending_idx < len(self._pending_requests):
            req_data = self._pending_requests[self._pending_idx]
            if req_data['arrival_time_ns'] > current_time_ns:
                break

            instance_id = self._select_instance(self.prefill_schedulers, "prefill")
            sched = self.prefill_schedulers[instance_id]

            # A flat request has neither; they only label a call in the outputs.
            session = dict(session_id=req_data.get('session_id'),
                           sub_request_index=req_data.get('sub_request_index'))
            if sched.enable_prefix_caching:
                sched.add_request([
                    req_data['index'], sched.model,
                    req_data['input_toks'], req_data['output_toks'],
                    req_data['arrival_time_ns'], sched.instance_id,
                    req_data.get('input_hash_ids', []), req_data.get('output_hash_ids', []),
                ], is_init=self._is_init, **session)
            else:
                sched.add_request([
                    req_data['index'], sched.model,
                    req_data['input_toks'], req_data['output_toks'],
                    req_data['arrival_time_ns'], sched.instance_id,
                ], is_init=self._is_init, **session)
            # The request holds the ids now; this row would keep them to the end.
            req_data.pop('input_hash_ids', None)
            req_data.pop('output_hash_ids', None)

            self._pending_idx += 1
            routed += 1

        return routed

    def loaded_requests(self):
        """The loaded request rows, in arrival order; read-only."""
        return tuple(self._pending_requests)

    def has_pending_requests(self):
        """Check if there are unrouted requests remaining."""
        return self._pending_idx < len(self._pending_requests)

    def get_first_arrival_time(self):
        """Return the first request's arrival time in ns, or 1 if no requests."""
        if self._pending_requests:
            return max(1, self._pending_requests[0]['arrival_time_ns'])
        return 1

    # -----------------------------------------------------------------------
    # Agentic dependency chain management
    # -----------------------------------------------------------------------

    def notify_request_completed(self, request_id, completion_time_ns):
        """Called when a request finishes. Releases the next sub-request in
        the session chain after the tool_call duration elapses.

        For flat requests (not in a session), this is a no-op.
        """
        session_info = self._request_to_session.pop(request_id, None)
        if session_info is None:
            return
        session_id, completed_idx = session_info
        session = self._deferred_sessions.get(session_id)
        if session is None:
            return

        sub_reqs = session['sub_requests']
        next_idx = session['next_index']
        base_id = session['id_base']

        # Get tool duration from the completed sub-request
        tool_duration_ns = int(sub_reqs[completed_idx].get('tool_duration_ns', 0))
        release_time_ns = completion_time_ns + tool_duration_ns

        if next_idx < len(sub_reqs):
            # Release next sub-request
            next_sub = sub_reqs[next_idx]
            next_id = base_id + next_idx
            req_data = {
                'index': next_id,
                'input_toks': int(next_sub['input_toks']),
                'output_toks': int(next_sub['input_toks'] + next_sub['output_toks']),
                'arrival_time_ns': release_time_ns,
                'session_id': session_id,
                'sub_request_index': next_idx,
            }
            if self._enable_prefix_caching:
                req_data['input_hash_ids'] = next_sub.get('input_tok_ids', [])
                req_data['output_hash_ids'] = next_sub.get('output_tok_ids', [])
            # Insert in sorted position after _pending_idx
            self._insert_pending_sorted(req_data)
            self._request_to_session[next_id] = (session_id, next_idx)
            session['next_index'] = next_idx + 1
            self._drop_token_ids(next_sub)
        else:
            # Session complete — all sub-requests have been released
            del self._deferred_sessions[session_id]
            if self._session_backlog:
                # Closed loop: the freed slot goes to the next session in file
                # order, once the harness has torn this one down and set the next
                # one up.
                next_session_id = self._session_backlog.popleft()
                next_session = self._deferred_sessions[next_session_id]
                self._start_session(
                    next_session_id, next_session,
                    completion_time_ns + session['teardown_ns'] + next_session['setup_ns'],
                    insert_sorted=True)

    def _insert_pending_sorted(self, req_data):
        """Insert a request into _pending_requests maintaining arrival-time
        sort order for the not-yet-consumed portion (from _pending_idx onward)."""
        arrival = req_data['arrival_time_ns']
        # Binary search in the unconsumed portion
        lo = self._pending_idx
        hi = len(self._pending_requests)
        while lo < hi:
            mid = (lo + hi) // 2
            if self._pending_requests[mid]['arrival_time_ns'] <= arrival:
                lo = mid + 1
            else:
                hi = mid
        self._pending_requests.insert(lo, req_data)

    def has_deferred_sessions(self):
        """Check if there are agentic sessions with unreleased sub-requests."""
        return bool(self._deferred_sessions)

    def has_sessions(self):
        """Whether the dataset holds any session. True for the whole run: unlike
        ``has_deferred_sessions`` it does not fall once the chains are released,
        and it decides the output columns."""
        return self._has_sessions

    def get_next_pending_arrival(self):
        """Return the next pending request's arrival time, or None."""
        if self._pending_idx < len(self._pending_requests):
            return self._pending_requests[self._pending_idx]['arrival_time_ns']
        return None

    # -----------------------------------------------------------------------
    # Legacy: upfront routing (kept for backward compat)
    # -----------------------------------------------------------------------

    def generate(self, path, enable_prefix_caching=False, is_init=True):
        """Load and immediately route all requests (legacy behavior)."""
        self.load_requests(path, enable_prefix_caching, is_init)
        # Route all at once (arrival time ignored)
        self.route_arrived_requests(float('inf'))
        for scheduler in self.schedulers:
            self.logger.info(
                "Added %d requests to scheduler[%d] (%s type)",
                len(scheduler.waiting),
                scheduler.instance_id,
                scheduler.pd_type
            )

    def transfer_prefill_request(self, requests):
        for req in requests:
            instance_id = self._select_instance(self.decode_schedulers, "decode")
            self.decode_schedulers[instance_id].add_decode(req)
