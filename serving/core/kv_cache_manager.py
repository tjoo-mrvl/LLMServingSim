"""Tiered KV cache manager over per-tier :class:`BlockPool`s.

Port of vLLM v0.19.0's ``vllm/v1/core/kv_cache_manager.py`` plus the parts of
``single_type_kv_cache_manager.py`` that a full-attention, single-group model
needs, extended with a memory hierarchy.

The tiers share **one key space**. Block hashes are chained once at the NPU
block size (``hash(parent_hash, block_tokens)``, as vLLM does), and a lower tier
whose blocks are ``factor`` times larger keys on every ``factor``-th hash -- the
last fine hash of each coarse block. Because the chain is cumulative that single
hash identifies the whole prefix up to that point, so no concatenation and no
second hash function is needed. This is exactly
``offloading/scheduler.py::_get_block_hashes``.

Consequences of that shared key space, all deliberate:

* one walk over a request's hashes yields both the NPU hit and the lower-tier
  hit, instead of comparing two independent tree traversals
* the recoverable prefix is prefix-shaped: the walk stops at the first miss, so
  freeing a request's blocks in reverse order (tail first) keeps the head --
  and therefore the recoverable prefix -- alive longest
* only full blocks are indexed, so a resumed request always recomputes the
  remainder past its last complete block boundary: up to ``block_size`` tokens
  from the NPU, up to the coarse chunk from a lower tier

Traffic model. Recall (lower tier -> NPU) is on the critical path and is
charged. The write-through (NPU -> lower tier) is not: vLLM's own
``OffloadingConnector`` defers it to the next engine step and runs it on a
dedicated stream precisely so it cannot delay token generation, so its bytes are
reported for energy accounting only. Eviction from the NPU costs nothing --
either the data is a finished request's cache, or a copy already exists below.

A model with sliding-window layers uses :class:`HybridKVCacheManager`, vLLM
0.33's hybrid manager for full plus sliding-window attention, on the NPU tier
only.
"""

from dataclasses import dataclass

from .block_pool import NONE_HASH, BlockPool, Device


def cdiv(a, b):
    return -(-a // b)


def request_block_hashes(req, block_size):
    """Chained block hashes over ``input_hash_ids + output_hash_ids``.

    Computed once and cached on the request. The simulator knows the whole token
    sequence up front, so unlike vLLM -- which extends the chain each time an
    output token is appended -- the entire chain can be built in one pass. That
    is not future information leaking into scheduling: indexing into the chain
    is gated by ``num_computed_tokens`` at every call site, so a block only
    becomes insertable after its tokens have actually been computed.

    Returns an empty list for workloads that carry no token ids, which disables
    prefix caching for those requests without disabling allocation.
    """
    cached = req.block_hashes
    if cached is not None:
        return cached

    tokens = req.input_hash_ids
    if not tokens:
        req.block_hashes = []
        return req.block_hashes
    if req.output_hash_ids:
        tokens = tokens + req.output_hash_ids

    hashes = []
    parent = NONE_HASH
    for start in range(0, len(tokens) - block_size + 1, block_size):
        parent = hash((parent, tuple(tokens[start:start + block_size])))
        hashes.append(parent)
    req.block_hashes = hashes
    return hashes


class TieredKVCacheManager:
    """Owns the per-request NPU block tables and the tier hierarchy.

    Args:
        block_size: NPU block size, and the granularity of the hash chain.
        npu_pool: the tier requests actually compute against.
        lower_pools: victim tiers in order (CPU, then CXL), each with a
            ``block_size`` that is a multiple of ``block_size``. Empty when
            ``--prefix-storage`` is not set, which is the default and matches
            plain vLLM: there is no host KV tier, so a preempted request
            recovers only what is still resident and recomputes the rest.
        enable_caching: mirrors ``--enable-prefix-caching``.
    """

    def __init__(self, block_size, npu_pool, lower_pools=(), enable_caching=True,
                 state_blocks_per_request=0):
        self.block_size = block_size
        # Blocks a request holds for its whole life regardless of length, for
        # a model whose layers keep a fixed per-sequence state instead of a
        # per-token cache. Gated DeltaNet is the case: a conv state plus a
        # recurrent state, 78 MB per sequence on Qwen3.8-27B across its 48
        # linear layers. They are held in a **separate** list from
        # ``req_to_blocks``, whose index is positional -- block ``i`` covers
        # tokens ``[i*block_size, (i+1)*block_size)`` -- so appending to it
        # would misalign every prefix hash.
        #
        # Charged as whole blocks because that is the pool's unit, which is
        # also what vLLM does: it pads the mamba page up to a KV block's page
        # so the groups share a page size, then gives each request one.
        self.state_blocks_per_request = max(int(state_blocks_per_request), 0)
        self.npu_pool = npu_pool
        self.lower_pools = list(lower_pools)
        self.enable_caching = enable_caching and npu_pool.enable_caching

        for pool in self.lower_pools:
            if pool.block_size % block_size != 0:
                raise ValueError(
                    f"[TieredKVCacheManager] {pool.tier}: block_size "
                    f"{pool.block_size} must be a multiple of the NPU block_size "
                    f"{block_size} -- the lower tier keys on every Nth hash of the "
                    f"same chain, so a non-integer factor has no key to use"
                )

        # request id -> its NPU blocks, in sequence order
        self.req_to_blocks = {}
        # request id -> its per-sequence state blocks, positionless
        self.req_to_state_blocks = {}
        # request id -> how many of those blocks are already indexed
        self.num_cached_block = {}

        # Drained once per scheduling step by take_traffic().
        self._recall_bytes = 0
        self._write_through_bytes = 0

    # -------------------- helpers --------------------

    def _factor(self, pool):
        return pool.block_size // self.block_size

    def _coarse_hash(self, hashes, pool, coarse_idx):
        """Key for coarse block ``coarse_idx`` of ``pool``: the last fine hash
        it covers. ``offloading/scheduler.py::_get_block_hashes``."""
        factor = self._factor(pool)
        fine_idx = factor * coarse_idx + factor - 1
        if fine_idx >= len(hashes):
            return None
        return hashes[fine_idx]

    # -------------------- lookup --------------------

    def get_computed_blocks(self, req):
        """Longest recoverable prefix for ``req``, split by tier.

        Returns ``(npu_blocks, num_npu_hit_tokens, num_lower_hit_tokens)``.
        ``num_lower_hit_tokens`` are tokens whose KV has to be recalled into
        fresh NPU blocks; the recall bytes are charged in
        :meth:`allocate_slots`, once the allocation is known to succeed.
        """
        if not self.enable_caching:
            return [], 0, 0

        hashes = request_block_hashes(req, self.block_size)
        if not hashes:
            return [], 0, 0

        # vLLM caps the hit at num_tokens - 1: at least one token must be
        # recomputed to produce logits. Combined with block alignment this is
        # why a fully resident resume still costs up to one block.
        max_hit_len = req.num_tokens_reached - 1
        max_blocks = max_hit_len // self.block_size

        npu_blocks = []
        for block_hash in hashes[:max_blocks]:
            block = self.npu_pool.get_cached_block(block_hash)
            if block is None:
                # The chain is cumulative, so a miss means everything after it
                # is uncomputed or gone. Stop.
                break
            npu_blocks.append(block)
        num_npu_hit = len(npu_blocks) * self.block_size

        num_lower_hit = self._lookup_lower(req, hashes, num_npu_hit)
        return npu_blocks, num_npu_hit, num_lower_hit

    def _lookup_lower(self, req, hashes, num_computed_tokens):
        """Extra tokens recoverable from a victim tier beyond the NPU hit.

        Mirrors ``get_num_new_matched_tokens``: round the NPU hit down to a
        coarse boundary, count consecutive coarse hits from there, and bail
        unless at least one whole coarse block is gained. The coarse block
        straddling the boundary is re-fetched -- transfers are block-granular.
        """
        for pool in self.lower_pools:
            coarse = pool.block_size
            num_coarse_blocks = req.num_tokens_reached // coarse
            full_block_tokens = coarse * num_coarse_blocks
            if full_block_tokens - num_computed_tokens < coarse:
                continue

            start_idx = num_computed_tokens // coarse
            hits = 0
            for idx in range(start_idx, num_coarse_blocks):
                block_hash = self._coarse_hash(hashes, pool, idx)
                if block_hash is None or pool.get_cached_block(block_hash) is None:
                    break
                hits += 1
            if hits == 0:
                continue

            gained = coarse * (start_idx + hits) - num_computed_tokens
            if gained < coarse:
                continue
            req.storage_hit_pool = pool
            req.storage_hit_blocks = hits
            return gained
        req.storage_hit_pool = None
        req.storage_hit_blocks = 0
        return 0

    # -------------------- allocation --------------------

    def _num_blocks_to_allocate(self, req, num_tokens, new_computed_blocks):
        """NPU blocks the pool would have to hand over to give ``req`` slots for
        ``num_tokens`` in total. Port of
        ``single_type_kv_cache_manager.get_num_blocks_to_allocate``.
        """
        req_blocks = self.req_to_blocks.get(req.id, ())
        num_required_blocks = cdiv(num_tokens, self.block_size)
        # The per-sequence state is taken once, on the request's first
        # allocation, and held until it is freed.
        state_needed = (
            self.state_blocks_per_request
            if req.id not in self.req_to_state_blocks else 0
        )
        if req.id in self.num_cached_block:
            # Fast path: a running request has no new prefix hits to account for.
            return max(num_required_blocks - len(req_blocks), 0) + state_needed
        num_known_blocks = len(new_computed_blocks) + len(req_blocks)
        num_new_blocks = max(num_required_blocks - num_known_blocks, 0)
        # A hit block sitting in the free list leaves it when touched, so it
        # consumes free capacity too and must be counted here.
        num_evictable = sum(1 for b in new_computed_blocks if b.ref_cnt == 0)
        return num_new_blocks + num_evictable + state_needed

    def can_fit_full_sequence(self, req, new_computed_blocks=None,
                              num_new_computed_tokens=0, num_lower_tier_tokens=0):
        """Would ``req``'s whole sequence fit, not just this step's chunk?

        vLLM's admission gate (``kv_cache_manager.can_fit_full_sequence``, called
        from ``schedule()`` under ``scheduler_reserve_full_isl``, which defaults
        to True). Without it, chunked prefill admits a request on the strength of
        its first chunk, the request then grows past what the pool can hold, and
        something has to be preempted -- the "over-admission and KV cache
        thrashing" the vLLM config docstring names.

        Measured on the RTX 4090 replay, the absence of this gate was worth
        ~230 preemptions and ~145k recomputed tokens at *every* utilization from
        0.8 to 1.0, i.e. it is not a capacity effect.
        """
        new_computed_blocks = new_computed_blocks or []
        total_computed = (req.num_computed_tokens + num_new_computed_tokens
                          + num_lower_tier_tokens)
        # The length reached so far, which for a request being admitted for the
        # first time is its whole prompt. num_tokens_reached rather than
        # num_computed_tokens: preemption resets the latter to 0.
        full_num_tokens = max(req.num_tokens_reached, total_computed)
        return self._num_blocks_to_allocate(
            req, full_num_tokens, new_computed_blocks
        ) <= self.npu_pool.get_num_free_blocks()

    def allocate_slots(self, req, num_new_tokens, new_computed_blocks=None,
                       num_new_computed_tokens=0, num_lower_tier_tokens=0):
        """Give ``req`` slots for ``num_new_tokens`` more tokens.

        Returns the newly allocated blocks, or **None** when the pool cannot
        satisfy the request -- and in that case nothing has been mutated. That
        all-or-nothing property in the same call that can fail is the point of
        the block pool: the previous allocator decided whether to preempt
        against one estimate and charged memory later against another.
        """
        new_computed_blocks = new_computed_blocks or []
        req_blocks = self.req_to_blocks.setdefault(req.id, [])

        num_local_computed = req.num_computed_tokens + num_new_computed_tokens
        total_computed = num_local_computed + num_lower_tier_tokens
        num_tokens_need_slot = total_computed + num_new_tokens

        if req.id in self.num_cached_block and (new_computed_blocks or num_lower_tier_tokens):
            # Running request: it cannot pick up new prefix hits mid-flight.
            raise RuntimeError(
                f"[TieredKVCacheManager] request {req.id} is running but was "
                f"given new computed blocks"
            )

        if self._num_blocks_to_allocate(
                req, num_tokens_need_slot, new_computed_blocks
        ) > self.npu_pool.get_num_free_blocks():
            return None

        # ---- past this point the allocation is guaranteed to succeed ----

        if new_computed_blocks or num_lower_tier_tokens:
            self.npu_pool.touch(new_computed_blocks)
            req_blocks.extend(new_computed_blocks)
            self.num_cached_block[req.id] = len(req_blocks)
            if num_lower_tier_tokens:
                self._charge_recall(req)

        self._allocate_state_blocks(req)
        new_blocks = self._allocate_new_blocks(req, num_tokens_need_slot)

        if self.enable_caching:
            # Cap at the reached length: only finalised tokens may be indexed.
            self.cache_blocks(
                req, min(total_computed + num_new_tokens, req.num_tokens_reached))
        return new_blocks

    def _allocate_state_blocks(self, req):
        """Take this request's per-sequence state blocks, once.

        Kept out of ``req_to_blocks`` and out of the returned block list: they
        back no tokens, so nothing may hash or index them.
        """
        n = self.state_blocks_per_request
        if not n or req.id in self.req_to_state_blocks:
            return
        self.req_to_state_blocks[req.id] = self.npu_pool.get_new_blocks(n)

    def _allocate_new_blocks(self, req, num_tokens):
        req_blocks = self.req_to_blocks[req.id]
        num_new = cdiv(num_tokens, self.block_size) - len(req_blocks)
        if num_new <= 0:
            return []
        new_blocks = self.npu_pool.get_new_blocks(num_new)
        req_blocks.extend(new_blocks)
        return new_blocks

    def _charge_recall(self, req):
        """Bytes moved from a victim tier into the NPU for a resume or a hit.

        Whole coarse blocks move, including the one straddling the NPU-hit
        boundary, so the charge is ``hits x bytes_per_block`` of that tier.
        """
        pool = req.storage_hit_pool
        if pool is None or req.storage_hit_blocks <= 0:
            return
        self._recall_bytes += req.storage_hit_blocks * pool.bytes_per_block
        req.storage_hit_pool = None
        req.storage_hit_blocks = 0

    # -------------------- caching --------------------

    def cache_blocks(self, req, num_tokens):
        """Index every block of ``req`` that is now full, then write down.

        Called from ``allocate_slots`` and again when a chunk completes, so it
        must be idempotent -- ``num_cached_block`` is what makes it so.
        """
        if not self.enable_caching:
            return
        hashes = request_block_hashes(req, self.block_size)
        if not hashes:
            return

        num_cached = self.num_cached_block.get(req.id, 0)
        num_full = min(num_tokens // self.block_size, len(hashes))
        if num_cached >= num_full:
            return

        blocks = self.req_to_blocks[req.id]
        if len(blocks) < num_full:
            raise RuntimeError(
                f"[TieredKVCacheManager] request {req.id}: {num_full} full blocks "
                f"to cache but only {len(blocks)} allocated"
            )
        self.npu_pool.cache_full_blocks(hashes, blocks, num_cached, num_full)
        self.num_cached_block[req.id] = num_full
        self._write_down(hashes, num_cached, num_full)

    def _write_down(self, hashes, num_cached, num_full):
        """Inclusive write-through into every victim tier.

        A coarse block is written once it is fully covered by indexed NPU
        blocks. The bytes are recorded for energy accounting only -- see the
        module docstring on why the latency is assumed overlapped.
        """
        for pool in self.lower_pools:
            factor = self._factor(pool)
            first = num_cached // factor
            last = num_full // factor          # exclusive; only complete coarse blocks
            for idx in range(first, last):
                block_hash = self._coarse_hash(hashes, pool, idx)
                if block_hash is None:
                    break
                if pool.cache_copy(block_hash):
                    self._write_through_bytes += pool.bytes_per_block

    # -------------------- release --------------------

    def free(self, req):
        """Release a finished request's blocks, keeping their hashes.

        Reverse order so the tail is reused first and the head -- the
        recoverable prefix -- survives longest.
        """
        blocks = self.req_to_blocks.pop(req.id, [])
        self.num_cached_block.pop(req.id, None)
        if blocks:
            self.npu_pool.free_blocks(reversed(blocks))
        # The state goes back too, on preemption as well as completion: vLLM
        # rebuilds a preempted sequence's recurrent state from the recomputed
        # prefix, it does not keep it.
        state = self.req_to_state_blocks.pop(req.id, [])
        if state:
            self.npu_pool.free_blocks(reversed(state))

    def preempt(self, req):
        """Release a *running* request's blocks so someone else can use them.

        Identical to :meth:`free`; kept as a separate call site because the
        request lives on and the scheduler counts these. Nothing here touches
        ``num_computed_tokens``: the request is re-admitted through the normal
        path, and :meth:`get_computed_blocks` re-derives where it got to. That
        is vLLM's behaviour, not a deviation from it -- with a victim tier the
        recovery is a recall, and without one it is a recompute.
        """
        self.free(req)

    # -------------------- accounting --------------------

    def take_traffic(self):
        """``(recall_bytes, write_through_bytes)`` since the last call."""
        recall, write_through = self._recall_bytes, self._write_through_bytes
        self._recall_bytes = 0
        self._write_through_bytes = 0
        return recall, write_through

    def usage(self):
        return self.npu_pool.usage()

    def is_free(self):
        """Every tier back to a fully free list. End-of-run leak check."""
        return all(p.is_free() for p in [self.npu_pool] + self.lower_pools)


@dataclass(frozen=True)
class KVCacheGroup:
    """One of vLLM's KV cache groups: decoder layers sharing a block table.

    ``sliding_window`` is None for full attention. ``layers`` are decoder
    layer indices; every group's block is ``len(layers)`` layers' pages of one
    shared pool (``memory_model.kv_cache_groups``).
    """
    sliding_window: object
    layers: tuple


class HybridKVCacheManager(TieredKVCacheManager):
    """vLLM 0.33's hybrid KV cache manager for full plus sliding-window layers.

    Ports the parts of ``kv_cache_coordinator.HybridKVCacheCoordinator`` and
    ``single_type_kv_cache_manager`` (``FullAttentionManager``,
    ``SlidingWindowManager``) that such a model runs through, on the NPU tier:

    * every group keeps its own positional block list, drawing blocks from the
      one shared pool; a sliding group's entries wholly below its window are
      ``None``, vLLM's null block, and hold no memory
    * before each allocation, ``remove_skipped_blocks`` frees a sliding group's
      blocks wholly below ``processed - window + 1`` on the processed-token
      basis (``num_computed_tokens - num_in_flight_tokens``): in-flight steps
      still read them. The tail-first walk stops at the first null, as vLLM's
      ``_remove_blocks_in_range`` does
    * a group needs ``cdiv(tokens, block_size) - max(skipped, held)`` new
      blocks, summed over groups, all or nothing; the full-sequence gate caps a
      sliding group at ``SlidingWindowSpec.max_admission_blocks_per_request``
    * a prefix hit is the longest one every group accepts: the full groups'
      cached prefix, then a sliding window needs the ``cdiv(window - 1,
      block_size)`` blocks just before the hit cached in all its groups
      (``SlidingWindowManager.find_longest_cache_hit``); with one full type and
      one sliding type one pass converges
    * the prefix index keys a block by ``(group, hash)``, as vLLM's
      ``BlockHashWithGroupId`` does

    Only full blocks are indexed, as everywhere in the simulator; vLLM 0.33's
    partial-block hits are not modelled. Prefix-storage tiers, P/D, pipeline
    parallelism, speculative decoding and attention offloading are refused for
    these models at startup (``memory_model.require_hybrid_kv_support``).
    """

    def __init__(self, block_size, npu_pool, groups, max_in_flight_tokens, max_model_len,
                 enable_caching=True):
        super().__init__(block_size, npu_pool, (), enable_caching=enable_caching)
        self.groups = tuple(groups)
        self.full = [i for i, g in enumerate(self.groups) if g.sliding_window is None]
        self.sliding = [i for i, g in enumerate(self.groups) if g.sliding_window is not None]
        windows = {self.groups[i].sliding_window for i in self.sliding}
        if not self.full or len(windows) != 1:
            # vLLM's find_longest_cache_hit supports full attention plus one
            # other type; that is the case modelled here.
            raise NotImplementedError("The hybrid KV manager needs full attention plus one "
                                      "sliding window")
        self.window = windows.pop()
        # SlidingWindowManager._contiguous_blocks_for_hit, without EAGLE.
        self.window_hit_blocks = cdiv(self.window - 1, block_size)
        # SlidingWindowSpec.max_admission_blocks_per_request: the window plus
        # the tokens in flight, whose blocks are freed only once processed.
        self.sliding_admission_blocks = cdiv(
            min(self.window - 1 + max_in_flight_tokens, max_model_len), block_size) + 1

    def _skipped_blocks(self, group, num_tokens):
        """``get_num_skipped_tokens(num_tokens) // block_size`` for ``group``."""
        window = self.groups[group].sliding_window
        if window is None:
            return 0
        return max(0, num_tokens - window + 1) // self.block_size

    def _group_lists(self, req):
        return self.req_to_blocks.setdefault(req.id, [[] for _ in self.groups])

    # -------------------- lookup --------------------

    def get_computed_blocks(self, req):
        """Longest prefix every group can resume from, as ``(hits, tokens, 0)``.

        ``hits`` holds one positional list per group, ``None`` where a sliding
        group's block is below the window and need not be cached.
        """
        empty = ([[] for _ in self.groups], 0, 0)
        if not self.enable_caching:
            return empty
        hashes = request_block_hashes(req, self.block_size)
        if not hashes:
            return empty
        max_blocks = (req.num_tokens_reached - 1) // self.block_size
        pool = self.npu_pool

        # Full attention: every full group must hold the block (one hash walk).
        full_hits = {g: [] for g in self.full}
        for block_hash in hashes[:max_blocks]:
            blocks = [pool.get_cached_block((g, block_hash)) for g in self.full]
            if any(block is None for block in blocks):
                break
            for g, block in zip(self.full, blocks):
                full_hits[g].append(block)
        hit = len(full_hits[self.full[0]])

        # Sliding window, within that length: search right to left for the
        # contiguous run the window needs, cached in every sliding group.
        sliding_hits = {g: [None] * hit for g in self.sliding}
        run = 0
        found = False
        for i in range(hit - 1, -1, -1):
            blocks = [pool.get_cached_block((g, hashes[i])) for g in self.sliding]
            if any(block is None for block in blocks):
                run = 0
                continue
            for g, block in zip(self.sliding, blocks):
                sliding_hits[g][i] = block
            run += 1
            if run >= self.window_hit_blocks:
                hit = i + run
                found = True
                break
        if not found:
            # The run reaching block 0 counts even when shorter than the window.
            hit = run
        hits = [None] * len(self.groups)
        for g in self.full:
            hits[g] = full_hits[g][:hit]
        for g in self.sliding:
            hits[g] = sliding_hits[g][:hit]
        return hits, hit * self.block_size, 0

    # -------------------- allocation --------------------

    def _num_blocks_to_allocate(self, req, num_tokens, new_computed_blocks,
                                total_computed=0, admission_cap=False):
        """Blocks the pool must hand over, summed over groups. Port of the
        coordinator's ``get_num_blocks_to_allocate`` over each group's
        ``SingleTypeKVCacheManager.get_num_blocks_to_allocate``."""
        lists = self.req_to_blocks.get(req.id) or [[] for _ in self.groups]
        hits = new_computed_blocks or [[] for _ in self.groups]
        need = 0
        for g in range(len(self.groups)):
            required = cdiv(num_tokens, self.block_size)
            if admission_cap and g in self.sliding:
                required = min(required, self.sliding_admission_blocks)
            held = len(lists[g])
            skipped = self._skipped_blocks(g, total_computed)
            need += max(required - max(skipped, len(hits[g]) + held), 0)
            # Hit blocks sitting in the free list leave it when touched.
            skipped_hits = max(0, skipped - held)
            need += sum(1 for b in hits[g][skipped_hits:] if b is not None and b.ref_cnt == 0)
        return need

    def can_fit_full_sequence(self, req, new_computed_blocks=None,
                              num_new_computed_tokens=0, num_lower_tier_tokens=0):
        """The full-sequence gate, with vLLM's sliding-window admission cap."""
        total_computed = req.num_computed_tokens + num_new_computed_tokens
        full_num_tokens = max(req.num_tokens_reached, total_computed)
        return self._num_blocks_to_allocate(
            req, full_num_tokens, new_computed_blocks, total_computed, admission_cap=True
        ) <= self.npu_pool.get_num_free_blocks()

    def remove_skipped_blocks(self, req, processed_tokens):
        """Free each sliding group's blocks wholly below its window.

        Tail first from the last skipped block, stopping at the first null:
        earlier entries were freed by an earlier call. Freed blocks keep their
        hashes, so they stay findable until evicted.
        """
        lists = self.req_to_blocks.get(req.id)
        if not lists:
            return
        for g in self.sliding:
            blocks = lists[g]
            end = min(self._skipped_blocks(g, processed_tokens), len(blocks))
            freed = []
            for i in range(end - 1, -1, -1):
                if blocks[i] is None:
                    break
                freed.append(blocks[i])
                blocks[i] = None
            if freed:
                self.npu_pool.free_blocks(freed)

    def allocate_slots(self, req, num_new_tokens, new_computed_blocks=None,
                       num_new_computed_tokens=0, num_lower_tier_tokens=0):
        """Give ``req`` slots for ``num_new_tokens`` more tokens in every group.

        As in vLLM, blocks below the window are freed first, even when the
        allocation then fails; that frees nothing still needed. Beyond that
        nothing is mutated on failure.
        """
        if num_lower_tier_tokens:
            raise RuntimeError("The hybrid KV manager has no lower tier")
        hits = new_computed_blocks or [[] for _ in self.groups]
        lists = self._group_lists(req)
        total_computed = req.num_computed_tokens + num_new_computed_tokens
        num_tokens_need_slot = total_computed + num_new_tokens
        if any(lists) and any(hits):
            raise RuntimeError(
                f"[HybridKVCacheManager] request {req.id} is running but was "
                f"given new computed blocks")

        self.remove_skipped_blocks(req, max(0, total_computed - req.num_in_flight_tokens))
        if self._num_blocks_to_allocate(
                req, num_tokens_need_slot, hits, total_computed) > self.npu_pool.get_num_free_blocks():
            return None

        # ---- past this point the allocation is guaranteed to succeed ----

        if any(hits):
            # add_local_computed_blocks: hits below the window become nulls.
            for g in range(len(self.groups)):
                skipped = self._skipped_blocks(g, total_computed)
                kept = hits[g][skipped:]
                self.npu_pool.touch([b for b in kept if b is not None])
                lists[g].extend([None] * skipped + kept)
            self.num_cached_block[req.id] = [len(blocks) for blocks in lists]

        new_blocks = []
        for g in range(len(self.groups)):
            num_new = cdiv(num_tokens_need_slot, self.block_size) - len(lists[g])
            if num_new > 0:
                blocks = self.npu_pool.get_new_blocks(num_new)
                lists[g].extend(blocks)
                new_blocks.extend(blocks)

        if self.enable_caching:
            self.cache_blocks(
                req, min(total_computed + num_new_tokens, req.num_tokens_reached))
        return new_blocks

    # -------------------- caching --------------------

    def cache_blocks(self, req, num_tokens):
        """Index each group's newly full blocks under ``(group, hash)``.

        Nulls are skipped, as vLLM never caches its null block. Idempotent
        through the per-group ``num_cached_block`` counts.
        """
        if not self.enable_caching:
            return
        hashes = request_block_hashes(req, self.block_size)
        if not hashes:
            return
        lists = self.req_to_blocks[req.id]
        counts = self.num_cached_block.setdefault(req.id, [0] * len(self.groups))
        num_full = min(num_tokens // self.block_size, len(hashes))
        for g, blocks in enumerate(lists):
            if counts[g] >= num_full:
                continue
            if len(blocks) < num_full:
                raise RuntimeError(
                    f"[HybridKVCacheManager] request {req.id}: {num_full} full blocks "
                    f"to cache in group {g} but only {len(blocks)} allocated")
            self.npu_pool.cache_full_blocks([(g, h) for h in hashes], blocks,
                                            counts[g], num_full)
            counts[g] = num_full

    # -------------------- release --------------------

    def free(self, req):
        """Release every group's blocks, tail first, keeping their hashes."""
        lists = self.req_to_blocks.pop(req.id, [])
        self.num_cached_block.pop(req.id, None)
        for blocks in lists:
            held = [b for b in reversed(blocks) if b is not None]
            if held:
                self.npu_pool.free_blocks(held)


def _selftest():
    """Runs with a plain ``python3 -m serving.core.kv_cache_manager``."""
    B, KB = 16, 1024
    BYTES = B * 128 * KB

    class Req:
        _next = 0

        def __init__(self, prompt, output=()):
            Req._next += 1
            self.id = Req._next
            self.input_hash_ids = list(prompt)
            self.output_hash_ids = list(output)
            self.original_input = len(prompt)
            self.num_computed_tokens = 0
            self.num_tokens_reached = len(prompt)
            self.block_hashes = None
            self.storage_hit_pool = None
            self.storage_hit_blocks = 0
            self.num_in_flight_tokens = 0

    def new_mgr(npu_blocks=64, lower=None, caching=True):
        npu = BlockPool(Device.NPU, npu_blocks, B, BYTES, enable_caching=caching)
        pools = []
        if lower:
            pools.append(BlockPool(Device.CPU, lower, 256, 16 * BYTES,
                                   enable_caching=caching))
        return TieredKVCacheManager(B, npu, pools, enable_caching=caching)

    # chained hashes: same tail tokens, different prefix -> different hash
    a, b = Req(list(range(0, 16)) + list(range(100, 116))), Req(list(range(50, 66)) + list(range(100, 116)))
    ha, hb = request_block_hashes(a, B), request_block_hashes(b, B)
    assert len(ha) == 2 and ha[1] != hb[1], "unchained hashes would collide here"

    # cold miss allocates everything; the hit path allocates nothing for the prefix
    m = new_mgr()
    r1 = Req(list(range(64)))
    blocks, npu_hit, low_hit = m.get_computed_blocks(r1)
    assert (blocks, npu_hit, low_hit) == ([], 0, 0)
    assert m.allocate_slots(r1, 64) is not None
    assert len(m.req_to_blocks[r1.id]) == 4
    r1.num_computed_tokens = 64

    r2 = Req(list(range(64)))                       # same prompt
    blocks, npu_hit, low_hit = m.get_computed_blocks(r2)
    assert npu_hit == 48 and low_hit == 0, (npu_hit, low_hit)   # capped at 64-1 -> 3 blocks
    free_before = m.npu_pool.get_num_free_blocks()
    assert m.allocate_slots(r2, 64 - npu_hit, blocks, npu_hit) is not None
    assert m.npu_pool.get_num_free_blocks() == free_before - 1, "only the tail block is new"

    # allocation failure returns None and mutates nothing
    m = new_mgr(npu_blocks=4)
    r = Req(list(range(64)))
    assert m.allocate_slots(r, 64) is not None
    r2 = Req(list(range(100, 164)))
    free_before = m.npu_pool.get_num_free_blocks()
    assert m.allocate_slots(r2, 64) is None
    assert m.npu_pool.get_num_free_blocks() == free_before
    assert m.req_to_blocks[r2.id] == []

    # preempt then resume with everything resident: no recall, and the recompute
    # is only the block-aligned remainder
    m = new_mgr(npu_blocks=64)
    r = Req(list(range(64)))
    m.allocate_slots(r, 64)
    r.num_computed_tokens = 64
    m.preempt(r)
    r.num_computed_tokens = 0
    blocks, npu_hit, low_hit = m.get_computed_blocks(r)
    assert low_hit == 0 and npu_hit == 48, (npu_hit, low_hit)
    assert m.take_traffic() == (0, 0), "resident resume must be free"
    m.allocate_slots(r, 64 - npu_hit, blocks, npu_hit)
    assert len(m.req_to_blocks[r.id]) == 4

    # preempt, force reuse, no lower tier -> full recompute, still no transfer
    m = new_mgr(npu_blocks=8)
    r = Req(list(range(128)))
    m.allocate_slots(r, 128)
    r.num_computed_tokens = 128
    m.preempt(r)
    r.num_computed_tokens = 0
    other = Req(list(range(500, 628)))
    m.allocate_slots(other, 128)                    # evicts every one of r's blocks
    m.req_to_blocks[r.id] = []
    m.num_cached_block.pop(r.id, None)
    _, npu_hit, low_hit = m.get_computed_blocks(r)
    assert (npu_hit, low_hit) == (0, 0), (npu_hit, low_hit)
    assert m.take_traffic() == (0, 0)

    # with a lower tier the same resume is a recall, not a recompute
    m = new_mgr(npu_blocks=64, lower=8)
    r = Req(list(range(512)))
    m.allocate_slots(r, 512)
    r.num_computed_tokens = 512
    _, wt = m.take_traffic()
    assert wt == 2 * 16 * BYTES, wt                 # two 256-token coarse blocks
    m.preempt(r)
    r.num_computed_tokens = 0
    m.req_to_blocks[r.id] = []
    m.num_cached_block.pop(r.id, None)
    fillers = []                                    # push every NPU block out...
    for i in range(16):
        f = Req(list(range(9000 + 100 * i, 9064 + 100 * i)))
        if m.allocate_slots(f, 64) is not None:
            fillers.append(f)
    _, npu_hit, low_hit = m.get_computed_blocks(r)
    assert npu_hit == 0 and low_hit == 512, (npu_hit, low_hit)
    for f in fillers:                               # ...then make room to resume
        m.free(f)
    m.take_traffic()
    assert m.allocate_slots(r, 1, [], 0, low_hit) is not None
    recall, _ = m.take_traffic()
    assert recall == 2 * 16 * BYTES, recall

    # coarse tier only hits on its own boundary
    m = new_mgr(npu_blocks=64, lower=8)
    r = Req(list(range(200)))                       # < one 256-token chunk
    m.allocate_slots(r, 200)
    r.num_computed_tokens = 200
    _, wt = m.take_traffic()
    assert wt == 0, "no complete coarse block yet"

    # caching disabled: no index, no hits, resume is a full recompute
    m = new_mgr(caching=False)
    r = Req(list(range(64)))
    m.allocate_slots(r, 64)
    r.num_computed_tokens = 64
    m.preempt(r)
    r.num_computed_tokens = 0
    assert m.get_computed_blocks(r) == ([], 0, 0)
    assert m.npu_pool.is_free()

    # can_fit_full_sequence: the gate refuses a request whose first chunk fits
    # but whose whole prompt does not
    m = new_mgr(npu_blocks=8)                       # 8 blocks = 128 tokens
    r = Req(list(range(2048)))                      # 128 full blocks wanted
    _, npu_hit, low_hit = m.get_computed_blocks(r)
    assert m.can_fit_full_sequence(r, [], npu_hit, low_hit) is False
    assert m.allocate_slots(r, 64) is not None, "a single chunk still fits"
    m.free(r)
    r2 = Req(list(range(100)))                      # 6 full blocks + tail
    assert m.can_fit_full_sequence(r2, [], 0, 0) is True
    # a hit already on the NPU does not have to be re-reserved
    m = new_mgr(npu_blocks=8)
    a = Req(list(range(64)))
    m.allocate_slots(a, 64); a.num_computed_tokens = 64
    b = Req(list(range(64)))
    blocks, npu_hit, low_hit = m.get_computed_blocks(b)
    assert npu_hit == 48
    assert m.can_fit_full_sequence(b, blocks, npu_hit, low_hit) is True

    # no leaks after a normal finish
    m = new_mgr()
    r = Req(list(range(64)))
    m.allocate_slots(r, 64)
    m.free(r)
    assert m.is_free(), m.npu_pool

    # ---- hybrid: one sliding-window group (window 64) and one full group ----
    # Hand-derived from vLLM 0.33's rules (B=16): a hit needs cdiv(63, 16) = 4
    # contiguous sliding blocks; the admission cap is cdiv(63 + 32, 16) + 1 = 7.
    def new_hybrid(npu_blocks=64, in_flight=32):
        npu = BlockPool(Device.NPU, npu_blocks, B, BYTES)
        groups = (KVCacheGroup(64, (0,)), KVCacheGroup(None, (1,)))
        return HybridKVCacheManager(B, npu, groups, in_flight, 4096)

    m = new_hybrid()
    assert (m.window_hit_blocks, m.sliding_admission_blocks) == (4, 7)
    r = Req(list(range(128)))
    assert m.allocate_slots(r, 128) is not None
    assert m.npu_pool.get_num_free_blocks() == 64 - 2 * 8, "8 blocks per group"
    # The chunk is still in flight: nothing below the window is freed yet.
    r.num_computed_tokens, r.num_in_flight_tokens = 128, 128
    m.remove_skipped_blocks(r, r.num_computed_tokens - r.num_in_flight_tokens)
    assert m.npu_pool.get_num_free_blocks() == 48
    # Processed: (128 - 64 + 1) // 16 = 4 sliding blocks go, then one new block
    # per group for token 129.
    r.num_in_flight_tokens = 0
    r.num_tokens_reached = 129
    assert m.allocate_slots(r, 1) is not None
    assert m.npu_pool.get_num_free_blocks() == 48 + 4 - 2
    sliding, full = m.req_to_blocks[r.id]
    assert sliding[:4] == [None] * 4 and None not in sliding[4:] and len(sliding) == 9
    assert len(full) == 9 and None not in full
    m.remove_skipped_blocks(r, 128)                 # stops at the first null
    assert m.npu_pool.get_num_free_blocks() == 50
    m.free(r)
    assert m.is_free(), "every group's blocks back, nulls skipped"

    # Admission: the full group needs all 107 blocks of 1700 tokens, the sliding
    # group only its cap of 7 -- 114 fit in 200, the uncapped 214 would not.
    m = new_hybrid(npu_blocks=200)
    assert m.can_fit_full_sequence(Req(list(range(1700))))

    # Prefix hit: 9 full blocks cached, the window's last 4 sliding blocks
    # contiguous before it, so the hit is 144 tokens and sliding blocks 0-4
    # resume as nulls: 9 + 4 hit blocks touched, one new block per group.
    m = new_hybrid()
    a = Req(list(range(160)))
    assert m.allocate_slots(a, 160) is not None
    m.free(a)
    b = Req(list(range(160)))
    hits, hit_tokens, low = m.get_computed_blocks(b)
    assert (hit_tokens, low) == (144, 0), hit_tokens
    assert hits[0][:5] == [None] * 5 and None not in hits[0][5:] and len(hits[1]) == 9
    assert m.allocate_slots(b, 160 - hit_tokens, hits, hit_tokens) is not None
    sliding, full = m.req_to_blocks[b.id]
    assert sliding[:5] == [None] * 5 and len(sliding) == 10 and len(full) == 10
    assert m.npu_pool.get_num_free_blocks() == 64 - 10 - 5
    m.free(b)
    assert m.is_free()

    # The window decides: evict the sliding group's blocks 8 and 9 (the free
    # list holds 44 unused blocks, then a's sliding blocks tail first), and the
    # full group's 9-block hit is cut to the 8 the window still covers.
    m = new_hybrid()
    a = Req(list(range(160)))
    assert m.allocate_slots(a, 160) is not None
    m.free(a)
    assert m.allocate_slots(Req(list(range(1000, 1000 + 368))), 368) is not None
    hits, hit_tokens, _ = m.get_computed_blocks(Req(list(range(160))))
    assert hit_tokens == 128 and len(hits[1]) == 8, hit_tokens

    print("kv_cache_manager self-test: all checks passed")


if __name__ == "__main__":
    _selftest()
