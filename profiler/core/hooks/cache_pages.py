"""Physical page allocation shared by synthetic requests and KV preparation."""


def allocate_counts(counts_by_group, num_blocks):
    """Group-major contiguous allocations from one physical pool, reserving 0.

    Return request-major tuple-of-group block IDs, matching NewRequestData.
    Counts include every group's actual physical page need, not a token proxy.
    """
    if type(num_blocks) is not int or num_blocks < 2 or not counts_by_group:
        raise ValueError('A shared cache pool with a reserved null block is required')
    n_requests = len(counts_by_group[0])
    if not n_requests or any(len(row) != n_requests for row in counts_by_group):
        raise ValueError('Inconsistent group/request page counts')
    if any(type(n) is not int or n < 1 for row in counts_by_group for n in row):
        raise ValueError('Positive integer page counts required')
    required = sum(sum(row) for row in counts_by_group)
    if required + 1 > num_blocks:
        raise ValueError(f'Shared cache capacity exceeded: {required} assigned + 1 null > {num_blocks}')
    result = [[] for _ in range(n_requests)]
    cursor = 1
    for row in counts_by_group:
        for request, count in enumerate(row):
            result[request].append(list(range(cursor, cursor + count)))
            cursor += count
    return [tuple(groups) for groups in result]


def _group_pages(requests, runner):
    """``[group][request] = (skipped, pages)``: leading null blocks, then physical pages.

    The one place that turns request lengths into physical pages, from the installed generic cache specs (no
    model-family or version branch). ``allocate_shot_blocks`` allocates from it and ``pool_pages_required``
    sizes the pool with it, so a pool sized for a shot is a pool that shot can be allocated from.

    A group vLLM manages with ``SlidingWindowManager`` holds only the window: before a step it frees every
    block wholly below ``get_num_skipped_tokens(history)`` and points its block-table entry at the null
    block (``remove_skipped_blocks`` from ``allocate_slots``), so those leading blocks take no page. Every
    other group takes a page per block of history plus new tokens.
    """
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.kv_cache_interface import MambaSpec, UniformTypeKVCacheSpecs
    from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
    cache = runner.kv_cache_config
    counts = []
    for group in cache.kv_cache_groups:
        group_spec = group.kv_cache_spec
        specs = (list(group_spec.kv_cache_specs.values())
                 if isinstance(group_spec, UniformTypeKVCacheSpecs) else [group_spec])
        per_request = []
        for new_tokens, history in requests:
            if (type(new_tokens) is not int or type(history) is not int
                    or new_tokens < 1 or history < 0):
                raise ValueError('Invalid synthetic request geometry')
            needs = []
            for spec in specs:
                size = int(spec.block_size)
                if size < 1:
                    raise ValueError('Invalid group cache block size')
                count = (new_tokens + history + size - 1) // size
                skipped = 0
                if isinstance(spec, MambaSpec):
                    mode = runner.vllm_config.cache_config.mamba_cache_mode
                    extra = int(spec.num_speculative_blocks)
                    if extra < 0:
                        raise ValueError('Invalid speculative state count')
                    if mode == 'none':
                        count = 1 + extra
                    elif mode == 'all':
                        count += extra
                    else:
                        # align needs sparse/null historical entries and checkpoint
                        # placement. Prefix-disabled profiler boots use none.
                        raise ValueError(f'Unsupported synthetic Mamba state cache mode: {mode}')
                elif KVCacheSpecRegistry.get_manager_class(spec, group.role) is SlidingWindowManager:
                    # SlidingWindowManager.get_num_skipped_tokens, whole blocks only.
                    retained = int(spec.sliding_window) - 1 + int(spec.extra_retained_tokens)
                    skipped = max(0, history - retained) // size
                needs.append((skipped, count - skipped))
            # One block table per group: its layers must agree on what is null.
            if len({skipped for skipped, _ in needs}) != 1:
                raise ValueError('A cache group mixes sliding windows')
            per_request.append((needs[0][0], max(pages for _, pages in needs)))
        counts.append(per_request)
    return counts


def group_page_counts(requests, runner):
    """Physical pages each request takes in each cache group: ``[group][request]``."""
    return [[pages for _, pages in row] for row in _group_pages(requests, runner)]


def pool_pages_required(requests, runner):
    """Blocks the shared pool needs to hold these requests at once, with the reserved null block."""
    return 1 + sum(sum(row) for row in group_page_counts(requests, runner))


def allocate_shot_blocks(shot, runner):
    """Request-major block IDs: each group's leading null blocks (0), then its own pages."""
    layout = _group_pages(shot.requests, runner)
    allocations = allocate_counts([[pages for _, pages in row] for row in layout],
                                  int(runner.kv_cache_config.num_blocks))
    return [tuple([0] * layout[group][request][0] + list(pages)
                  for group, pages in enumerate(groups))
            for request, groups in enumerate(allocations)]


def _sliding_window_group(group):
    """Whether vLLM manages this group with ``SlidingWindowManager`` (see ``_group_pages``)."""
    from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
    from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry
    spec = group.kv_cache_spec
    specs = (list(spec.kv_cache_specs.values())
             if isinstance(spec, UniformTypeKVCacheSpecs) else [spec])
    return all(KVCacheSpecRegistry.get_manager_class(value, group.role) is SlidingWindowManager
               for value in specs)


def assigned_group_spans(requests, groups, num_blocks):
    """Validate disjoint group spans, IDs in range, and the actual total budget.

    A sliding-window group's requests may start with null blocks (0), the
    blocks below the window that ``allocate_shot_blocks`` gives no page; they
    are not part of the span, and no other group may have them.
    """
    spans, seen = [], set()
    for index, group in enumerate(groups):
        sliding = _sliding_window_group(group)
        pages = []
        for request in requests:
            ids = list(request.block_ids[index])
            nulls = next((at for at, page in enumerate(ids) if page != 0), len(ids)) if sliding else 0
            pages.extend(ids[nulls:])
        if any(type(page) is not int for page in pages):
            raise ValueError('Physical cache IDs must be integers')
        if (not pages or pages[0] < 1 or pages[-1] >= num_blocks
                or pages != list(range(pages[0], pages[0] + len(pages)))):
            raise ValueError('Assigned cache pages must form a non-null in-range group span')
        if seen.intersection(pages):
            raise ValueError('Synthetic cache groups alias physical pages')
        seen.update(pages)
        spans.append((pages[0], len(pages)))
    if len(seen) + 1 > num_blocks:
        raise ValueError('Assigned shared-pool pages exceed capacity')
    return spans


def select_pages(cache, axis, first_block, count, num_blocks):
    """Select the actual physical span, including backend-subdivided blocks.

    The caller obtains axis from the existing backend/logical-layout resolver.
    For recurrent state, axis=0 and cache.shape[0]=num_blocks.
    """
    if (type(first_block) is not int or type(count) is not int or
            first_block < 1 or count < 1 or first_block + count > num_blocks):
        raise ValueError('Invalid physical page span')
    if cache.shape[axis] % num_blocks:
        raise ValueError('Backend block count is not a multiple of manager blocks')
    factor = cache.shape[axis] // num_blocks
    if factor < 1:
        raise ValueError('No physical cache blocks')
    return cache.narrow(axis, first_block * factor, count * factor)
