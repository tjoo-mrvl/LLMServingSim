import os
import math
from dataclasses import dataclass
from functools import lru_cache
from .utils import (
    get_architecture, get_config, get_layer_stack, get_source_config,
    is_moe as _is_moe, num_experts as _num_experts, num_mtp_layers,
)
from profiler.core.moe_deployment import sequence_parallel_moe
from profiler.core.stack import LayerSpec
from .block_pool import Device, BlockPool, PrefixCacheStats
from .kv_cache_manager import (
    HybridKVCacheManager, KVCacheGroup, TieredKVCacheManager, request_block_hashes,
)
from .logger import get_logger

GB_TO_BYTE = 1024 * 1024 * 1024
MB_TO_BYTE = 1024 * 1024
KB_TO_BYTE = 1024

# LMCache's default chunk size. A host offload tier stores whole chunks of this
# many tokens, which must be a multiple of the NPU block size -- the tier keys on
# every (chunk // block_size)-th hash of the same chain. vLLM's own
# OffloadingConnector defaults to a factor of 1; 256 is kept because it matches
# LMCache and preserves the shared pool's existing granularity.
LOWER_TIER_CHUNK_TOKENS = 256


def tensor_nbytes(shape, dtype):
    """Logical tensor bytes from explicit metadata, not allocator capacity."""
    widths = {'bfloat16': 2, 'float16': 2, 'float32': 4, 'float64': 8,
              'int8': 1, 'uint8': 1, 'int16': 2, 'int32': 4, 'int64': 8,
              'float8_e4m3fn': 1, 'float8_e5m2': 1, 'float8_e8m0fnu': 1}
    dtype = str(dtype).removeprefix('torch.')
    if dtype not in widths or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError('Unsupported tensor shape or dtype')
    return math.prod(shape) * widths[dtype]


def packed_expert_shapes(experts, hidden, intermediate, *, weight_pack,
                         scale_group_size, scales_per_element):
    """Pack a gated expert's logical dimensions with an explicit storage rule.

    This is arithmetic only. The selected native quantization method must supply
    the packing rule and actual padded dimensions; these shapes do not select
    or certify a backend. Scale element dtype is supplied separately to sizing.
    """
    values = (experts, hidden, intermediate, weight_pack, scale_group_size, scales_per_element)
    if any(type(n) is not int or n <= 0 for n in values):
        raise ValueError('Expert dimensions and packing factors must be positive integers')
    scale_pack = scale_group_size * scales_per_element
    if any(n % divisor for n in (hidden, intermediate) for divisor in (weight_pack, scale_pack)):
        raise ValueError('Expert dimensions do not divide the selected packing layout')
    return dict(w13=(experts, 2 * intermediate, hidden // weight_pack),
                w2=(experts, hidden, intermediate // weight_pack),
                s13=(experts, 2 * intermediate, hidden // scale_pack),
                s2=(experts, hidden, intermediate // scale_pack))


def kimi_component_geometry(config, tp, *, projection_alignment, vocab_rows):
    """Config-derived, non-EP/non-SP/PP1 native Kimi component geometry.

    vLLM 0.31 kimi_k3/nvidia/kda.py:531-601,646-724; mla.py:196-299;
    model.py:589-668,957-986,1169-1181. Alignment and padded vocabulary rows
    must come from the selected runtime. Dtypes, expert packing, buffer
    presence, cache layout and aliasing remain independent runtime facts.
    No checkpoint dimensions or supported hardware list are encoded here.
    """
    from profiler.core.stack import resolve_stack
    if config.get('model_type') not in ('kimi_k3', 'kimi_linear'):
        raise ValueError('Native Kimi geometry requires its family source rule')
    text = config.get('text_config', config)
    resolve_stack(config)

    def positive(value, name):
        if type(value) is not int or value <= 0:
            raise ValueError(name + ' must be a positive integer')
        return value

    def field(name, mapping=text):
        return positive(mapping.get(name), name)

    def shard(value, name):
        if value % tp:
            raise ValueError(name + ' must divide TP exactly')
        return value // tp

    positive(tp, 'tp')
    positive(projection_alignment, 'projection_alignment')
    positive(vocab_rows, 'vocab_rows')
    h, vocab = field('hidden_size'), field('vocab_size')
    if vocab_rows * tp < vocab:
        raise ValueError('Rank-local vocabulary rows cannot cover the vocabulary')
    linear = text.get('linear_attn_config')
    if not isinstance(linear, dict) or linear.get('use_full_rank_gate') is not True:
        raise ValueError('Kimi KDA geometry requires its full-rank gate configuration')
    d, heads, conv = (field(key, linear) for key in ('head_dim', 'num_heads', 'short_conv_kernel_size'))
    n = shard(heads, 'KDA heads')
    p = n * d
    raw_input_width = 4 * p + d + n
    in_width = raw_input_width + (-raw_input_width % projection_alignment)
    an = shard(field('num_attention_heads'), 'MLA heads')
    q, latent = field('q_lora_rank'), field('kv_lora_rank')
    key, rope, value = (field(key) for key in ('qk_nope_head_dim', 'qk_rope_head_dim', 'v_head_dim'))
    if text.get('mla_use_nope') is not True or text.get('mla_use_output_gate') is not True:
        raise ValueError('This component boundary requires NoPE q-LoRA MLA with an output gate')
    dense = shard(field('intermediate_size'), 'dense intermediate size')
    experts, moe_i = field('num_experts'), field('moe_intermediate_size')
    minimum = positive(text.get('min_moe_intermediate_per_partition', 256),
                       'min_moe_intermediate_per_partition')
    # Native model.py:589-598 pads a too-small TP shard before FusedMoE.
    padded_i = max(moe_i, minimum * tp) if tp > 1 else moe_i
    local_i = shard(padded_i, 'expert intermediate size')
    shared = text.get('num_shared_experts')
    if type(shared) is not int or shared < 0:
        raise ValueError('num_shared_experts must be a nonnegative integer')
    shared_i = shard(moe_i * shared, 'shared expert intermediate size')
    routed = field('routed_expert_hidden_size')
    if text.get('latent_moe_use_norm') is not True:
        raise ValueError('This latent-MoE boundary requires its routed normalization')
    width = field('attn_res_block_size')
    depth = field('num_hidden_layers')
    shapes = dict(
        embedding=dict(weight=(vocab_rows, h)), head=dict(weight=(vocab_rows, h)),
        final_norm_and_residual=dict(norm=(h,), res_norm=(h,), res_proj=(1, h)),
        residual=dict(input_norm=(h,), post_norm=(h,), attn_res_norm=(h,),
                      mlp_res_norm=(h,), attn_res_proj=(1, h), mlp_res_proj=(1, h)),
        linear_attention=dict(in_proj=(in_width, h), f_b_proj=(p, d),
            conv=(3 * p, 1, conv), dt_bias=(p,), A_log=(n,), norm=(d,), o_proj=(h, p)),
        full_attention=dict(in_proj=(q + latent + rope + an * value, h),
            q_b_proj=(an * (key + rope), q), kv_b_proj=(an * (key + value), latent),
            q_norm=(q,), kv_norm=(latent,), o_proj=(h, an * value)),
        dense=dict(gate_up=(2 * dense, h), down=(h, dense)),
        moe=dict(router=(experts, h), router_bias=(experts,),
            shared_gate_up=(2 * shared_i, h), shared_down=(h, shared_i),
            routed_down=(routed, h), routed_up=(h, routed), routed_norm=(routed,)))
    return dict(hidden=h, vocab=vocab, depth=depth, tp=tp, shapes=shapes,
        kda_heads=n, kda_head_dim=d, kda_projection=p, kda_input_width=in_width,
        kda_input_padding=in_width - raw_input_width,
        kda_decode_buffers=dict(conv=(3, conv, p), norm=(d,)),
        kda_state_shapes=((conv - 1, 3 * p), (n, d, d)),
        mla_heads=an, mla_output_width=an * value, mla_cache_head_size=latent + rope,
        mla_absorbed_shapes=((an, key, latent), (an, latent, value)),
        expert_logical_shapes=dict(w13=(experts, 2 * local_i, routed),
                                   w2=(experts, routed, local_i)),
        moe_padded_intermediate=padded_i, attn_res_capacity=(depth + width - 1) // width)


def kimi_parameter_components(geometry, *, linear_dtype, norm_dtype, expert_tensors):
    """Parameter storage per component for the admitted unquantized-linears path.

    ``expert_tensors`` maps unique expert payload/scale names to (shape, dtype)
    from the native postload layout. Aliased MLA decode views and KDA derived
    buffers are excluded; callers account for actual independent copies apart.
    These are parameters, not activation peaks, traffic or cache-pool capacity.
    """
    if str(linear_dtype).removeprefix('torch.') not in ('float16', 'bfloat16', 'float32'):
        raise ValueError('Quantized ordinary linears require their recorded storage layout')
    if set(expert_tensors) != {'w13', 'w2', 's13', 's2'}:
        raise ValueError('Expected unique native expert payload and scale tensors')
    result = {}
    for component, tensors in geometry['shapes'].items():
        size = 0
        for name, shape in tensors.items():
            dtype = ('torch.float32' if name in ('conv', 'dt_bias', 'A_log', 'router_bias')
                     else norm_dtype if 'norm' in name else linear_dtype)
            size += tensor_nbytes(shape, dtype)
        result[component] = size
    result['moe'] += sum(tensor_nbytes(shape, dtype) for shape, dtype in expert_tensors.values())
    return result


class MemoryModel():
    """Per-instance memory accounting, over one block pool per tier.

    Static sizing math (weights, per-layer tensor shapes, KV bytes per token)
    stays here because ``trace_generator`` and ``__main__`` import it. Everything
    about *which* blocks exist and *where* they live belongs to
    :class:`TieredKVCacheManager`, so there is exactly one ledger per tier and
    an allocation that cannot be satisfied says so in the call that asks.
    """

    def __init__(self, model, instance_id, node_id, num_npus, tp_size, npu_mem, cpu_mem, block_size, fp, enable_prefix_caching, enable_prefix_sharing, prefix_pool, prefix_storage, cxl_mem=0, ep_size=1, pp_size=1, kv_cache_dtype='auto', npu_memory_utilization=1.0, num_speculative_tokens=0, max_in_flight_tokens=0):
        self.model = model
        self.node_id = node_id
        self.instance_id = instance_id
        self.num_npus = num_npus
        self.tp_size = tp_size
        self.pp_size = pp_size
        self.ep_size = ep_size
        self.npu_mem = npu_mem * GB_TO_BYTE # GB -> Byte
        self.cpu_mem = cpu_mem * GB_TO_BYTE # GB -> Byte
        self.cxl_mem = cxl_mem * GB_TO_BYTE
        self.block_size = block_size
        self.fp = fp // 8 # bit -> byte of floating point
        self.enable_prefix_caching = enable_prefix_caching
        self.enable_prefix_sharing = enable_prefix_sharing
        self.prefix_storage = prefix_storage
        self.npu_memory_utilization = npu_memory_utilization
        self.num_speculative_tokens = int(num_speculative_tokens or 0)

        self.config = get_config(model)
        self.kv_fp = kv_element_bytes(self.config, self.fp, kv_cache_dtype)  # KV cache bytes per element
        self.n_embd = self.config['hidden_size']
        self.n_layer = self.config['num_hidden_layers']
        self.n_head = self.config['num_attention_heads']
        self.head_dim = self.config.get('head_dim', self.n_embd // self.n_head)
        self.kv_head = self.config.get("num_key_value_heads", self.n_head)  # fallback to n_head if not defined
        self.q_dim = self.n_head * self.head_dim       # total Q projection output dim
        self.kv_dim = self.kv_head * self.head_dim     # total KV projection output dim
        self.vocab_size = self.config['vocab_size']
        self.is_moe = _is_moe(self.config)

        self.logger = get_logger(self.__class__, node_id=node_id, instance_id=instance_id)

        # Filled on first get_kv(); the layer walk is per model, not per call.
        self._kv_bytes_per_token_per_rank = None
        self._kv_parts = None

        self.weight = self.get_weight() # assume weight is loaded
        if self.weight > self.npu_mem:
            raise RuntimeError(f"[MemoryModel] [node={self.node_id},inst={self.instance_id}]: Model size {self.weight*self.num_npus//GB_TO_BYTE}GB exceeds total NPU memory {self.npu_mem*self.num_npus//GB_TO_BYTE}GB")

        # Non-KV bytes the instance holds outside the pools: model weights, plus
        # anything --enable-local-offloading or the PIM model loads explicitly.
        self._npu_reserved = self.weight
        self._cpu_reserved = 0

        self._bytes_per_token = self.get_kv(1)              # per rank
        self._npu_bytes_per_block = self._bytes_per_token * block_size
        # A model with sliding-window layers keeps vLLM's KV cache groups in one
        # shared pool, and vLLM's block is the largest group's pages
        # (``_get_kv_cache_bytes_per_block``): its layers' bytes for
        # ``block_size`` tokens on this rank, not the whole model's.
        self.kv_cache_groups = kv_cache_groups(model)
        if self.kv_cache_groups is not None:
            require_hybrid_kv_support(model, pp_size=pp_size, prefix_storage=prefix_storage,
                                      num_speculative_tokens=self.num_speculative_tokens)
            # Bytes per token per layer on this rank, split as ``get_kv`` does
            # (PP is refused, so every NPU is a TP rank).
            per_layer = []
            for spec in get_layer_stack(model):
                sharded, replicated = kv_bytes_per_token_per_layer(model, self.kv_fp, spec)
                per_layer.append(sharded // self.num_npus + replicated)
            self._npu_bytes_per_block = block_size * max(
                sum(per_layer[i] for i in group.layers) for group in self.kv_cache_groups)
        # One host (CPU/CXL) copy of the instance's cache, as vLLM's
        # offloading stores it.
        self._cluster_bytes_per_token = host_copy_bytes_per_token(
            self.model, self._kv_parts, self.tp_size, self.pp_size)

        # vLLM: requested = total_gpu_memory * gpu_memory_utilization, then
        # subtract the non-KV memory (weights, and the activation peak plus CUDA
        # context, which the simulator cannot profile and does not model -- so
        # this capacity is an upper bound on vLLM's at the same utilization).
        requested = int(self.npu_mem * self.npu_memory_utilization)
        kv_bytes = requested - self.weight
        if kv_bytes < self._npu_bytes_per_block:
            raise RuntimeError(
                f"[MemoryModel] [node={self.node_id},inst={self.instance_id}]: "
                f"npu_memory_utilization={self.npu_memory_utilization} leaves "
                f"{kv_bytes / MB_TO_BYTE:.2f}MB for the KV cache "
                f"({requested / MB_TO_BYTE:.2f}MB requested of "
                f"{self.npu_mem / MB_TO_BYTE:.2f}MB, minus "
                f"{self.weight / MB_TO_BYTE:.2f}MB of weights), which is less "
                f"than one {block_size}-token block "
                f"({self._npu_bytes_per_block / MB_TO_BYTE:.2f}MB)"
            )
        npu_blocks = kv_bytes // self._npu_bytes_per_block

        self.npu_pool = BlockPool(
            Device.NPU, int(npu_blocks), block_size, self._npu_bytes_per_block,
            enable_caching=enable_prefix_caching,
            node_id=node_id, instance_id=instance_id,
        )
        self.logger.info(
            "NPU: KV cache %d blocks (%d tokens, %.2fMB) at utilization %.2f",
            self.npu_pool.num_blocks,
            self.npu_pool.num_blocks * block_size,
            self.npu_pool.num_blocks * self._npu_bytes_per_block / MB_TO_BYTE,
            self.npu_memory_utilization,
        )

        # Victim tiers, in lookup order. Present only with --prefix-storage:
        # without it there is no host KV tier, exactly as in plain vLLM, so a
        # preempted request recovers whatever is still resident on the NPU and
        # recomputes the rest.
        self.lower_pools = []
        self.storage_pool = None
        if enable_prefix_caching and prefix_storage is not None:
            self.storage_pool = self._build_storage_pool(prefix_pool, prefix_storage)
            self.lower_pools.append(self.storage_pool)

        if self.kv_cache_groups is not None:
            # vLLM's default max_model_len is the config's, which caps the
            # sliding-window admission reservation.
            self.kv = HybridKVCacheManager(
                block_size, self.npu_pool, self.kv_cache_groups, max_in_flight_tokens,
                self.config['max_position_embeddings'], enable_caching=enable_prefix_caching,
            )
            self.logger.info(
                "NPU: %d KV cache groups of %s layers share the pool (sliding window %d)",
                len(self.kv_cache_groups),
                "/".join(str(len(g.layers)) for g in self.kv_cache_groups), self.kv.window)
        else:
            self.kv = TieredKVCacheManager(
                block_size, self.npu_pool, self.lower_pools,
                enable_caching=enable_prefix_caching,
                state_blocks_per_request=self._state_blocks_per_request(),
            )

    def _state_blocks_per_request(self):
        """Pool blocks one request holds for its per-sequence layer state.

        0 for every model whose layers all cache per token, which is every
        family here except the gated-DeltaNet hybrids. For those the state does
        not grow with the sequence but is held for its whole life, so it bounds
        **concurrency** the way a KV cache bounds context.

        Counted in **pages**, not in bytes, because that is what vLLM
        allocates. It picks the attention block size so that one attention page
        is the smallest aligned multiple that covers one mamba page
        (``platforms/interface.py``: ``attn_block_size = alignment *
        cdiv(mamba_page_size, alignment * attn_page_size_1_token)``), then sets
        ``mamba_page_size_padded = attn_page_size`` -- so a layer's whole state
        occupies exactly one page and the padding is really allocated. On
        Qwen3.8-27B the mamba page is 3,207,168 bytes against an attention page
        of 3,211,264 at ``block_size 784``, which is how 784 gets chosen.

        How many pages per layer is ``MambaSpec.max_memory_usage_bytes``:

        ============  =====================  ===================================
        cache mode    pages per mamba layer  when
        ============  =====================  ===================================
        ``none``      ``1 + N``              prefix caching off
        ``align``     ``2 + N``              prefix caching on -- **the default**
        ``all``       ``cdiv(max_len, bs)``  opt-in, not modelled
        ============  =====================  ===================================

        ``align`` holds two because one page carries the state being written
        this step and the other the last checkpoint committed at a block
        boundary, which is what a later prefix hit resumes from. ``N`` is
        ``num_speculative_tokens`` (``MambaSpec.num_speculative_blocks``), one
        extra page per draft token.

        Charging one page per layer -- the ``none`` figure -- understated a
        prefix-caching run by exactly 2x.
        """
        stack = get_layer_stack(self.model)
        if not stack:
            return 0
        mamba_layers = sum(
            1 for spec in stack
            if state_bytes_per_sequence(
                self.config, self.fp, spec, self.num_speculative_tokens)
        )
        if not mamba_layers:
            return 0
        if self._npu_bytes_per_block <= 0:
            raise RuntimeError(
                f"[MemoryModel] {self.model} has per-sequence layer state but "
                f"no per-token KV at all, so there is no block size to charge "
                f"the state against. A model with only linear-attention layers "
                f"needs its own pool unit."
            )
        # One pool block is one block-worth of KV for **every** layer this rank
        # holds, so it is that many attention pages -- and a mamba page is one
        # of them.
        attn_layers = len(stack) - mamba_layers
        pages_per_block = max(attn_layers, 1)
        pages_per_layer = (2 if self.enable_prefix_caching else 1) \
            + self.num_speculative_tokens
        pages = mamba_layers * pages_per_layer
        blocks = -(-pages // (pages_per_block * max(self.pp_size, 1)))
        self.logger.info(
            "NPU: %d mamba layer(s) x %d page(s) = %d page(s) per request "
            "(%s mode) -> %d block(s)",
            mamba_layers, pages_per_layer, pages,
            "align" if self.enable_prefix_caching else "none", blocks,
        )
        return blocks

    def _build_storage_pool(self, prefix_pool, prefix_storage):
        """The second-tier pool: shared across instances, or private.

        Its blocks hold ``LOWER_TIER_CHUNK_TOKENS`` tokens and are sized as one
        host copy of the instance (``host_copy_bytes_per_token``): every rank's
        shard, and a replicated cache once per rank that writes it.
        """
        if self.enable_prefix_sharing and prefix_pool is not None:
            if prefix_pool.block_size % self.block_size != 0:
                raise RuntimeError(
                    f"[MemoryModel] [node={self.node_id},inst={self.instance_id}]: "
                    f"shared prefix pool block_size {prefix_pool.block_size} is not "
                    f"a multiple of this instance's block_size {self.block_size}"
                )
            expected = self._cluster_bytes_per_token * prefix_pool.block_size
            if prefix_pool.bytes_per_block != expected:
                raise RuntimeError(
                    f"[MemoryModel] [node={self.node_id},inst={self.instance_id}]: "
                    f"shared prefix pool bytes_per_block {prefix_pool.bytes_per_block} "
                    f"disagrees with this instance's {expected} — instances sharing a "
                    f"pool must share model, dtype and kv_cache_dtype"
                )
            return prefix_pool

        if prefix_storage == Device.CPU:
            capacity = self.cpu_mem
        elif prefix_storage == Device.CXL:
            capacity = self.cxl_mem
        else:
            raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}]: Device {prefix_storage} is currently not supported as a second tier prefix cache storage")
        return build_prefix_pool(prefix_storage, capacity, self.block_size,
                                 self._cluster_bytes_per_token,
                                 node_id=self.node_id, instance_id=self.instance_id)

    def get_weight(self):
        """Per-GPU model weight in bytes.

        Walks the architecture yaml's blocks and the checkpoint's own per-layer
        composition, so a heterogeneous stack is weighed layer by layer: on
        DeepSeek-V3.2 the first three layers carry a dense MLP and the other 58
        carry 256 experts, and on Qwen3.8 gated-DeltaNet layers weigh nothing
        like the full-attention ones. It used to sum a hardcoded
        ``layernorm + qkv_proj + o_proj + layernorm + mlp``, which is right for
        exactly the families whose blocks look like Llama's and silently wrong
        for the rest -- and unrunnable for MLA, whose blocks have no
        ``qkv_proj`` at all.

        Conservative upper bound across PP ranks: assumes a single rank
        holds embedding + final_layernorm + lm_head along with its share
        of transformer blocks (n_layer // pp_size). In real PP these
        non-block weights live on the first/last rank only, so middle
        ranks are lighter — but using the heaviest-rank value here keeps
        the `weight > npu_mem` check safe.
        """
        pp = max(self.pp_size, 1)
        arch = get_architecture(self.model)
        shared = arch.get("shared") or {}

        weight = sum(
            self._layer_weight(name)
            for name in (shared.get("prologue") or []) + (shared.get("head") or [])
        )

        # One built weight per distinct block shape, then the **heaviest**
        # contiguous run of this rank's layers. Taking the first
        # ``n_layer // pp`` would understate a heterogeneous stack: DeepSeek's
        # first three layers are the cheap dense ones, so on pp=2 the first
        # window is the light half and the check this feeds would pass a
        # configuration that does not fit.
        stack = get_layer_stack(self.model)
        per_shape: dict = {}
        for spec in set(stack):
            per_shape[spec] = sum(
                self._layer_weight(name)
                for name in self._block_layer_names(arch, spec)
            )
        per_layer = [per_shape[spec] for spec in stack]
        per_stage = -(-len(per_layer) // pp)  # ceil, the fullest stage
        weight += max(
            sum(per_layer[i:i + per_stage])
            for i in range(0, max(1, len(per_layer) - per_stage + 1))
        )

        self.logger.info(
            "NPU: model weight %dMB loaded",
            weight * self.tp_size // MB_TO_BYTE,
        )
        return weight

    @staticmethod
    def _block_layer_names(arch, spec):
        """Every canonical layer one decoder layer of shape ``spec`` emits."""
        blocks = arch.get("blocks") or {}
        group = None
        if spec.sparse:
            group = (blocks.get("sparse_attn") or {}).get(spec.attn)
        if group is None:
            group = (blocks.get("attn") or {}).get(spec.attn)
        if group is None:
            raise KeyError(
                f"Architecture for {arch.get('model_types') or 'this model'} "
                f"declares no 'blocks.attn.{spec.attn}'."
            )
        return (list(group.get("pre_attn") or [])
                + list(group.get("post_attn") or [])
                + list((blocks.get("mlp") or {}).get(spec.mlp) or []))

    def _layer_weight(self, name):
        """One canonical layer's per-rank parameter bytes.

        ``moe`` shards by EP, everything else by TP — the same split
        ``calculate_sizes`` documents.
        """
        parallel = self.ep_size if name == "moe" else self.tp_size
        # Expert parallelism off (ep 1 under tp > 1): vLLM shards every expert's
        # intermediate width over TP instead of distributing whole experts.
        moe_tp = self.tp_size if name == "moe" and self.ep_size == 1 else 1
        # The shared expert is TP-sharded whatever the expert parallelism,
        # except under sequence-parallel MoE, where vLLM replicates it.
        shared_tp = 1 if self._sequence_parallel_moe() else self.tp_size
        _, weight, _ = calculate_sizes(
            self.model, name, 1, kv_len=1, parallel=parallel, fp=self.fp,
            moe_tp=moe_tp, shared_tp=shared_tp,
        )
        return weight

    def _sequence_parallel_moe(self):
        """vLLM's sequence-parallel MoE, by ``moe_deployment
        .sequence_parallel_moe``, the rule the native tables and the profiler
        apply too: TP > 1 inside a DP > 1 group whose catalog says the
        family's model code uses it, and an unaudited catalog at that
        deployment raises. ``ep_size`` is the whole group's EP degree, TP
        times DP."""
        dp = self.ep_size // self.tp_size if self.ep_size > self.tp_size else 1
        entries = (get_architecture(self.model).get("catalog") or {}).get("moe") or {}
        return any([sequence_parallel_moe((entry or {}).get("sequence_parallel"),
                                          self.tp_size, dp)
                    for entry in entries.values()])

    # -------------------- KV sizing math --------------------

    def get_kv(self, seq):
        """Per-rank KV cache bytes for ``seq`` tokens, summed over layers.

        Walks the checkpoint's own layer composition, because the per-layer
        answer differs by block: an MLA layer caches a replicated latent, a
        sparse one adds the indexer's own cache beside it, and a
        gated-DeltaNet layer caches nothing per token at all.

        Sharding differs with it. GQA splits K and V across ranks; MLA does
        not (``num_kv_heads = 1``), so its bytes are the same on every TP rank
        and must not be divided by TP. A pipeline stage still holds only its
        own layers: vLLM builds the others as ``PPMissingLayer``, so their
        caches live on other ranks.
        """
        if self._kv_bytes_per_token_per_rank is None:
            stack = get_layer_stack(self.model) or [None] * self.n_layer
            parts = [
                kv_bytes_per_token_per_layer(self.model, self.kv_fp, spec)
                for spec in stack
            ]
            drafter = self._drafter_kv_parts(stack)
            self._kv_parts = parts + drafter
            # Sharded caches divide across every NPU of the instance. A
            # replicated one is not divided by TP, but a rank holds only its
            # stage's layers: the fullest stage, ceil(n / pp) contiguous
            # layers, the heaviest such window -- the one ``get_weight``
            # charges. The drafter's layers are added to it, as the last
            # stage carries them.
            sharded = sum(a for a, _ in self._kv_parts)
            replicated = [b for _, b in parts]
            window = -(-len(replicated) // max(self.pp_size, 1))
            stage = max(
                sum(replicated[i:i + window])
                for i in range(0, len(replicated) - window + 1)
            )
            self._kv_bytes_per_token_per_rank = (
                sharded // self.num_npus + stage + sum(b for _, b in drafter)
            )
        return self._kv_bytes_per_token_per_rank * seq

    def _drafter_kv_parts(self, stack):
        """KV the model's own drafter layers cache, one entry per layer.

        An MTP module wraps a real decoder layer -- ``DeepseekV2DecoderLayer``,
        ``Glm4DecoderLayer``, ``MiniMaxM3DecoderLayer``, ``Qwen3_5DecoderLayer``
        are the four -- so it publishes a KV cache spec of its own and vLLM
        allocates for it. Ignoring that undercounts by
        ``num_mtp_layers / num_hidden_layers``: 1.6% on DeepSeek-V3.2's one
        module, 11.7% on MiniMax-M3's seven.

        The drafter's attention is **full attention** whatever the target's
        layer is -- Qwen3.5's MTP builds its block with
        ``layer_type="full_attention"`` explicitly, which is what stops a
        hybrid's drafter from carrying a recurrent state. Everything else about
        the block follows the target's last layer, which is the only layer
        whose composition the MTP module is documented to mirror.

        Empty unless speculative decoding is on: with no drafts to propose the
        module is never built.
        """
        if not self.num_speculative_tokens:
            return []
        mtp_layers = num_mtp_layers(self.config)
        if not mtp_layers or not stack:
            return []
        base = stack[-1]
        drafter = (
            LayerSpec(attn='full_attention', mlp=base.mlp, sparse=base.sparse)
            if base is not None else None
        )
        return [
            kv_bytes_per_token_per_layer(self.model, self.kv_fp, drafter)
        ] * mtp_layers

    def get_total_kv(self, req):
        """Bytes of KV a request's whole computed context occupies, per rank.

        Only used when handing a prefilled request to a decode instance, where
        the decode side allocates the full context in one go.
        """
        num_blocks = (req.num_computed_tokens + self.block_size - 1) // self.block_size
        return self.get_kv(num_blocks * self.block_size)

    def pd_kv_bytes(self, num_tokens):
        """KV bytes to ship to a paired decode instance for ``num_tokens``.

        Per rank, and K+V only -- deliberately *not* the ``qkv_proj`` output,
        which also carries Q and so overstated the P/D transfer by
        (q_dim + 2*kv_dim) / (2*kv_dim): 3x for Llama-3.1-8B, 1.5x for MHA,
        more at wider GQA ratios. It also honours ``kv_cache_dtype``, which the
        activation size did not.
        """
        return 2 * self.kv_dim * num_tokens * self.n_layer * self.kv_fp // self.tp_size

    def free_weight(self):
        if self._npu_reserved - self.weight < 0:
            raise RuntimeError(
                f"[MemoryModel] [node={self.node_id}, inst={self.instance_id}] NPU: tried to free model weight {self.weight / MB_TO_BYTE:.2f}MB "
                f"but only {self._npu_reserved / MB_TO_BYTE:.2f}MB is used."
            )
        self.logger.info(
            "NPU: used: %.2fMB remove: %.2fMB after: %.2fMB",
            self.npu_used / MB_TO_BYTE,
            self.weight / MB_TO_BYTE,
            (self.npu_used - self.weight) / MB_TO_BYTE,
        )
        self._npu_reserved -= self.weight

    # -------------------- byte-level view over the pools --------------------

    @property
    def npu_used(self):
        """Bytes held on the NPU: weights and other reservations, plus KV.

        A property, not a counter: there is nothing to keep in sync with the
        pool, which is the whole point. The previous two-ledger arrangement
        (npu_used alongside RadixCache.capacity/total_memory_usage) is what let
        PR #59's mismatch through.
        """
        return self._npu_reserved + self.npu_pool.used_bytes()

    @property
    def cpu_used(self):
        cpu = self._cpu_reserved
        if self.storage_pool is not None and self.storage_pool.tier == Device.CPU:
            cpu += self.storage_pool.used_bytes()
        return cpu

    def allocate(self, size, device):
        """Reserve non-KV bytes: weights, PIM buffers, local weight offloading.

        KV never comes through here -- it is allocated in blocks by the pool,
        which is the only thing that can report failure in the same call.
        """
        if size <= 0:
            return
        if device == Device.NPU:
            if self.npu_used + size > self.npu_mem:
                raise RuntimeError(
                    f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] NPU: "
                    f"tried to load {size / MB_TO_BYTE:.2f}MB but only "
                    f"{(self.npu_mem - self.npu_used) / MB_TO_BYTE:.2f}MB is available "
                    f"(KV cache holds {self.npu_pool.used_blocks} of "
                    f"{self.npu_pool.num_blocks} blocks)."
                )
            self._npu_reserved += size
        elif device == Device.CPU:
            if self.cpu_used + size > self.cpu_mem:
                raise RuntimeError(
                    f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] CPU: "
                    f"tried to load {size / MB_TO_BYTE:.2f}MB but only "
                    f"{(self.cpu_mem - self.cpu_used) / MB_TO_BYTE:.2f}MB is available."
                )
            self._cpu_reserved += size
        elif device == Device.CXL:
            self._cpu_reserved += size
        else:
            raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] Trying to allocate in unsupported device {device}")

    def free(self, size, device):
        if size <= 0:
            return
        if device == Device.NPU:
            if self._npu_reserved - size < 0:
                raise RuntimeError(
                    f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] NPU: tried to free {size / MB_TO_BYTE:.2f}MB but only {self._npu_reserved / MB_TO_BYTE:.2f}MB is reserved."
                )
            self._npu_reserved -= size
        elif device in (Device.CPU, Device.CXL):
            if self._cpu_reserved - size < 0:
                raise RuntimeError(
                    f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] CPU: tried to free {size / MB_TO_BYTE:.2f}MB but only {self._cpu_reserved / MB_TO_BYTE:.2f}MB is reserved."
                )
            self._cpu_reserved -= size
        else:
            raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] Trying to free in unsupported device {device}")

    def is_avail(self, size, device):
        if device == Device.NPU:
            return self.npu_mem - self.npu_used >= size
        elif device == Device.CPU:
            return self.cpu_mem - self.cpu_used >= size
        elif device == Device.CXL:
            return self.cxl_mem - self.cpu_used >= size
        raise RuntimeError(f"[MemoryModel] [node_id={self.node_id},inst={self.instance_id}] Trying to check available size of unsupported device {device}")

    # -------------------- prefix cache statistics --------------------

    def record_prefix_stats(self, req):
        """Count a request's prompt tokens and hits, once per tier.

        Replaces the bookkeeping that used to ride along inside
        ``RadixCache.cache_unfinished_req``.
        """
        if not self.enable_prefix_caching:
            return
        if not req._prefix_npu_stats_counted:
            self.npu_pool.stats.record(req.original_input, req.npu_cache_hit)
            req._prefix_npu_stats_counted = True
        if self.storage_pool is not None and not req._prefix_storage_stats_counted:
            self.storage_pool.stats.record(
                req.original_input, max(0, req.storage_cache_hit - req.npu_cache_hit))
            req._prefix_storage_stats_counted = True

    def return_prefix_info(self):
        if not self.enable_prefix_caching:
            return (0, 0, 0, 0)
        npu = self.npu_pool.stats.return_prefix_info()
        if self.storage_pool is None:
            return (npu, (0, 0))
        return (npu, self.storage_pool.stats.return_prefix_info())

    def format_prefix_info(self):
        if not self.enable_prefix_caching:
            return ""
        return self.npu_pool.stats.format_prefix_info()

    # -------------------- teardown --------------------

    def free_prefix_cache(self):
        """Drop every cached block at end of run, so is_free() can be exact."""
        if not self.enable_prefix_caching:
            return
        self.npu_pool.reset()
        if self.storage_pool is not None and not self.enable_prefix_sharing:
            self.storage_pool.reset()

    def is_free(self):
        leaked = []
        if self._npu_reserved != 0:
            leaked.append(f"NPU reserved {self._npu_reserved / MB_TO_BYTE:.2f}MB")
        if self._cpu_reserved != 0:
            leaked.append(f"CPU reserved {self._cpu_reserved / MB_TO_BYTE:.2f}MB")
        if not self.npu_pool.is_free():
            leaked.append(f"NPU pool {self.npu_pool.used_blocks}/{self.npu_pool.num_blocks} blocks")
        if leaked:
            self.logger.error("Memory leak detected: %s", ", ".join(leaked))
        return not leaked


def build_prefix_pool(tier, capacity_bytes, npu_block_size, cluster_bytes_per_token,
                      node_id=None, instance_id=None):
    """A victim-tier :class:`BlockPool` sized from a byte capacity.

    Also used by ``__main__`` to build pools shared across instances, before any
    ``MemoryModel`` exists. Chunk size is ``LOWER_TIER_CHUNK_TOKENS`` rounded up
    to a multiple of the NPU block size, so the tier can key on every Nth hash of
    the same chain. Bytes are full-cluster: a host copy holds every rank's shard.
    """
    chunk = max(npu_block_size,
                (LOWER_TIER_CHUNK_TOKENS // npu_block_size) * npu_block_size)
    bytes_per_block = cluster_bytes_per_token * chunk
    num_blocks = int(capacity_bytes // bytes_per_block)
    if num_blocks < 1:
        raise RuntimeError(
            f"[build_prefix_pool] {tier}: {capacity_bytes / GB_TO_BYTE:.2f}GB is not "
            f"enough for one {chunk}-token chunk "
            f"({bytes_per_block / MB_TO_BYTE:.2f}MB)"
        )
    return BlockPool(tier, num_blocks, chunk, bytes_per_block,
                     enable_caching=True, node_id=node_id, instance_id=instance_id)


# vLLM 0.31's MLA model types (``is_deepseek_mla`` in
# ``transformers_utils/model_arch_config_convertor.py``). vLLM decides MLA by
# this list, not by the fields alone: a checkpoint carrying ``kv_lora_rank``
# under another model type is served with ordinary attention.
_VLLM_MLA_MODEL_TYPES = frozenset((
    "axk1", "deepseek_v2", "deepseek_v3", "deepseek_v32", "deepseek_v4",
    "deepseek_v41", "dots3_note", "deepseek_mtp", "k3_dspark", "glm5_next",
    "glm5_next_text", "glm_moe_dsa", "glm4_moe_lite", "glm4_moe_lite_mtp",
    "kimi_k2", "kimi_linear", "longcat_flash", "longcat_flash_ngram",
    "pangu_ultra_moe", "pangu_ultra_moe_mtp", "bailing_hybrid",
    "bailing_hybrid_mtp", "bailing_hybrid_v3_mtp", "hy_v4", "hy_v4_mtp",
))


@lru_cache(maxsize=None)
def kv_cache_groups(model):
    """vLLM 0.33's KV cache groups for a model with sliding-window layers, or
    None for a model whose layers share one block table.

    A layer runs sliding-window attention when its ``layer_types`` value is
    ``sliding_attention`` and the config declares ``sliding_window`` (Beam,
    and the HF convention it follows). Both types publish one page size, so
    vLLM groups them with ``_get_kv_cache_groups_uniform_page_size``: one bucket
    per spec in layer order, a group size of the smallest bucket (the largest
    when it is under 1.5x the smallest), and ``layers[i::n]`` for each of a
    bucket's ``n = cdiv(len, size)`` groups. Beam's 9 full and 43 sliding
    layers give one full group of 9 and five sliding groups of 9, 9, 9, 8, 8.
    """
    stack = get_layer_stack(model)
    if not stack or not any(spec.attn == "sliding_attention" for spec in stack):
        return None
    config = get_config(model)
    window = config.get("sliding_window")
    if type(window) is not int or window < 1:
        raise ValueError(f"{model}: sliding_attention layers need a positive integer sliding_window")
    buckets = {}
    for index, spec in enumerate(stack):
        if spec.attn not in ("full_attention", "sliding_attention"):
            raise NotImplementedError(
                f"{model}: sliding-window KV groups cover full and sliding attention, "
                f"not {spec.attn!r}")
        if kv_cache_layout(model, spec) != "gqa":
            raise NotImplementedError(f"{model}: sliding-window KV groups need GQA layers")
        key = window if spec.attn == "sliding_attention" else None
        buckets.setdefault(key, []).append(index)
    sizes = [len(layers) for layers in buckets.values()]
    group_size = min(sizes)
    if max(sizes) < group_size * 1.5:
        group_size = max(sizes)
    groups = []
    for key, layers in buckets.items():
        n = -(-len(layers) // group_size)
        groups.extend(KVCacheGroup(key, tuple(layers[i::n])) for i in range(n))
    return tuple(groups)


def require_hybrid_kv_support(model, *, pp_size=1, pd_type=None, prefix_storage=None,
                              num_speculative_tokens=0, attention_offloading=False):
    """Refuse what the sliding-window KV manager does not model, at startup.

    Pipeline stages hold their own subsets of each group, P/D and prefix
    storage move windowed groups' blocks, speculative decoding retains extra
    tokens below the window (``extra_retained_tokens``), and attention
    offloading places the cache elsewhere. None of these is modelled for a
    model with sliding-window layers, so each is refused rather than
    approximated.
    """
    if kv_cache_groups(model) is None:
        return
    refused = [name for name, used in (
        ("pipeline parallelism", pp_size > 1),
        ("P/D disaggregation", pd_type is not None),
        ("--prefix-storage", prefix_storage is not None),
        ("speculative decoding", num_speculative_tokens > 0),
        ("attention offloading", attention_offloading)) if used]
    if refused:
        raise NotImplementedError(
            f"{model} has sliding-window layers; the hybrid KV manager does not model "
            + ", ".join(refused))


@lru_cache(maxsize=None)
def kv_cache_layout(model, spec=None):
    """The main KV cache one decoder layer of ``model`` publishes: ``"mla"``,
    ``"linear"`` (nothing per token) or ``"gqa"``.

    ``"mla"`` is vLLM 0.31's ``ModelConfig.use_mla``: the text tower's
    ``model_type`` is one of vLLM's MLA types and the model is causal; then a
    ``compress_ratios`` config (DeepSeek-V4) is MLA when it declares
    ``head_dim``, any other when it declares ``kv_lora_rank``. It is read off
    the source config's text tower, as vLLM reads ``hf_text_config``: the
    flattened config keeps the wrapper's type, and Kimi-K3's wrapper is
    ``kimi_k3`` while its text tower is ``kimi_linear``. The latent cache
    shape, the MLA layer shapes and vLLM's replicated offloading layout all
    follow this one answer.

    Where the rule and ``kv_lora_rank`` disagree, the simulator cannot size
    the cache, so it raises rather than guess. An MLA config without
    ``kv_lora_rank`` is DeepSeek-V4's compressed, windowed and indexer caches.
    A ``kv_lora_rank`` that vLLM does not serve as MLA -- an unlisted model
    type or a non-causal model -- is either an MLA family missing from
    ``_VLLM_MLA_MODEL_TYPES``, which the GQA formula would oversize 25x on
    DeepSeek-V3.2, or ordinary attention over the up-projected heads
    (vLLM's MiniCPM3: K and V per head at ``qk_nope_head_dim +
    qk_rope_head_dim``), whose head size the GQA formula does not read.

    MLA is checked before linear attention, as upstream has it, so a hybrid
    MLA stack's linear-attention layers (Kimi-K3's KDA) report the latent too.
    ``spec`` is the layer's :class:`LayerSpec`; ``None`` answers for a
    uniform stack.
    """
    source = get_source_config(model)
    text = source.get("text_config")
    if not (isinstance(text, dict) and text):
        text = source
    # A text tower declaring no model_type (MiniMax-M3's) falls back to the
    # wrapper's; neither is an MLA type.
    model_type = text.get("model_type", source.get("model_type"))
    mla = model_type in _VLLM_MLA_MODEL_TYPES and bool(text.get("is_causal", True))
    if mla:
        if "compress_ratios" in text:
            mla = text.get("head_dim") is not None
        else:
            mla = text.get("kv_lora_rank") is not None
    if mla and text.get("kv_lora_rank") is None:
        raise NotImplementedError(
            f"{model}: vLLM serves it with MLA, but its config has no kv_lora_rank "
            "(DeepSeek-V4's compressed caches), whose KV shapes are not modelled")
    if not mla and text.get("kv_lora_rank") is not None:
        raise NotImplementedError(
            f"{model}: its config has kv_lora_rank, but vLLM 0.31 would not serve "
            f"model_type {model_type!r} with MLA (not on its MLA list, or not causal). "
            "If vLLM lists the type, add it to _VLLM_MLA_MODEL_TYPES; otherwise its "
            "cache is per-head K and V, which the simulator does not size")
    if mla:
        return "mla"
    if spec is not None and spec.attn == "linear_attention":
        return "linear"
    return "gqa"


def kv_bytes_per_token_per_layer(model, kv_fp, spec=None):
    """KV bytes one token occupies in one decoder layer, as ``(sharded, replicated)``.

    Two numbers rather than one because a layer can hold both, and they divide
    differently: a cache with ``num_kv_heads > 1`` splits across TP ranks while
    one with ``num_kv_heads = 1`` is the same bytes on every rank. MiniMax-M3's
    sparse layers hold one of each.

    The shapes, all read off the ``get_kv_cache_spec`` each layer publishes:

    * **Grouped-query attention** — ``2 * kv_head * head_dim`` elements, K and
      V, sharded. What every family here had until now.
    * **MLA** (DeepSeek-V3.2, GLM-5) — one latent of
      ``kv_lora_rank + qk_rope_head_dim``, no separate V
      (``MLAAttentionSpec.head_size_v = 0``), ``num_kv_heads = 1``, so
      replicated. 1152 bytes/token/layer on DeepSeek-V3.2 in bf16 against
      28672 for the GQA formula read off the same config.
    * **DeepSeek's sparse indexer** — a second cache beside the latent:
      ``index_head_dim`` fp8 keys plus one fp32 scale per 128 elements, stored
      as uint8, so literal bytes independent of ``kv_fp``. Replicated.
    * **MiniMax-M3's block-sparse indexer** — a third shape again: key-only,
      one ``sparse_index_dim`` vector per token at the indexer's own dtype
      (bf16 by default, *not* the main cache's), replicated, and **beside** an
      ordinary GQA cache rather than instead of one. Its top-k caps what
      attention *reads*, not what is *stored*.
    * **Linear attention** (gated DeltaNet) — nothing per token; the state is
      fixed per sequence.

    Which shape a layer has is ``kv_cache_layout``'s answer.

    ``spec`` is the layer's :class:`LayerSpec`; ``None`` answers for a uniform
    stack.
    """
    config = get_config(model)
    layout = kv_cache_layout(model, spec)
    n_embd = config['hidden_size']
    n_head = config['num_attention_heads']
    head_dim = config.get('head_dim', n_embd // n_head)
    kv_head = config.get('num_key_value_heads', n_head)

    if layout == "mla":
        # MLA: one replicated latent, and no GQA cache at all.
        replicated = (config['kv_lora_rank'] + (config.get('qk_rope_head_dim') or 0)) * kv_fp
        idx_head_dim = config.get('index_head_dim') or 0
        sparse = True if spec is None else spec.sparse
        if sparse and idx_head_dim and 'index_topk' in config:
            # fp8 keys + one fp32 scale per 128-element block, as uint8. The
            # scales are whole fp32s regardless of the key dtype.
            idx_b = cache_dtype_bytes(config, kv_fp, kv_fp)["indexer"]
            replicated += idx_head_dim * idx_b + (idx_head_dim // 128) * 4
        return 0, replicated

    if layout == "linear":
        # Gated DeltaNet caches nothing per token: a fixed conv state plus a
        # fixed recurrent state **per sequence**, which is what makes its cost
        # independent of context length. See ``state_bytes_per_sequence``.
        return 0, 0

    sharded = 2 * kv_head * head_dim * kv_fp
    sparse_cfg = config.get('sparse_attention_config') or {}
    idx_dim = sparse_cfg.get('sparse_index_dim') or 0
    sparse = bool(sparse_cfg.get('use_sparse_attention')) if spec is None else spec.sparse
    if sparse and idx_dim:
        # Key-only side cache at the **indexer's own** dtype, which does not
        # follow --kv-cache-dtype: vLLM's M3 indexer asks for
        # ``resolve_indexer_kv_dtype("bf16")``, so an fp8 KV run leaves it bf16.
        return sharded, idx_dim * cache_dtype_bytes(config, kv_fp, kv_fp)["indexer"]
    return sharded, 0


_STATE_DTYPE_BYTES = {
    "float32": 4, "float": 4, "fp32": 4,
    "bfloat16": 2, "float16": 2, "half": 2, "bf16": 2, "fp16": 2,
    "float8_e4m3fn": 1, "fp8": 1, "int8": 1, "uint8": 1,
}


def _dtype_bytes(name, default):
    """Bytes per element for a dtype name, or ``default`` for auto/unknown."""
    if isinstance(name, str) and name.lower() not in ("auto", ""):
        return _STATE_DTYPE_BYTES.get(name.lower(), default)
    return default


def cache_dtype_bytes(config, fp, kv_fp):
    """Every cache dtype a model uses, in bytes per element.

    There is no single "the dtype" any more, and the five do not come from the
    same place. Reading one CLI value for all of them is how the recurrent
    state came out half size.

    ==================  =============================================
    cache               source (all five are the checkpoint's; none
                        is an input to this simulator)
    ==================  =============================================
    weight              ``quantization_config.quant_method``, then
                        ``torch_dtype`` / ``dtype``
    main KV             ``quantization_config.kv_cache_scheme`` or
                        ``kv_cache_quant_algo`` -> fp8, else the
                        weight dtype
    mamba conv state    ``mamba_cache_dtype``, "auto" -> the weight
                        dtype
    mamba SSM state     ``mamba_ssm_dtype``, "auto" -> the **conv**
                        dtype, not the weight dtype
    indexer side cache  fixed by the model, following neither
    ==================  =============================================

    vLLM does expose a flag for the first two, and this simulator
    deliberately does not: five dtypes decided in four places make a flag
    per dtype both unusable and unfaithful, and the checkpoint already
    says what it is. To simulate another precision, profile it.

    The last row is the one that looks like a serving knob and is not.
    DeepSeek's ``DeepseekV32IndexerCache`` is constructed with
    ``dtype=torch.uint8`` outright -- fp8 keys plus fp32 scales, packed -- and
    MiniMax-M3's indexer asks vLLM for ``resolve_indexer_kv_dtype("bf16")``,
    which returns bf16 unless a *separate* attention-config knob says
    otherwise. Neither follows ``--kv-cache-dtype``, so an fp8 KV run must not
    shrink them.
    """
    conv = _dtype_bytes(config.get("mamba_cache_dtype"), fp)
    ssm = _dtype_bytes(config.get("mamba_ssm_dtype"), conv)
    # Indexer side cache, per family, both fixed by the model:
    #   M3            MiniMaxM3IndexerCache(indexer_kv_dtype="bf16") -> bf16
    #   DeepSeek/GLM  DeepseekV32IndexerCache(dtype=torch.uint8)     -> 1 byte
    # Neither is --kv-cache-dtype. Both models do expose a separate knob for it
    # (M3's --attention-config indexer_kv_dtype), which this simulator does not,
    # so the model default is the only value either can take here.
    if config.get("sparse_attention_config"):
        indexer = _dtype_bytes("bfloat16", 2)
    else:
        indexer = _dtype_bytes("uint8", 1)
    return {"weight": fp, "kv": kv_fp, "mamba_conv": conv,
            "mamba_ssm": ssm, "indexer": indexer}


def _ssm_state_bytes(config, fp):
    """Bytes per element of the recurrent (SSM) state. See
    :func:`cache_dtype_bytes` for where each cache's dtype comes from."""
    return cache_dtype_bytes(config, fp, fp)["mamba_ssm"]


def state_bytes_per_sequence(config, fp, spec=None, num_spec_tokens=0):
    """Fixed per-**sequence** state bytes for one decoder layer, cluster-wide.

    Linear attention keeps no per-token cache. Gated DeltaNet holds a rolling
    convolution state and a recurrent state whose sizes do not depend on the
    sequence length at all, which is exactly why its cost does not either --
    but they are held for as long as the sequence is alive, so they bound
    concurrency the way a KV cache bounds context.

    Shapes from vLLM's ``MambaStateShapeCalculator.gated_delta_net_state_shape``::

        conv_dim   = 2 * key_head_dim * num_key_heads + value_head_dim * num_value_heads
        conv_state = (conv_dim, conv_kernel_dim - 1 + num_spec)
        ssm_state  = (num_value_heads, value_head_dim, key_head_dim)

    ``num_spec`` widens the **conv** state only -- a verification step needs
    the last ``conv_kernel - 1 + N`` inputs to replay any accepted prefix --
    while the recurrent state stays one checkpoint. It is the smaller half, so
    this moves ~2% at N=4, but it is vLLM's shape and costs one term.

    Both shard across TP ranks, and they do **not** share a dtype -- see
    :func:`_ssm_state_bytes`. On Qwen3.8-27B that is 3.06 MB per sequence per
    layer (60 KB of conv state at bf16 plus 3 MB of recurrent state at fp32),
    and 48 of its 64 layers are gated DeltaNet -- roughly 154 MB per concurrent
    sequence, so it is not a rounding error on capacity.

    Returns 0 for any layer that is not linear attention.
    """
    if spec is not None and spec.attn != 'linear_attention':
        return 0
    k_heads = config.get('linear_num_key_heads') or 0
    v_heads = config.get('linear_num_value_heads') or 0
    k_dim = config.get('linear_key_head_dim') or 0
    v_dim = config.get('linear_value_head_dim') or 0
    conv_kernel = config.get('linear_conv_kernel_dim') or 0
    if not (k_heads and v_heads):
        return 0
    conv_dim = 2 * k_heads * k_dim + v_heads * v_dim
    conv_state = conv_dim * max(conv_kernel - 1 + int(num_spec_tokens), 0)
    ssm_state = v_heads * v_dim * k_dim
    # Two dtypes, not one: the conv state follows the model dtype and the
    # recurrent state follows ``mamba_ssm_dtype``. Charging both at the model
    # dtype halved Qwen3.8's state, and the recurrent half is 96% of it.
    dt = cache_dtype_bytes(config, fp, fp)
    return conv_state * dt["mamba_conv"] + ssm_state * dt["mamba_ssm"]


def full_cluster_state_bytes_per_sequence(model, fp):
    """Per-sequence state bytes over the whole model, cluster-wide."""
    config = get_config(model)
    stack = get_layer_stack(model)
    if not stack:
        return 0
    fp_bytes = fp // 8
    return sum(state_bytes_per_sequence(config, fp_bytes, spec) for spec in stack)


def activation_element_bytes(config, fp):
    """Bytes per element of a tensor passed between layers.

    ``fp`` is the weight dtype in bytes. Activations take the checkpoint's
    floating dtype (``torch_dtype`` / ``dtype``) whatever the weights are
    stored in: DeepSeek-R1 runs W8A8 FP8 GEMMs, converting each layer's input
    to FP8 inside the layer, yet every tensor between layers -- a layer's
    input and output, a TP collective, a pipeline-stage transfer, an MoE
    dispatch -- is bf16. Unquantized checkpoints are unchanged, since their
    weight and activation dtypes agree.

    A config declaring no floating dtype gets bf16, as vLLM resolves it on
    Ampere and newer GPUs: it reads the checkpoint's safetensors dtypes next
    (an FP8 checkpoint with fp32 scales broadcasts to float32), falls back to
    float32 without them, and downcasts float32 to the platform's first
    supported dtype (``config/model.py`` ``_resolve_auto_dtype``). Beam-1.0
    ships such a config; its weight width is no answer, since the tensors
    between its FP8 layers are bf16.
    """
    from .communication import dtype_bytes
    return dtype_bytes(config.get('torch_dtype') or config.get('dtype') or 'bfloat16', fp)


# The weight roles a quantization method can store differently. vLLM picks a
# quant method per layer class (``QuantizationConfig.get_quant_method``): one
# for ``LinearBase``, one for ``RoutedExperts``, and nothing for the rest.
# The shared expert is an MLP of linears in vLLM; it is a role of its own so a
# format that treats it apart has one place to say so.
WEIGHT_ROLES = ("linear", "routed_expert", "shared_expert", "unquantized")


@dataclass(frozen=True)
class WeightFormat:
    """How vLLM stores one role's weights.

    ``element_bits`` is the payload width, 4 for MXFP4. One scale of
    ``scale_bytes`` covers each ``scale_group`` ``(rows, cols)`` block, where
    ``None`` means the whole dimension; 0 bytes means no scales.
    """
    element_bits: int
    scale_group: tuple = (None, None)
    scale_bytes: int = 0


def weight_formats(config):
    """Each weight role's storage format as vLLM 0.31 builds it, or raise.

    - Unquantized: every role at the floating dtype (``torch_dtype`` /
      ``dtype``, bf16 when neither is declared), no scales.
    - ``quant_method: fp8`` (``Fp8Config``): linears and routed experts are
      FP8, with one fp32 scale per ``weight_block_size`` block, or one per
      tensor without a block size (``Fp8LinearMethod`` /
      ``Fp8MoEMethod.create_weights``). ``store_dtype: mxfp4`` makes the
      routed experts MXFP4 (``Mxfp4MoEMethod``): 4-bit values plus one 1-byte
      e8m0 scale per 32 along the input dim. Embeddings, the LM head, norms
      and the router gate are not quantized, and neither is a linear built
      without a quant config.
    - DeepSeek-V4 (``model_type`` ``deepseek_v4`` / ``deepseek_v41`` with
      ``quant_method: fp8``): vLLM swaps in ``DeepseekV4FP8Config``
      (``model_executor/models/config.py``). ``expert_dtype``, ``fp4`` when
      absent, picks the routed experts: ``fp4`` is MXFP4, and the linears'
      block scales are then 1-byte e8m0; ``fp8`` is block FP8 with fp32
      scales.
    - ``quant_method: compressed-tensors`` with FP8 weights scaled per output
      channel and FP8 activations quantized dynamically per token
      (``CompressedTensorsW8A8Fp8`` / ``CompressedTensorsW8A8Fp8MoEMethod``):
      linears and experts are FP8 with one fp32 scale per row, ``[out, 1]``
      (``create_fp8_scale_parameter``), ``[E, 2I, 1]`` and ``[E, H, 1]``.
      Its ``ignore`` list may only name modules these roles already leave
      unquantized (``_check_compressed_tensors_ignore``).

    Anything else raises rather than being sized as bf16: another quant method
    (MXFP4, NVFP4, AWQ, GPTQ, ...), another compressed-tensors scheme, NVFP4
    V4 experts, or an fp8 ignore list, which names modules by path and cannot
    be mapped onto these roles.
    """
    from .communication import dtype_bytes
    floating = config.get("torch_dtype") or config.get("dtype")
    try:
        unquantized = WeightFormat(8 * dtype_bytes(floating, 2))
    except ValueError:
        raise ValueError(f"Cannot size weights stored as {floating!r}") from None
    quant = config.get("quantization_config")
    method = quant.get("quant_method") if isinstance(quant, dict) else None
    if not method:
        return {role: unquantized for role in WEIGHT_ROLES}
    if method == "compressed-tensors":
        _check_compressed_tensors_fp8(quant)
        channel = WeightFormat(8, (1, None), 4)
        return {"linear": channel, "routed_expert": channel,
                "shared_expert": channel, "unquantized": unquantized}
    if method != "fp8":
        raise ValueError(
            f"Cannot size weights quantized with quant_method={method!r}: only "
            "unquantized, fp8 (vLLM's Fp8Config) and compressed-tensors per-channel "
            "FP8 checkpoints are supported")
    ignored = quant.get("ignored_layers") or quant.get("modules_to_not_convert")
    if ignored:
        raise ValueError(
            f"Cannot size an fp8 checkpoint that leaves modules unquantized "
            f"({ignored!r}): the ignore list names modules by path, which does "
            "not map onto the simulator's weight roles")
    block = quant.get("weight_block_size")
    if block is None:
        group = (None, None)
    elif (isinstance(block, (list, tuple)) and len(block) == 2
          and all(type(n) is int and n > 0 for n in block)):
        group = tuple(block)
    else:
        raise ValueError(f"Invalid fp8 weight_block_size {block!r}")
    mxfp4 = WeightFormat(4, (1, 32), 1)
    linear_scale_bytes = 4
    routed = WeightFormat(8, group, 4)
    if config.get("model_type") in ("deepseek_v4", "deepseek_v41"):
        expert_dtype = config.get("expert_dtype", "fp4")
        if expert_dtype not in ("fp4", "fp8"):
            raise ValueError(f"Unsupported DeepSeek-V4 expert_dtype {expert_dtype!r}")
        if expert_dtype == "fp4":
            if (quant.get("moe_quant_algo") or "").upper() == "NVFP4":
                raise ValueError("Cannot size NVFP4 DeepSeek-V4 routed experts")
            routed = mxfp4
            linear_scale_bytes = 1
    if quant.get("store_dtype") == "mxfp4":
        routed = mxfp4
    linear = WeightFormat(8, group, linear_scale_bytes)
    return {"linear": linear, "routed_expert": routed,
            "shared_expert": linear, "unquantized": unquantized}


def _check_compressed_tensors_fp8(quant):
    """Admit only the per-channel FP8 compressed-tensors scheme, or raise.

    Every config group must target ``Linear`` (vLLM applies it to linears and
    to the experts built from them) with symmetric, static, 8-bit float
    weights scaled per output channel and 8-bit float activations quantized
    dynamically per token, as Beam-1.0-501B-A23B-FP8 ships. Kimi-K3's MXFP4
    groups, per-tensor or block scales, integer and static-activation schemes
    are other storage layouts and raise.
    """
    groups = quant.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("A compressed-tensors checkpoint needs config_groups to be sized")
    for name, group in groups.items():
        weights = (group or {}).get("weights") or {}
        acts = (group or {}).get("input_activations") or {}
        if not (group.get("targets") == ["Linear"]
                and group.get("output_activations") is None
                and weights.get("type") == "float" and weights.get("num_bits") == 8
                and weights.get("strategy") == "channel" and weights.get("symmetric") is True
                and not weights.get("dynamic")
                and acts.get("type") == "float" and acts.get("num_bits") == 8
                and acts.get("strategy") == "token" and acts.get("dynamic") is True):
            raise ValueError(
                f"Cannot size compressed-tensors group {name!r}: only FP8 weights scaled per "
                "output channel with dynamic per-token FP8 activations targeting Linear are "
                "supported")
    _check_compressed_tensors_ignore(quant.get("ignore") or [])


# Module paths an ignore entry is tested against, by the role the simulator
# gives them. vLLM matches an entry against each module's prefix, exactly or
# with ``re.match`` after ``re:`` (``is_equal_or_regex_match``); the simulator
# has no module tree, so it uses these standard names instead.
_UNQUANTIZED_PROBES = ("lm_head", "model.embed_tokens", "model.layers.0.mlp.gate")
_QUANTIZED_PROBES = tuple(
    [f"model.layers.0.self_attn.{n}" for n in
     ("q_proj", "k_proj", "v_proj", "qkv_proj", "qkv_gate_proj", "o_proj")]
    + [f"model.layers.0.mlp.{n}" for n in ("gate_proj", "up_proj", "gate_up_proj", "down_proj")]
    + [f"model.layers.0.mlp.experts.0.{n}" for n in ("gate_proj", "up_proj", "down_proj")]
    + [f"model.layers.0.mlp.shared_experts.{n}" for n in
       ("gate_proj", "up_proj", "gate_up_proj", "down_proj")])


def _check_compressed_tensors_ignore(entries):
    """Every ignore entry may only leave unquantized what already is.

    The simulator sizes the embedding, the LM head and the MoE router gate as
    unquantized whatever the checkpoint says. An entry is accepted when, matched
    the way vLLM matches it, it names one of those and none of the quantized
    projections; anything it cannot place raises.
    """
    import re

    def matches(entry, path):
        return bool(re.match(entry[3:], path)) if entry.startswith("re:") else entry == path

    if not isinstance(entries, (list, tuple)):
        raise ValueError("compressed-tensors ignore must be a list")
    for entry in entries:
        if (not isinstance(entry, str)
                or not any(matches(entry, path) for path in _UNQUANTIZED_PROBES)
                or any(matches(entry, path) for path in _QUANTIZED_PROBES)):
            raise ValueError(
                f"Cannot size a compressed-tensors checkpoint ignoring {entry!r}: only the LM "
                "head, the token embedding and the MoE router gate may be left unquantized")


@lru_cache(maxsize=None)
def _model_weight_formats(model):
    """``weight_formats`` per model, cached: ``calculate_sizes`` asks per layer."""
    return weight_formats(get_config(model))


def weight_bytes(fmt, rows, cols, count=1):
    """Bytes of ``count`` ``rows x cols`` weight tensors stored as ``fmt``.

    The payload is rounded up to a whole byte per tensor. Scales use one
    formula for every format, as vLLM allocates them:
    ``ceil(rows / group_rows) * ceil(cols / group_cols) * scale_bytes``.
    """
    if rows <= 0 or cols <= 0 or count <= 0:
        return 0
    group_rows, group_cols = fmt.scale_group
    payload = _ceil_div(rows * cols * fmt.element_bits, 8)
    scales = (_ceil_div(rows, group_rows or rows) * _ceil_div(cols, group_cols or cols)
              * fmt.scale_bytes)
    return count * (payload + scales)


def _ceil_div(n, d):
    return -(-n // d)


def kv_element_bytes(config, fp, kv_cache_dtype='auto'):
    """Bytes per element of the main KV cache.

    ``kv_cache_dtype`` is what vLLM resolved when the profile bundle recorded
    it (``engine_resolved.per_tp[tp].kv_cache_dtype``, a recorded ``auto``
    already turned into the floating dtype), and the checkpoint's own
    ``auto`` / ``fp8`` otherwise. A recorded ``fp8*`` is one byte, including
    the packed ``fp8_ds_mla`` record: 512 fp8 latent values, four fp32 scales
    and 64 bf16 rope values, 656 bytes per token on DeepSeek-V3.2, which the
    MLA formula approximates as one byte per element (576).

    Without a record, ``fp`` is the weight dtype in bytes. A declared KV scheme
    (``kv_cache_dtype='fp8'``) is one byte. Otherwise vLLM's ``auto`` resolves
    to the *model* dtype (vLLM 0.31 ``platforms/interface.py``:
    ``kv_cache_dtype = model_config.dtype``), and on a quantized checkpoint
    that is the activation dtype, not the weight dtype: DeepSeek-R1 ships FP8
    weights with ``torch_dtype: bfloat16`` and serves a bf16 cache.

    Sparse-MLA models (``index_topk``: DeepSeek-V3.2, GLM-5) keep the
    weight-dtype reading. vLLM picks their cache format per attention backend
    -- ``fp8_ds_mla`` on SM120, where the shipped bundles were measured -- so
    the checkpoint alone does not decide it. Unquantized checkpoints are
    unchanged either way, since their weight and activation dtypes agree.
    """
    if kv_cache_dtype == 'auto':
        quant = config.get('quantization_config')
        if isinstance(quant, dict) and quant.get('quant_method') and 'index_topk' not in config:
            return activation_element_bytes(config, fp)
        return fp
    if str(kv_cache_dtype).startswith('fp8'):
        return 1
    from .communication import dtype_bytes
    try:
        return dtype_bytes(kv_cache_dtype)
    except ValueError:
        raise ValueError(f"Cannot size a {kv_cache_dtype!r} KV cache") from None


def host_copy_bytes_per_token(model, parts, tp_size=1, pp_size=1):
    """KV bytes per token one host (CPU/CXL) copy of an instance's cache holds.

    ``parts`` is every cached layer's ``(sharded, replicated)`` bytes per
    token. vLLM's native offloading stores what each rank writes. A sharded
    cache (GQA) is one copy split across the ranks, so it adds up once. A
    replicated cache (an MLA latent, an indexer's keys) is the same on every
    TP rank and each rank writes its own, a pipeline stage only its own
    layers -- except in vLLM 0.31's replicated layout
    (``kv_connector/v1/offloading/config.py``): an MLA cache at TP > 1 and
    PP 1, without context parallelism, on one node, where only TP rank 0
    writes and the host holds one copy. The simulator places an instance on
    one node and models no context parallelism.
    """
    sharded = sum(a for a, _ in parts)
    replicated = sum(b for _, b in parts)
    if kv_cache_layout(model) == "mla" and tp_size > 1 and pp_size == 1:
        return sharded + replicated
    return sharded + tp_size * replicated


def full_cluster_kv_bytes_per_token(model, fp, kv_cache_dtype='auto', tp_size=1, pp_size=1):
    """Bytes of KV cache per token in one host copy of a TP x PP instance.

    The rule ``MemoryModel`` applies to a private host pool
    (``host_copy_bytes_per_token``), computed from the model alone so that a
    pool shared across instances can be sized before they exist. The
    drafter's layers are not included. ``fp`` is the model weight dtype in
    bits (16, 32, ...); the element size is ``kv_element_bytes``.
    """
    config = get_config(model)
    kv_fp = kv_element_bytes(config, fp // 8, kv_cache_dtype)
    stack = get_layer_stack(model) or [None] * config['num_hidden_layers']
    parts = [kv_bytes_per_token_per_layer(model, kv_fp, spec) for spec in stack]
    return host_copy_bytes_per_token(model, parts, tp_size, pp_size)


# calculate the per-rank input, weight, output size of each layer
def _catalog_merges_mla_b_proj(model):
    """Whether the model's catalog binds ``mla_b_proj``, the merged q_b + kv_b
    entry that carries kv_b_proj's weight. Otherwise MLA ``attention`` does."""
    dense = (get_architecture(model).get("catalog") or {}).get("dense") or {}
    return "mla_b_proj" in dense


def _router_weight_dtype(model):
    """The catalog's ``moe.router_weight_dtype``, or None for the floating dtype."""
    entries = (get_architecture(model).get("catalog") or {}).get("moe") or {}
    declared = {(entry or {}).get("router_weight_dtype") for entry in entries.values()} - {None}
    if len(declared) > 1:
        raise ValueError(f"Conflicting router_weight_dtype in {model}'s catalog")
    return next(iter(declared), None)


def calculate_sizes(model, layer_name, length, kv_len=None, pim=False, parallel=1, fp=2,
                    kv_lens=None, *, component_sizes=None, moe_tp=1, shared_tp=None):
    """Calculate input, weight, and output tensor sizes for a given layer.

    Args:
        parallel: parallelism degree for weight/activation sharding.
            For dense layers this is TP; for MoE experts this is EP.
        moe_tp: tensor-parallel split of each expert's intermediate width,
            for an MoE run with expert parallelism off (every rank holds every
            expert at ``1/tp`` width). 1 otherwise.
        shared_tp: tensor-parallel split of the shared expert's width. vLLM
            builds it as a TP-sharded MLP whatever the expert parallelism,
            replicated only under sequence-parallel MoE. Defaults to
            ``moe_tp``.
        kv_lens: exact per-request cached histories for MiniMax-M3's
            indexer and sparse_attention only; a list or tuple of nonnegative
            integers, mutually exclusive with kv_len. Sparse attention caps
            each history before summing; the indexer sums them uncapped.
    """
    if component_sizes is not None:
        if kv_len is not None or kv_lens is not None:
            raise ValueError("Logical component boundaries do not accept inferred cache traffic")
        return component_sizes.sizes(layer_name, length, parallel=parallel, pim=pim)
    config = get_config(model)
    # Activations (layer inputs and outputs) take the checkpoint's floating
    # dtype (``activation_element_bytes``). Weights are sized per role, as
    # vLLM stores them, scales included (``weight_formats``): ``linear`` for
    # a linear built with the quant config, ``routed_expert`` /
    # ``shared_expert`` for the MoE experts, and ``unquantized`` for what
    # vLLM never quantizes -- embeddings, the LM head, norms, the router gate
    # and a linear built without a quant config. Cache reads (KV, recurrent
    # state) keep their existing sizing at ``fp``.
    afp = activation_element_bytes(config, fp)

    def weights(role, rows, cols, count=1):
        # ``rows x cols`` is one rank's tensor, output dim first, as vLLM
        # lays out a linear's weight; scales are counted over that shard.
        # Resolved here rather than up front so a caller asking only for
        # activation sizes never needs a weight format.
        return weight_bytes(_model_weight_formats(model)[role], rows, cols, count)
    n_embd = config['hidden_size']
    n_head = config['num_attention_heads']
    head_dim = config.get('head_dim', n_embd // n_head)
    vocab_size = config['vocab_size']
    kv_head = config.get("num_key_value_heads", n_head)  # fallback to n_head if not defined
    q_dim = n_head * head_dim       # total Q projection output dim
    kv_dim = kv_head * head_dim     # total KV projection output dim
    # Dense FFN width. MiniMax-M3 inverts the usual convention -- its
    # ``intermediate_size`` is the *per-expert* width (3072) and the dense
    # layers' is ``dense_intermediate_size`` (12288) -- so read that first
    # where it exists, or the three dense layers come out 4x narrow.
    ffn_dim = config.get(
        "dense_intermediate_size",
        config.get("intermediate_size", config.get("ffn_dim")),
    )
    # Per-expert FFN width, which may differ from the dense one.
    moe_ffn_dim = config.get(
        "moe_intermediate_size", config.get("intermediate_size", ffn_dim)
    )
    # ``utils.num_experts`` knows every spelling; missing one made a DeepSeek
    # MoE block weigh a single expert instead of 256.
    num_local_experts = _num_experts(config) or 1
    # Shared experts run on every token beside the routed ones, so their
    # weights are resident like any other expert.
    num_shared_experts = int(config.get("n_shared_experts") or 0)

    # --- MLA (DeepSeek-V3.2, GLM-5) ---------------------------------------
    # vLLM's ``use_mla`` decides it (``kv_cache_layout``), the same answer the
    # KV cache shape follows.
    kv_lora_rank = config.get("kv_lora_rank")
    is_mla = kv_cache_layout(model) == "mla"
    q_lora_rank = config.get("q_lora_rank") or 0
    qk_nope_dim = config.get("qk_nope_head_dim") or 0
    qk_rope_dim = config.get("qk_rope_head_dim") or 0
    v_head_dim = config.get("v_head_dim") or head_dim
    qk_head_dim = qk_nope_dim + qk_rope_dim
    # What one rank's o_proj reads, and what the rope actually rotates. On a
    # non-MLA model these fall back to the plain GQA values.
    o_in_dim = (n_head * v_head_dim) if is_mla else q_dim
    rope_dim = qk_rope_dim if is_mla else head_dim

    # --- DeepSeek sparse-attention indexer --------------------------------
    idx_heads = config.get("index_n_heads") or 0
    idx_head_dim = config.get("index_head_dim") or 0
    idx_topk = config.get("index_topk") or 0

    # --- MiniMax-M3 block-sparse attention --------------------------------
    # A different sparse shape from DeepSeek's: block-level top-k over plain
    # GQA rather than token-level top-k over MLA, and the index branch rides
    # the KV-head sharding path (vLLM asserts
    # ``total_num_index_heads == total_num_kv_heads``).
    sparse_cfg = config.get("sparse_attention_config") or {}
    m3_idx_dim = sparse_cfg.get("sparse_index_dim") or 0
    m3_idx_heads = sparse_cfg.get("sparse_num_index_heads") or 0
    m3_topk_blocks = sparse_cfg.get("sparse_topk_blocks") or 0
    m3_block = sparse_cfg.get("sparse_block_size") or 0
    is_m3 = config.get("model_type") == "minimax_m3_vl"
    # A sliding-window layer reads at most ``sliding_window`` cached keys per
    # sequence (vLLM's backends: ``q - k <= sliding_window - 1``).
    sliding_window = config.get("sliding_window")
    is_sliding = layer_name == "sliding_attention"
    if is_sliding and (type(sliding_window) is not int or sliding_window < 1):
        raise ValueError("sliding_attention needs a positive integer sliding_window")
    if kv_lens is not None:
        if (not (is_sliding or (is_m3 and layer_name in ("indexer", "sparse_attention")))
                or kv_len is not None or not isinstance(kv_lens, (list, tuple))
                or any(type(n) is not int or n < 0 for n in kv_lens)):
            raise ValueError("Per-request KV histories require MiniMax or sliding-window attention "
                             "and nonnegative integer lengths")
    if is_m3 and layer_name in ("indexer", "sparse_attention"):
        if (type(parallel) is not int or parallel < 1
                or any(type(n) is not int or n < 1 for n in
                       (m3_idx_dim, m3_idx_heads, m3_topk_blocks, m3_block, kv_head))
                or m3_idx_heads != kv_head
                or type(length) is not int or length < 0
                or (kv_len is not None and (type(kv_len) is not int or kv_len < 0))):
            raise ValueError("Invalid MiniMax sparse indexer geometry")
        if ((kv_head >= parallel and kv_head % parallel)
                or (kv_head < parallel and parallel % kv_head)):
            raise ValueError("Invalid MiniMax KV/index-head TP partition")
    # ``rotary_dim`` = head_dim * partial_rotary_factor; only that slice is
    # rotated.
    m3_rope_dim = config.get("rotary_dim") or head_dim

    # --- Gated DeltaNet (Qwen3.5 / 3.6 / 3.8) -----------------------------
    # No KV cache: a fixed conv state plus a fixed recurrent state **per
    # sequence**. Field names from vLLM's ``gated_delta_net_state_shape``.
    gdn_k_heads = config.get("linear_num_key_heads") or 0
    gdn_v_heads = config.get("linear_num_value_heads") or 0
    gdn_k_dim = config.get("linear_key_head_dim") or 0
    gdn_v_dim = config.get("linear_value_head_dim") or 0
    gdn_conv_kernel = config.get("linear_conv_kernel_dim") or 0
    gdn_key_dim = gdn_k_heads * gdn_k_dim
    gdn_value_dim = gdn_v_heads * gdn_v_dim
    gdn_conv_dim = 2 * gdn_key_dim + gdn_value_dim
    # Qwen3-Next / Qwen3.5 fuse an output gate into the Q half of the QKV
    # projection, doubling its Q width
    # (``total_num_heads * (1 + attn_output_gate)``). vLLM's class defaults the
    # flag to True, but that default only reaches checkpoints on that code
    # path -- which is exactly the ones with a linear-attention stack -- so it
    # is defaulted here the same way rather than globally. Plain Qwen3 and
    # MiniMax-M3 have no gate.
    attn_output_gate = bool(config.get("attn_output_gate", bool(gdn_k_heads)))
    q_out_dim = q_dim * (2 if attn_output_gate else 1)
    # The shared expert has its own width on M3.
    shared_ffn_dim = config.get("shared_intermediate_size", moe_ffn_dim)

    p = max(int(parallel), 1)

    # NOTE (vLLM-style assumptions):
    # NOTE (vLLM-style assumptions):
    # - Embedding / LM head: vocab-parallel → split vocab_size across ranks.
    # - Q/K/V: ColumnParallelLinear         → split output dim across ranks.
    # - o_proj: RowParallelLinear           → split input dim across ranks.
    # - LayerNorm weights: replicated (NOT sharded).
    # - MoE experts: parallel = EP degree, each rank holds num_local_experts // p experts.

    # ----------------- Embedding & Norms -----------------
    if layer_name in ("embedding", "mtp_embed"):
        # ``mtp_embed`` is the drafter's own embed_tokens -- the same shape as
        # the target's, and a separate table: vLLM's MTP wrappers build one
        # rather than sharing.
        # Token IDs are int32 whatever the model's dtype: vLLM 0.31 allocates
        # its input-ID buffer that way in both model runners
        # (``v1/worker/gpu_model_runner.py``, ``v1/worker/gpu/input_batch.py``).
        input_size = length * 4
        if layer_name == "embedding":
            from .communication import vocab_shard_size
            local_vocab = vocab_shard_size(config, p)
        else:
            local_vocab = vocab_size // p
        weight_size = weights("unquantized", local_vocab, n_embd)
        output_size = length * n_embd * afp

    elif layer_name in ["input_layernorm", "post_layernorm", "final_layernorm", "layernorm",
                        "input_norm"]:
        input_size = length * n_embd * afp
        weight_size = weights("unquantized", 1, n_embd)  # scale only
        output_size = length * n_embd * afp

    elif layer_name in ("attn_boundary_norm", "mlp_boundary_norm"):
        # Beam's sandwich boundary (``beam_norm_residual_norm``): post-norm of
        # the sublayer's output, the scaled residual add and the next sublayer's
        # pre-norm in one kernel, holding both norms' weights. The MLP boundary's
        # second norm is the next layer's input norm, or the final norm. Sized at
        # the hidden state in and out, like every block-boundary row, so a
        # pipeline cut still sees one tensor.
        input_size = length * n_embd * afp
        weight_size = weights("unquantized", 2, n_embd)
        output_size = length * n_embd * afp

    elif layer_name == "qk_norm":
        input_size = length * (q_dim + kv_dim) // p * afp
        weight_size = weights("unquantized", 2, head_dim)
        output_size = length * (q_dim + kv_dim) // p * afp

    # ----------------- RoPE & Attention Core -----------------
    elif layer_name == "rotary_emb":
        # MLA rotates only the rope half of Q and the single shared K rope
        # vector (the rest of K lives compressed in the latent), so it is
        # ``qk_rope_head_dim`` wide over ``n_head + 1`` rows rather than
        # ``head_dim`` over ``n_head + kv_head``.
        if is_mla:
            input_size = ((n_head // p) + 1) * length * rope_dim * afp
            output_size = input_size
        else:
            input_size = ((n_head // p) + (kv_head // p)) * length * head_dim * afp
            output_size = input_size
        weight_size = 0

    elif layer_name == "attention":
        if is_mla and not pim:
            # MLA reads a single latent per cached token rather than K and V
            # per KV head, and that latent is replicated across ranks, so the
            # KV term does not divide by ``p``. Q is ``qk_head_dim`` wide
            # (nope + rope) and the output is ``v_head_dim``, which is a
            # different width again -- 192 in, 128 out on DeepSeek-V3.2.
            latent = kv_lora_rank + qk_rope_dim
            input_size = (
                (n_head // p) * length * qk_head_dim * afp
                + (kv_len or 0) * latent * fp
            )
            # vLLM keeps copies of the K/V up-projection for the absorbed
            # decode path: ``MLAAttention.process_weights_after_loading``
            # builds ``W_UK_T`` and ``W_UV`` at the activation dtype beside
            # kv_b_proj itself, so they are this layer's resident weight.
            weight_size = weights("unquantized", (n_head // p) * (qk_nope_dim + v_head_dim),
                                  kv_lora_rank)
            # kv_b_proj itself, a quantized linear. vLLM 0.31 calls it only
            # inside MLAAttention (its prefill up-projection), so a catalog
            # whose b-projection entry is q_b alone (``mla_q_b_proj``) leaves
            # its weight to this layer. A merged ``mla_b_proj`` entry -- vLLM
            # 0.28's tree, kept by the V3.2 catalog -- already carries it.
            if not _catalog_merges_mla_b_proj(model):
                weight_size += weights("linear", (n_head * (qk_nope_dim + v_head_dim)) // p,
                                       kv_lora_rank)
            output_size = (n_head // p) * length * v_head_dim * afp
        elif not pim:
            input_size = (
                (n_head // p) * length * head_dim * afp +
                (kv_head // p) * kv_len * head_dim * fp * 2
            )
            weight_size = 0
            output_size = (n_head // p) * length * head_dim * afp
        else:
            input_size = (
                (n_head // p) * 1 * head_dim * afp +
                (kv_head // p) * 1 * head_dim * fp * 2
            )
            weight_size = 0
            output_size = (n_head // p) * 1 * head_dim * afp

    elif layer_name == "sliding_attention":
        # GQA attention over each sequence's last ``sliding_window`` keys, as
        # MiniMax-M3's sparse_attention caps its selected blocks: a summed
        # ``kv_len`` is capped once, exact per-request ``kv_lens`` each. The
        # cache *capacity* is a separate question (the KV manager's).
        if is_mla or pim:
            raise ValueError("sliding_attention is sized for GQA on the NPU only")
        kv = kv_len if kv_len is not None else length
        read = min(kv, sliding_window)
        if kv_lens is not None:
            read = sum(min(history, sliding_window) for history in kv_lens)
        input_size = ((n_head // p) * length * head_dim * afp
                      + (kv_head // p) * read * head_dim * fp * 2)
        weight_size = 0
        output_size = (n_head // p) * length * head_dim * afp

    # ----------------- QKV Projection (fused) -----------------
    elif layer_name == "qkv_proj":
        input_size = length * n_embd * afp
        weight_size = weights("linear", (q_out_dim + 2 * kv_dim) // p, n_embd)
        output_size = length * ((q_out_dim + 2 * kv_dim) // p) * afp

    elif layer_name == "qkv_gate_proj":
        # Beam's merged projection: Q, K, V and the output gate, which is as
        # wide as Q (``MergedColumnParallelLinear`` over
        # ``[q, kv, kv, q]`` widths).
        input_size = length * n_embd * afp
        weight_size = weights("linear", (2 * q_dim + 2 * kv_dim) // p, n_embd)
        output_size = length * ((2 * q_dim + 2 * kv_dim) // p) * afp

    elif layer_name == "output_gate":
        # ``attn * sigmoid(gate + bias)`` per head: the attention output and the
        # gate in, the gated output out, and a per-head bias at the floating
        # dtype (``BeamAttention.gate_bias``, sharded with the heads).
        input_size = 2 * length * (q_dim // p) * afp
        weight_size = weights("unquantized", 1, n_head // p)
        output_size = length * (q_dim // p) * afp

    elif layer_name == "o_proj":
        # RowParallelLinear: sharded on the input dim. That dim is
        # ``n_head * v_head_dim`` under MLA, where V is a different width from
        # Q -- 128 x 128 on DeepSeek-V3.2, 64 x 256 on GLM-5 -- and
        # ``n_head * head_dim`` everywhere else.
        input_size = length * (o_in_dim // p) * afp
        weight_size = weights("linear", n_embd, o_in_dim // p)
        output_size = length * n_embd * afp

    elif layer_name == "gate_up_proj":
        input_size = length * n_embd * afp
        weight_size = weights("linear", 2 * (ffn_dim // p), n_embd)
        output_size = length * 2 * (ffn_dim // p) * afp

    elif layer_name == "act_fn":
        input_size = length * 2 * (ffn_dim // p) * afp
        weight_size = 0
        output_size = length * (ffn_dim // p) * afp

    elif layer_name == "down_proj":
        input_size = length * (ffn_dim // p) * afp
        weight_size = weights("linear", n_embd, ffn_dim // p)
        output_size = length * n_embd * afp

    # ----------------- MLA (DeepSeek-V3.2, GLM-5) -----------------
    # Shapes read off vLLM's ``deepseek_v2.py``, not inferred. Checked against
    # the published parameter count: summing these over the checkpoint's own
    # layer composition gives 671.9B for DeepSeek-V3.2-Exp against a published
    # 671B.
    elif layer_name == "mla_qkv_a_proj":
        # ``DeepSeekV2FusedQkvAProjLinear``, one GEMM producing the q latent
        # and the kv latent + K rope. It subclasses MergedColumnParallelLinear
        # but passes ``disable_tp=True``, so it is **replicated** -- every rank
        # needs the whole latent. (vLLM asserts the fused weight is
        # 2112 x 7168 on V3.2, i.e. (1536 + 512 + 64) x hidden.)
        latent_out = q_lora_rank + kv_lora_rank + qk_rope_dim
        input_size = length * n_embd * afp
        weight_size = weights("linear", latent_out, n_embd)
        output_size = length * latent_out * afp

    elif layer_name == "mla_a_layernorm":
        # q_a_layernorm + kv_a_layernorm. Both are ``RMSNorm`` (scale only, no
        # bias) inside ``DeepseekV2MLAAttention``, so the profiler reports them
        # as one merged node and this entry carries their **sum**.
        input_size = length * (q_lora_rank + kv_lora_rank) * afp
        weight_size = weights("unquantized", 1, q_lora_rank + kv_lora_rank)
        output_size = length * (q_lora_rank + kv_lora_rank) * afp

    elif layer_name == "mla_b_proj":
        # q_b_proj + kv_b_proj, both ColumnParallelLinear and both reported as
        # one merged node, so again the sum. Sharded on the output dim.
        q_b_out = n_head * qk_head_dim
        kv_b_out = n_head * (qk_nope_dim + v_head_dim)
        input_size = length * (q_lora_rank + kv_lora_rank) * afp
        weight_size = (weights("linear", q_b_out // p, q_lora_rank)
                       + weights("linear", kv_b_out // p, kv_lora_rank))
        output_size = length * ((q_b_out + kv_b_out) // p) * afp

    elif layer_name == "mla_q_b_proj":
        # q_b_proj alone: the query up-projection, a ColumnParallelLinear
        # sharded on the output dim, called by vLLM 0.31's MLA wrapper on every
        # step. kv_b_proj runs inside MLAAttention, so ``attention`` carries
        # its weight (see that branch).
        q_b_out = n_head * qk_head_dim
        input_size = length * q_lora_rank * afp
        weight_size = weights("linear", q_b_out // p, q_lora_rank)
        output_size = length * (q_b_out // p) * afp

    elif layer_name == "mla_glue":
        # The MLA wrapper's eager copy that writes the rotated query half back
        # into q after rotary_emb, bound as a group in the catalog. Sized as
        # one pass over that half, which is what the copy moves; the latency
        # is measured, this is a stand-in for the byte counts.
        input_size = length * (n_head // p) * qk_rope_dim * afp
        weight_size = 0
        output_size = input_size

    # ----------------- DeepSeek sparse-attention indexer -----------------
    elif layer_name == "indexer_wq_b":
        # ``ReplicatedLinear`` by construction -- the comment in vLLM is
        # literally "no tensor parallel, just replicated".
        idx_q = idx_heads * idx_head_dim
        input_size = length * q_lora_rank * afp
        weight_size = weights("linear", idx_q, q_lora_rank)
        output_size = length * idx_q * afp

    elif layer_name == "indexer_wk_proj":
        # ``wk_weights_proj``: one MergedColumnParallelLinear with
        # ``disable_tp=True``, producing [index_head_dim | index_n_heads] --
        # the index key and the per-head weights -- in a single GEMM. Built
        # with ``quant_config=None`` (``deepseek_v2.py``,
        # ``deepseek_v32/attention.py``), so an FP8 checkpoint keeps it at the
        # floating dtype.
        idx_kw = idx_head_dim + idx_heads
        input_size = length * n_embd * afp
        weight_size = weights("unquantized", idx_kw, n_embd)
        output_size = length * idx_kw * afp

    elif layer_name == "indexer_k_norm":
        # A bare ``nn.LayerNorm``, not RMSNorm, so it carries weight **and**
        # bias.
        input_size = length * idx_head_dim * afp
        weight_size = weights("unquantized", 2, idx_head_dim)
        output_size = length * idx_head_dim * afp

    elif layer_name == "indexer_rope_emb":
        # The indexer's own rope: the rope slice of every index-query head,
        # plus the single MQA index key. Shared instance across layers, so no
        # weight of its own beyond the cos/sin cache, which is not per-layer.
        input_size = (idx_heads + 1) * length * qk_rope_dim * afp
        weight_size = 0
        output_size = input_size

    elif layer_name == "indexer_q_rope_quant":
        # ``fused_indexer_q_rope_quant``: rope on the index queries plus the
        # fp8 quantization they are scored in. Output is 1 byte per element
        # regardless of ``fp``, plus one fp32 scale per 128-element block --
        # the ``quant_block_size`` vLLM hardcodes -- and the fp32 weights.
        idx_q = idx_heads * idx_head_dim
        scales = idx_heads * max(1, idx_head_dim // 128)
        input_size = length * (idx_q + idx_heads) * afp
        weight_size = 0
        output_size = length * (idx_q + scales * 4 + idx_heads * 4)

    elif layer_name == "indexer" and is_m3:
        # The index query matches its independent BF16 index-cache dtype,
        # including when main KV or model weights use another precision.
        # Native top-k output is [tokens, local index heads, topk blocks].
        local_heads = max(1, kv_head // p)
        kv = sum(kv_lens) if kv_lens is not None else (kv_len if kv_len is not None else length)
        input_size = (length * local_heads + kv) * m3_idx_dim * 2
        weight_size = 0
        output_size = length * local_heads * m3_topk_blocks * 4

    elif layer_name == "indexer":
        if not is_mla or any(type(n) is not int or n < 1 for n in
                             (idx_heads, idx_head_dim, idx_topk)):
            raise ValueError("Unknown sparse indexer layout")
        # ``SparseAttnIndexer``: scores every cached index key against this
        # step's fp8 queries and returns the top-k token ids. The read over
        # the KV is what makes it an attention-category layer, and it is the
        # indexer's **own** cache -- fp8 values plus one fp32 scale per
        # 128-element block -- not the MLA latent cache.
        idx_q = idx_heads * idx_head_dim
        idx_cache_per_tok = idx_head_dim + (idx_head_dim // 128) * 4
        kv = kv_len if kv_len is not None else length
        input_size = length * idx_q + kv * idx_cache_per_tok
        weight_size = 0
        output_size = length * idx_topk * 4  # int32 token indices

    elif layer_name == "indexer_glue":
        # Not one tensor: the bucket of eager reshape/copy/index_put work the
        # indexer does around its kernels, bound as a group in the catalog so
        # its measured cost is not silently dropped. Sized as one pass over
        # the index queries, which is what those ops move; the *latency* is
        # measured, this is a stand-in for the byte counts.
        idx_q = idx_heads * idx_head_dim
        input_size = length * idx_q * afp
        weight_size = 0
        output_size = length * idx_q * afp

    # ----------------- MiniMax-M3 block-sparse attention -----------------
    # Shapes read off vLLM's ``models/minimax_m3/nvidia/model.py`` and
    # ``MinimaxM3QKVParallelLinearWithIndexer``.
    elif layer_name == "qk_norm_rope":
        # One fused kernel doing per-head QK-norm, rope, the output gate where
        # the family has one, and the KV-cache write. Serves MiniMax-M3's
        # non-sparse layers and Qwen3.5's full-attention ones. The q_norm and
        # k_norm modules launch no kernel of their own, so this entry is where
        # their parameters live -- ``head_dim`` each. The gate has none: it is
        # fused into the Q half of ``qkv_proj``.
        input_size = length * ((q_out_dim + 2 * kv_dim) // p) * afp
        weight_size = weights("unquantized", 2, head_dim)
        output_size = input_size

    elif layer_name == "sparse_qkv_proj":
        # A single column-parallel GEMM emitting [q | k | v | index_q |
        # index_k]. ``index_q`` has the KV head count and shares ``head_dim``,
        # so it shards exactly like K and V; ``index_k`` is one shared head,
        # **replicated** to every rank.
        fused = ((n_head // p) * head_dim
                 + 2 * (kv_head // p) * head_dim
                 + (kv_head // p) * m3_idx_dim
                 + m3_idx_dim)
        input_size = length * n_embd * afp
        weight_size = weights("linear", fused, n_embd)
        output_size = length * fused * afp

    elif layer_name == "sparse_qk_norm_rope":
        # The same fused kernel on a sparse layer, where it norms four things
        # rather than two: q, k, index_q and index_k. All four are
        # ``MiniMAXGemmaRMSNorm`` over ``head_dim`` (``sparse_index_dim`` is
        # equal to it, which the fused projection asserts), which is why the
        # profiler reports them as one node.
        fused = ((n_head // p) * head_dim
                 + 2 * (kv_head // p) * head_dim
                 + (kv_head // p) * m3_idx_dim
                 + m3_idx_dim)
        input_size = length * fused * afp
        weight_size = weights("unquantized", 1, 2 * head_dim + 2 * m3_idx_dim)
        output_size = input_size

    elif layer_name == "sparse_o_proj":
        # Same shape as ``o_proj``; a separate canonical name only because the
        # profiler must not merge the sparse layers' timing with the others'.
        input_size = length * (q_dim // p) * afp
        weight_size = weights("linear", n_embd, q_dim // p)
        output_size = length * n_embd * afp

    elif layer_name == "sparse_attention":
        # Attention over the selected blocks only, which is what caps the work:
        # at most ``sparse_topk_blocks * sparse_block_size`` keys are read
        # however long the sequence is. The KV *capacity* is unchanged -- every
        # token is still cached -- so this bound belongs to the read, not to
        # ``kv_bytes_per_token_per_layer``.
        kv = kv_len if kv_len is not None else length
        read = min(kv, m3_topk_blocks * m3_block) if m3_block else kv
        if kv_lens is not None:
            read = sum(min(history, m3_topk_blocks * m3_block) for history in kv_lens)
        input_size = ((n_head // p) * length * head_dim * afp
                      + (kv_head // p) * read * head_dim * fp * 2)
        weight_size = 0
        output_size = (n_head // p) * length * head_dim * afp

    # ----------------- Gated DeltaNet (Qwen3.5 / 3.6 / 3.8) -----------------
    # Shapes from vLLM's ``layers/mamba/gdn/qwen_gdn_linear_attn.py``. Each
    # parameter is attributed to exactly one canonical name, because
    # ``get_weight`` sums every name a block emits: the conv weights go to the
    # prefill conv entry and the recurrence's ``dt_bias`` / ``A_log`` to the
    # prefill recurrence, with the decode entries carrying 0 -- they read the
    # same weights, and counting them twice would inflate the block.
    elif layer_name == "gdn_core":
        # Packed operator boundary: qkvz + ba -> gated-normalized value rows.
        # Conv/state intermediates stay inside the scope. Persistent recurrent
        # state capacity is counted separately per sequence, never per token.
        dims = (gdn_k_heads, gdn_v_heads, gdn_k_dim, gdn_v_dim, gdn_conv_kernel)
        if (type(parallel) is not int or parallel <= 0
                or any(type(value) is not int or value <= 0 for value in dims)
                or gdn_k_heads % parallel or gdn_v_heads % parallel):
            raise ValueError("GDN core needs positive dimensions and TP-divisible key/value heads")
        if type(length) is not int or length < 0:
            raise ValueError("GDN core token count must be a nonnegative integer")
        quantization = config.get("quantization_config") or {}
        if quantization.get("quant_method") not in (None, "fp8"):
            raise NotImplementedError(
                "Quantized GDN core needs a verified BA projection sharding contract; "
                "AWQ/GPTQ/INC can replicate BA instead of TP-sharding it")
        activation_fp = afp
        local_v_heads = gdn_v_heads // p
        input_size = length * ((2 * gdn_key_dim + 2 * gdn_value_dim) // p
                               + 2 * local_v_heads) * activation_fp
        # These parameters are not quantized linears: conv/dt_bias/norm use
        # model dtype; A_log explicitly uses float32. Norm scale is replicated.
        weight_size = (gdn_conv_kernel * (gdn_conv_dim // p) * activation_fp
                       + local_v_heads * (activation_fp + 4)
                       + gdn_v_dim * activation_fp)
        output_size = length * (gdn_value_dim // p) * activation_fp

    elif layer_name == "gdn_in_proj":
        # ``in_proj_qkvz`` (hidden -> 2*key_dim + 2*value_dim) and
        # ``in_proj_ba`` (hidden -> 2*num_v_heads), reported by the profiler as
        # one merged node, so this entry carries their **sum**. On Qwen3.8-27B
        # that is 5120->16384 beside 5120->96: a large GEMM and a tiny one,
        # which is why the merged node's mean describes neither and the sum is
        # what the catalog models.
        qkvz = 2 * gdn_key_dim + 2 * gdn_value_dim
        ba = 2 * gdn_v_heads
        input_size = length * n_embd * afp
        weight_size = (weights("linear", qkvz // p, n_embd)
                       + weights("linear", ba // p, n_embd))
        output_size = length * ((qkvz + ba) // p) * afp

    elif layer_name == "gdn_conv_prefill":
        # Depthwise causal conv over the whole chunk. vLLM stores the weight as
        # ``ColumnParallelLinear(conv_kernel_size -> conv_dim)``, built without
        # a quant config.
        input_size = length * (gdn_conv_dim // p) * afp
        weight_size = weights("unquantized", gdn_conv_dim // p, gdn_conv_kernel)
        output_size = length * (gdn_conv_dim // p) * afp

    elif layer_name == "gdn_conv_decode":
        # Same weights as the prefill conv, so no weight of its own here. One
        # step against the rolling conv state.
        input_size = length * (gdn_conv_dim // p) * afp
        weight_size = 0
        output_size = length * (gdn_conv_dim // p) * afp

    elif layer_name in ("gdn_post_conv", "gdn_glue"):
        # ``gdn_post_conv`` is a fused kernel splitting the conv output into
        # q/k/v and applying the gates; ``gdn_glue`` is the block's eager
        # reshape/copy work, bound as a group so its measured cost is not
        # dropped. Neither has parameters; both move one conv-width activation.
        input_size = length * (gdn_conv_dim // p) * afp
        weight_size = 0
        output_size = length * (gdn_conv_dim // p) * afp

    elif layer_name == "gdn_norm":
        # ``RMSNormGated(head_v_dim)`` -- one scale shared across value heads,
        # applied to the recurrence output.
        input_size = length * (gdn_value_dim // p) * afp
        weight_size = weights("unquantized", 1, gdn_v_dim)
        output_size = length * (gdn_value_dim // p) * afp

    elif layer_name == "gdn_out_proj":
        input_size = length * (gdn_value_dim // p) * afp
        weight_size = weights("linear", n_embd, gdn_value_dim // p)
        output_size = length * n_embd * afp

    elif layer_name == "gdn_prefill":
        # ``ChunkGatedDeltaRule``: the chunked scan over the whole prefill.
        # Carries the recurrence's own parameters -- ``dt_bias`` (one per value
        # head) and ``A_log`` (one per value head, fp32) -- which the decode
        # kernels read but must not re-count.
        state = (gdn_v_heads // p) * gdn_v_dim * gdn_k_dim * fp
        input_size = length * (gdn_conv_dim // p) * afp + state
        weight_size = weights("unquantized", 1, gdn_v_heads // p) + (gdn_v_heads // p) * 4
        output_size = length * (gdn_value_dim // p) * afp + state

    elif layer_name in ("gdn_decode", "gdn_decode_mixed"):
        # One recurrent step per sequence. Cost is independent of sequence
        # length -- the state is fixed size, which is the whole point of a
        # linear-attention layer -- so ``length`` here is the decode count.
        state = (gdn_v_heads // p) * gdn_v_dim * gdn_k_dim * fp
        input_size = length * ((gdn_conv_dim // p) * afp + state)
        weight_size = 0
        output_size = length * ((gdn_value_dim // p) * afp + state)

    elif layer_name in ("attn_glue",):
        # The full-attention block's eager glue on a hybrid stack.
        input_size = length * ((q_out_dim + 2 * kv_dim) // p) * afp
        weight_size = 0
        output_size = input_size

    elif layer_name == "block_glue":
        # Eager tensor work the decoder forward does outside any module, on a
        # family whose block leaves some (Phi MoE). It carries no weights and
        # moves the hidden state, so it is sized like a residual-width op.
        input_size = length * n_embd * afp
        weight_size = 0
        output_size = input_size

    elif layer_name == "logit_softcap":
        # ``tanh(x / cap) * cap`` in place over the gathered logits.
        from .communication import dtype_bytes
        input_size = length * vocab_size * dtype_bytes(config.get("head_dtype"), afp)
        weight_size = 0
        output_size = input_size

    elif layer_name == "sampler":
        from .communication import dtype_bytes
        input_size = length * vocab_size * dtype_bytes(config.get("head_dtype"), afp)
        weight_size = 0
        output_size = length * 4  # int32 token IDs

    elif layer_name == "moe":
        # The whole block, matching what the catalog binds: gate, this rank's
        # routed experts, and the shared expert(s). The gate is replicated and
        # unquantized. A shared expert runs on every token beside the routed
        # ones and is a TP-sharded MLP like a dense one, replicated only under
        # sequence-parallel MoE, so it keeps 1/shared_tp of its width (DeepSeek
        # and GLM ship one; families without the field ship none). With expert
        # parallelism off the routed experts are tensor-parallel instead and
        # keep 1/moe_tp of their width.
        shared_split = moe_tp if shared_tp is None else shared_tp
        experts_per_rank = num_local_experts // p
        # Per expert, vLLM holds w13 as two [width, hidden] shards with their
        # own scale rows (``w13_num_shards``) and w2 as [hidden, width].
        expert_width = moe_ffn_dim // moe_tp
        # The shared experts are one MLP of their summed width: a merged
        # gate/up linear and a down linear.
        shared_width = num_shared_experts * (shared_ffn_dim // shared_split)
        input_size = length * n_embd * afp
        router = _router_weight_dtype(model)
        if router is None:
            gate = weights("unquantized", num_local_experts, n_embd)
        else:
            # A model may build its router at a dtype of its own (the
            # catalog's ``router_weight_dtype``): Beam's GateLinear is fp32.
            from .communication import dtype_bytes
            gate = num_local_experts * n_embd * dtype_bytes(router)
        weight_size = (gate  # gate (replicated)
                       + weights("routed_expert", expert_width, n_embd, 2 * experts_per_rank)
                       + weights("routed_expert", n_embd, expert_width, experts_per_rank)
                       + weights("shared_expert", 2 * shared_width, n_embd)
                       + weights("shared_expert", n_embd, shared_width))
        output_size = length * n_embd * afp

    # ----------------- LM Head -----------------
    elif layer_name == "lm_head":
        from .communication import dtype_bytes, vocab_shard_size
        local_vocab = vocab_shard_size(config, p)
        input_size = length * n_embd * afp
        weight_size = weights("unquantized", local_vocab, n_embd)
        output_size = length * local_vocab * dtype_bytes(config.get("head_dtype"), afp)

    # ----------------- MTP (the model's own drafter) -----------------
    # One module per declared MTP layer, run N times per speculative step.
    # Shapes read off live module dumps of all three families -- they agree on
    # the arithmetic and differ only in how the combine projection shards.
    elif layer_name in ("mtp_eh_proj", "mtp_fc"):
        # Concatenates the token embedding with the target's hidden state and
        # projects 2h -> h. ``mtp_eh_proj`` is DeepSeek/GLM's plain nn.Linear
        # and MiniMax-M3's ReplicatedLinear, both **unsharded**; ``mtp_fc`` is
        # Qwen's ColumnParallelLinear, which is sharded. Same math, different
        # divisor -- which is why they are separate names rather than one.
        shard = p if layer_name == "mtp_fc" else 1
        input_size = length * 2 * n_embd * afp
        weight_size = weights("linear", n_embd // shard, 2 * n_embd)
        output_size = length * (n_embd // shard) * afp

    elif layer_name in ("mtp_enorm_hnorm", "mtp_norms"):
        # The norms in front of that projection, reported as one merged node:
        # DeepSeek/GLM's enorm + hnorm (2), Qwen's norm + pre_fc_norm_hidden +
        # pre_fc_norm_embedding (3). Scale-only weights, so the count barely
        # matters, but it is the honest shape.
        count = 2 if layer_name == "mtp_enorm_hnorm" else 3
        input_size = length * n_embd * afp
        weight_size = weights("unquantized", 1, n_embd, count)
        output_size = length * n_embd * afp

    elif layer_name == "mtp_shared_head":
        # DeepSeek/GLM's SharedHead: a norm plus the LM head. Reported under
        # the wrapper, so its size is the pair's.
        input_size = length * n_embd * afp
        weight_size = (weights("unquantized", 1, n_embd)
                       + weights("unquantized", vocab_size // p, n_embd))
        output_size = length * (vocab_size // p) * afp

    elif layer_name == "mtp_glue":
        # Eager elementwise work around the projection -- reshapes and copies,
        # no parameters of its own.
        input_size = length * n_embd * afp
        weight_size = 0
        output_size = length * n_embd * afp

    else:
        raise ValueError(f"No matching layer name {layer_name} found for model {model}.")

    return input_size, weight_size, output_size
