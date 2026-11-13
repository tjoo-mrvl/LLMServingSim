---
title: KV cache & memory
sidebar_position: 3
---

# KV cache & memory

Each `Scheduler` owns a `MemoryModel` that tracks how many bytes of
NPU and CPU (and optionally CXL) memory are in use at any moment.
This is what tells the scheduler when to stop accepting new requests
and what triggers prefix-cache evictions.

> Looking for memory-tier *configuration*? See
> **[Examples → CXL extended memory](/docs/examples/memory-tiers/cxl-memory)**
> for placement rules and
> **[Examples → Prefix caching](/docs/examples/memory-tiers/prefix-caching)**
> for the second-tier pool. This page is the byte-accounting side.

## Memory tiers

```mermaid
flowchart LR
    subgraph NPU["NPU memory (per-instance)"]
        WEIGHTS[Weights<br/>per-rank]
        ACTIVE[Active KV<br/>blocks]
        NPUCACHE[Prefix<br/>cache - tier 1]
    end
    subgraph CPU["CPU memory (per-node)"]
        CPUPOOL[Prefix pool<br/>tier 2]
        CPUKV[Spilled<br/>KV blocks]
    end
    subgraph CXL["CXL memory (per-node, optional)"]
        CXLW[Placed<br/>weights]
        CXLPOOL[Prefix pool<br/>tier 2]
    end
    NPUCACHE -->|"evict"| CPUPOOL
    NPUCACHE -.->|"evict (CXL pool)"| CXLPOOL
    ACTIVE -->|"swap-out"| CPUKV
    CPUPOOL -->|"hit"| NPUCACHE
    CXLW -.->|"weight load"| WEIGHTS
```

Three tiers, each represented by a separate counter on the
`MemoryModel`:

| Tier | Object | Capacity from | Holds |
| --- | --- | --- | --- |
| **NPU** | `npu_used` | `npu_mem.mem_size` × `num_npus` | Weights (per-rank), active KV cache, NPU prefix cache |
| **CPU** | `cpu_used` | `cpu_mem.mem_size` (per node) | CPU prefix pool, evicted KV blocks, model weight staging |
| **CXL** *(optional)* | `cxl_used[device_id]` | `cxl_mem.mem_size` × `num_devices` | CXL-resident weights / KV / prefix pool depending on placement |

Capacity comes from the cluster config; usage is tracked at runtime.
Exceeding capacity at startup (e.g., `weight_per_gpu > npu_mem`) is
a fatal error. Exceeding it at runtime triggers eviction (for the
prefix cache) or scheduler back-pressure (for active KV).

## What's in NPU memory

Two big consumers, in this order of priority:

### 1. Model weights (per-GPU)

Computed at scheduler init via
`MemoryModel.get_weight()`. The size is the model's full parameter
count divided by `tp_size` (and for MoE: routed experts further divided by
`ep_size`), times each tensor's stored byte size:

```
weight_bytes_per_gpu ≈ sum over tensors (
    payload: rows × cols × element_bits / 8
    + scales: ceil(rows / group_rows) × ceil(cols / group_cols) × scale_bytes
)
```

Each tensor is one rank's shard: dense layers divided by `tp_size`, routed
experts by `ep_size`. Its format comes from the role vLLM gives the layer
(`memory_model.weight_formats`):

| Checkpoint | Linears and shared experts | Routed experts |
| --- | --- | --- |
| Unquantized | floating dtype (`torch_dtype` / `dtype`) | floating dtype |
| `quant_method: fp8` (vLLM's `Fp8Config`) | FP8, one fp32 scale per `weight_block_size` block (one per tensor without a block size) | the same, or MXFP4 with `store_dtype: mxfp4` |
| DeepSeek-V4, `quant_method: fp8` (vLLM's `DeepseekV4FP8Config`) | FP8 block; scales are 1-byte e8m0 with FP4 experts | `expert_dtype` (default `fp4`): MXFP4, 4-bit values plus one 1-byte scale per 32; or `fp8`, FP8 block with fp32 scales |
| `quant_method: compressed-tensors`, per-channel FP8 weights with dynamic per-token FP8 activations (vLLM's `CompressedTensorsW8A8Fp8`) | FP8, one fp32 scale per output row of the rank's shard (`[out, 1]`) | the same per row: `[E, 2I, 1]` and `[E, H, 1]` |

- The layers vLLM never quantizes — embeddings, the LM head, norms, the MoE
  router gate, and linears it builds without a quant config, such as
  DeepSeek-V3.2's indexer key projection — keep the floating dtype:
  DeepSeek-R1's fp8 checkpoint stores them in bf16. A model that builds its
  router at a dtype of its own says so in its catalog (`moe`
  `router_weight_dtype`): Beam's router is fp32.
- A config declaring no floating dtype is sized at bf16, as vLLM resolves it
  on Ampere and newer GPUs: its float32 fallback is downcast to the
  platform's first supported dtype. Beam-1.0-501B-A23B-FP8 ships such a
  config.
- A compressed-tensors `ignore` list may only leave unquantized what is sized
  that way anyway: the LM head, the token embedding and the MoE router gate.
  Each entry is matched as vLLM matches it (exactly, or `re.match` after
  `re:`) against standard module paths, and one that names a projection or
  that the simulator cannot place is refused.
- A shared expert is a TP-sharded MLP whatever the expert parallelism, so it
  is divided by `tp_size`; only sequence-parallel MoE replicates it. That is
  TP > 1 inside a DP > 1 group whose catalog declares `sequence_parallel:
  true` (DeepSeek-R1 at TP8 × DP2 holds 43.54 GiB per GPU, its shared expert
  whole); a MoE catalog without the flag is refused at that deployment.
- An MLA layer also holds the `W_UK` / `W_UV` copies vLLM derives from
  `kv_b_proj` at the floating dtype for the absorbed decode path, beside
  `kv_b_proj` itself.

Any other quantization is refused at startup rather than sized as bf16:
another `quant_method` (MXFP4, NVFP4, AWQ, GPTQ, ...), another
compressed-tensors scheme (per-tensor or block scales, integer, 4-bit or
static activations), or an `fp8` ignore list (`ignored_layers` /
`modules_to_not_convert`), which names modules by path and cannot be mapped
onto these roles. Kimi-K3's MXFP4 compressed-tensors checkpoint is not sized
here: it runs only through its native duration-only trace replay, which
sizes weights from the observed native layouts.

DeepSeek-R1 at TP8/EP8 comes to 79.53 GiB per GPU this way, 19.7 MiB of it
block scales. Beam-1.0-501B-A23B-FP8's formulas count 501.27B parameters, its
published size, and come to 58.83 GiB per GPU at TP8/EP8 and 59.04 GiB at TP8
with expert parallelism off, where every GPU keeps a `w2` scale row for every
expert.

`get_weight()` gets this total by **walking the architecture yaml's
blocks and the checkpoint's own per-layer composition**, summing
`calculate_sizes()` over every canonical layer each decoder layer emits. So a
heterogeneous stack is weighed layer by layer: DeepSeek-V3.2's first three
layers carry a dense MLP and its other 58 carry 256 experts. It is one built
weight per distinct block *shape*, not per layer, so the walk stays cheap.

Some layers carry parameters that a Llama-shaped block has nowhere to put —
MLA's `mla_qkv_a_proj` is replicated rather than sharded, its `q_b_proj` and
`kv_b_proj` read low-rank latents, and DeepSeek's sparse indexer adds three
more projections. That is why the weight is read from the catalog rather than
from a fixed list of six layer names.

The catalog also decides which row carries `kv_b_proj`. vLLM 0.31 calls
`q_b_proj` in the MLA wrapper on every step but `kv_b_proj` only inside
`MLAAttention`, for prefill. The DeepSeek-V3/R1 catalog therefore binds
`q_b_proj` alone as `mla_q_b_proj`, and the `attention` row carries
`kv_b_proj`'s weight. The DeepSeek-V3.2 and GLM-5 catalog keeps vLLM 0.28's
merged `mla_b_proj` row for both. The total is the same either way.

:::tip[Check a new family against its published parameter count]
It is the one number that catches a wrong tensor shape anywhere in the stack,
and it is public. Counting the parameters in the size formulas over
DeepSeek-V3.2-Exp's layer composition gives 671.878B; subtracting the sparse
indexer's 0.852B leaves 671.026B, which is DeepSeek-V3's published 671B — and
the difference is exactly what V3.2 adds over V3. Count parameters, not the
stored bytes `get_weight()` returns: those size the unquantized layers at two
bytes and add MLA's derived decode copies, which are not parameters.
:::

This bytes amount is reserved on every NPU at startup and never
freed. If `weight_per_gpu > npu_mem.mem_size`, the simulator exits
with a clear error message, the typical fix is to bump `tp_size`,
add CXL placement rules, or pick a smaller model.

### 2. Active KV cache

Per-request KV cache, tracked at block granularity. The block size
is `--block-size` tokens (the profiled per-TP value when omitted, else a
fallback of 16 for bundles without that metadata):

```
bytes_per_block = (
    2                                         # K and V
    * num_layers
    * num_key_value_heads
    * head_dim
    * block_size
    * kv_fp
) / num_npus                                  # = tp_size * pp_size
```

The divisor is `num_npus`, i.e. **`tp_size * pp_size`**, not `tp_size`
alone (`MemoryModel.get_kv()`). Both factors belong there: KV per layer
shards across TP ranks, and the layers themselves are split across PP
stages, so a rank in a `tp=2 x pp=2` instance holds a quarter of the
model's KV, not a half.

Note also that `head_dim` is read explicitly from the model config, not
derived — see **[Model config](/docs/reference/model-config)**. On Qwen3
`hidden_size / num_attention_heads` gives the wrong answer.

### KV is not one shape

That formula is grouped-query attention, and it is what most families use. It
is not universal, and `kv_bytes_per_token_per_layer()` resolves which shape a
layer has from the checkpoint:

| Attention | Bytes per token per layer | Sharded by TP? |
| --- | --- | --- |
| GQA | `2 * num_key_value_heads * head_dim * kv_fp` | yes |
| **MLA** (DeepSeek-V3.2, GLM-5) | `(kv_lora_rank + qk_rope_head_dim) * kv_fp` — one latent, no separate V | **no** — `num_kv_heads` is 1, so every TP rank holds the same bytes |
| **+ sparse indexer** (the same two) | plus `index_head_dim + index_head_dim/128 * 4` — a **second** cache beside the latent, fp8 keys with one fp32 scale per 128 elements | no |
| **Linear attention** (Qwen3.5/3.8 gated DeltaNet) | 0 — its state is fixed *per sequence*, not per token | n/a |

A model has the MLA shape when vLLM 0.31 serves it with MLA (`use_mla`): its
text model type is on vLLM's MLA list, the model is causal, and the config
declares `kv_lora_rank`. Where vLLM's rule and `kv_lora_rank` disagree, the
model is refused at startup, because neither formula fits it:

- DeepSeek-V4, which vLLM serves with MLA but whose config has no
  `kv_lora_rank`: its compressed, windowed and indexer caches are not modelled.
- A `kv_lora_rank` under a model type vLLM does not serve with MLA, or on a
  non-causal model. Either the MLA list the simulator copies from vLLM is
  missing that family, or vLLM caches per-head K and V of the up-projected
  heads (MiniCPM3), which the grouped-query formula does not size.

A cache TP does not divide is still split by pipeline stage: vLLM builds only
a stage's own layers, so a GPU holds only their caches. `get_kv()` charges the
replicated caches of the fullest stage — `ceil(num_layers / pp_size)`
contiguous layers, the heaviest such window, as `get_weight()` charges
weights — plus the drafter's layers, which the last stage carries. DeepSeek-R1
at TP1/PP8 holds 9,216 bytes per token per GPU (8 of its 61 layers), not
70,272.

These are the ordinary simulator's capacity formulas. New native DeepSeek-V3.2
tables record a packed 656+132-byte cache per token per layer, which this
historical capacity model does not admit. Their explicit duration replay,
and Kimi's contextual replay, do not establish scheduler capacity or memory
traffic. See [native trace boundaries](../trace-generation#native-dsa-duration-replay).

The MLA row is the reason this matters rather than being a detail: sizing
DeepSeek-V3.2 with the GQA formula reads 1,748,992 bytes per token where it
actually caches 78,324, a 22x overstatement of the thing that decides how many
requests fit.

### Sliding-window layers: KV cache groups

A model whose `layer_types` mix `full_attention` with `sliding_attention`,
and whose config declares `sliding_window`, runs vLLM 0.33's hybrid KV cache
manager (`HybridKVCacheManager`). A sliding layer reads only its last
`sliding_window` keys, so vLLM stops holding blocks below that window, and the
simulator does the same.

- **Groups.** As vLLM's `_get_kv_cache_groups_uniform_page_size` does, layers
  of each type form one bucket. The group size is the smallest bucket, or the
  largest when that is under 1.5x the smallest, and a bucket of `n` groups
  splits as `layers[i::n]`. Beam-1.0's 9 full and 43 sliding layers become one
  full group of 9 and five sliding groups of 9, 9, 9, 8 and 8.
- **One pool.** Every group draws blocks from the same pool. A block holds
  the largest group's pages: `group size x block_size x` per-layer bytes per
  token on the rank, so a Beam block at TP8 with an FP8 cache is 9 x 4,096
  bytes.
- **Per-group block lists.** Each group keeps a positional block list. A full
  group holds a block for every `block_size` tokens. A sliding group frees, at
  each allocation, the blocks wholly below `processed - sliding_window + 1`,
  where `processed` excludes tokens still in flight (`num_in_flight_tokens`),
  because an in-flight step still reads them. Freed blocks keep their hashes
  until evicted.
- **Admission.** The full-sequence gate (`--reserve-full-isl`) caps each
  sliding group at vLLM's `max_admission_blocks_per_request`:
  `cdiv(min(sliding_window - 1 + in-flight tokens, max_model_len), block_size)
  + 1`. The in-flight tokens are `max_num_batched_tokens` per concurrent
  batch, two with async scheduling, and `max_model_len` is the config's.
- **Prefix hits.** A hit must suit every group. The full groups give the
  longest cached prefix. Within it, the sliding groups need the
  `cdiv(sliding_window - 1, block_size)` blocks just before the hit point
  cached in all of them. Blocks below the window resume as nulls. Only full
  blocks are indexed, so vLLM 0.33's partial-block hits are not modelled.

The manager models one engine's NPU cache. Pipeline parallelism, P/D
disaggregation, `--prefix-storage CPU`/`CXL`, speculative decoding and attention
offloading are refused at startup for such a model. Models without sliding
layers keep the single block table above.

### 3. Per-sequence layer state

A linear-attention layer caches nothing per token, but it does hold a fixed
state for as long as the sequence lives — a rolling convolution state plus a
recurrent state. Their size does not depend on the sequence length, which is
why the layer's *cost* does not either, and it is not small:

```
conv_state = (2*key_head_dim*num_key_heads + value_head_dim*num_value_heads)
             * (conv_kernel_dim - 1)
ssm_state  = num_value_heads * value_head_dim * key_head_dim
```

The two do **not** share a dtype. The conv state follows
`mamba_cache_dtype` (`auto` → the weight dtype) and the recurrent state
follows `mamba_ssm_dtype` (`auto` → the *conv* dtype, not the weight dtype),
which is vLLM's `MambaStateDtypeCalculator._mamba_state_dtype`. Qwen3.8-27B
declares `mamba_ssm_dtype: float32`, so its recurrent state is 4 bytes per
element against the conv state's 2 — and it is the large half, 786,432 elements
per layer against 30,720. That comes to 3.21 MB per sequence per layer, and 48
of its 64 layers are gated DeltaNet: **153.9 MB per concurrent sequence**. Its
KV per token is 65,536 bytes, from the 16 full-attention layers only.

So it bounds **concurrency** the way a KV cache bounds context.

#### It is counted in pages, not in bytes

vLLM raises the attention block size until one attention page covers one mamba
page, then pads the mamba page up to it. The block size you pass is the
**floor and the alignment unit**, not the answer:

```
alignment             = max(min(backend supported block sizes),
                            cache_config.block_size)
attn_block_size       = alignment * cdiv(mamba_page_size,
                                         alignment * attn_page_size_1_token)
mamba_page_size_padded = attn_page_size
```

so a layer's whole state occupies **exactly one page** and the padding is
really allocated. On Qwen3.8-27B the mamba page is 3,207,168 bytes against an
attention page of 3,211,264 at `block_size 784` — and that is where 784 comes
from: `16 * cdiv(3,207,168, 16 * 4,096) = 784`, starting from vLLM's default
`--block-size 16`. Start from 64 instead and the answer is 832, because the
alignment is `max(backend minimum, your value)`. That is why the block size is
read out of the profile bundle rather than recomputed — the bundle records the
value the latencies were actually measured at, per TP degree
(`engine_resolved.per_tp[tp]`). The older dense bundles predate the field and
fall back to 16.

How many pages per layer is `MambaSpec.max_memory_usage_bytes`, and it depends
on the cache mode:

| `mamba_cache_mode` | Pages per mamba layer | When |
| --- | --- | --- |
| `none` | `1 + N` | prefix caching **off** |
| `align` | `2 + N` | prefix caching **on** — the default |
| `all` | `cdiv(max_model_len, block_size)` | opt-in, not modelled |

`align` holds two because one page carries the state being written this step
and the other the last checkpoint committed at a block boundary — which is what
a later prefix hit resumes from. `N` is `--num-speculative-tokens`, one extra
page per draft token, and it also **widens the conv state itself**
(`conv_kernel_size - 1 + N`).

On Qwen3.8-27B at `block_size 784` that is 48 layers × 2 pages = 96 pages, or
**6 pool blocks per request** with prefix caching on against 3 with it off.
Charging one page per layer — the caching-off figure — understated the default
configuration by exactly 2x.

Those blocks live in a separate list from the token blocks, because the token
list is positional — block `i` backs tokens `[i*block_size, (i+1)*block_size)`
— and a state block backs no tokens, so nothing may hash or index it.

Models whose layers all cache per token charge 0 here, which is every family
except the gated-DeltaNet hybrids.

### 4. The drafter's own KV cache

With `--num-speculative-tokens` on, a model that drafts with itself runs MTP
modules, and an MTP module wraps a **real decoder layer**
(`DeepseekV2DecoderLayer`, `Glm4DecoderLayer`, `MiniMaxM3DecoderLayer`,
`Qwen3_5DecoderLayer`), so it publishes a KV cache spec of its own and vLLM
allocates for it:

| Model | MTP modules | Extra bytes per token |
| --- | --- | --- |
| DeepSeek-V3.2-Exp | 1 | +1.6% |
| MiniMax-M3 | 7 | +11.7% |
| Qwen3.8-27B | 1 | +6.2% |

Which block that decoder layer is comes from the catalog's
`mtp.decoder_block`, not from the checkpoint, because each family's MTP module
**forces** it in vLLM's own source: DeepSeek/GLM build at layer index
`num_hidden_layers`, Qwen3.5 passes `layer_type="full_attention"` explicitly,
MiniMax-M3 passes `force_sparse_attn=True, force_moe=True`. So a *hybrid's*
drafter carries a KV cache but no recurrent state (Qwen's forced
full-attention), while M3's carries the sparse indexer's side cache too. That
forcing is also why Qwen3.8's 6.2% is larger than DeepSeek's 1.6% despite both
having one module: only 16 of Qwen3.8's 64 layers cache per token, so one more
full-attention layer is 1/16.

Where `kv_fp` is:

- 2 bytes for `bfloat16` / `float16` — the checkpoint's floating dtype
  (`torch_dtype` / `dtype`), which the KV cache inherits unless the config
  says otherwise; 4 for `float32`. On a quantized checkpoint that is the
  activation dtype, not the quantized weight dtype: DeepSeek-R1's fp8
  weights keep a bf16 cache. Sparse-MLA models (`index_topk`, DeepSeek-V3.2
  and GLM-5) are the exception and keep the weight dtype, because vLLM picks
  their cache format per attention backend.
- **1 byte when the checkpoint declares an fp8 KV cache**
  (`quantization_config.kv_cache_scheme` or `kv_cache_quant_algo`),
  which halves KV memory against
  a 16-bit weight dtype.

How many blocks exist is fixed at startup, the way vLLM sizes its cache:

```
requested   = npu_mem.mem_size * npu_mem.mem_util      # per rank
kv_bytes    = requested - model weight
num_blocks  = kv_bytes / bytes_per_block
```

`npu_mem.mem_util` defaults to `--npu-memory-utilization` (`0.9`), the
analogue of vLLM's `--gpu-memory-utilization`. vLLM additionally subtracts
its activation peak and CUDA context, which the simulator does not model,
so this capacity is an **upper bound** on vLLM's at the same fraction. The
run prints the resulting figure per instance under **KV Cache
Initialization** at startup:

```
  • Instance [0] : 585248 tokens / 36578 blocks (71.44 GiB/rank at util 0.90)
```

:::caution[Calibrate `mem_util` when the KV cache is the binding constraint]
`mem_util` only changes behaviour once a run actually **saturates** the KV
cache. Below that, the pool never runs out, nothing is preempted, and the
capacity you configured is invisible in the results. On a card with plenty of
headroom the default `0.9` is perfectly fine.

When a run does hit the ceiling, the number matters a great deal — and the
default is not the right one. Because the simulator does not model vLLM's
activation peak or CUDA context, `0.9` here buys noticeably more KV cache than
`0.9` does in vLLM. More cache means less preemption, so the simulated run
finishes early and every latency metric skews with it.

Set it from the measured run in that case. For new runs, use complete
`kv_cache.capacity.per_engine` observations in `meta.json`, matching each
simulator instance to the native DP rank. The raw vLLM 0.31 client block count
sums connected engines; do not use it as one pool or infer an equal division.
See the [capacity metadata contract](/docs/reference/bench-cli#kv-capacity-metadata).
The historical single-engine RTX 4090 reference records:

```json
"kv_cache": { "num_gpu_blocks": 2588, "block_size": 16, "num_kv_tokens": 41408 }
```

Then pick the `mem_util` whose **KV Cache Initialization** line reports that
same block count. The bundled RTX 4090 / Llama-3.1-8B example is exactly this
case — 24 GB, pinned at its ceiling for most of the run — and the matched value
is `0.833919`, not `0.9`:

The refreshed RTXPRO6000 Qwen3-30B example matches the complete READY
observations of 38,256 blocks per DP rank through its instance memory settings.
Llama and Qwen3-32B retain the recorded utilization without claiming a complete
per-engine capacity match. The [validation page](/docs/validation) reports
the canonical results and each example's memory settings.

A new single-engine run (DP 1) records its capacity as `unknown`, but its raw
`kv_cache.num_gpu_blocks` sums exactly one engine, so it is that engine's block
count: match it the same way as the RTX 4090 reference. The run's `memory`
record lists vLLM's own terms for each GPU. vLLM's KV budget is
`requested_memory - total_consumed - peak_activation_memory`. With `mem_size`
equal to the device's total memory, and weights and blocks sized as vLLM sizes
them, the matched `mem_util` sits below vLLM's utilization by what vLLM charges
besides the weights and the KV cache: memory outside PyTorch, buffers that stay
allocated, the activation peak and the CUDA graph estimate. See
[Memory metadata](/docs/reference/bench-cli#memory-metadata).

Inspect preemption and request scheduling when assessing memory pressure.
The simulator heartbeat includes cached-but-free blocks, while vLLM's
`kv_cache_pct` counts pinned blocks; their percentages alone do not establish
whether capacity changes the schedule.
:::

The scheduler takes `ceil(tokens / block_size)` blocks per active request
from the pool's free list, and returns them when the request finishes or is
preempted.

### 5. NPU prefix cache

Not a separate allocation. A block that becomes full is indexed under a
**chained hash** of its tokens, and it keeps that index entry after its
request returns it to the free list — so it is simultaneously reusable and
still findable. A later request whose prefix hashes the same way claims it
back instead of recomputing.

Eviction is therefore a **side effect of allocation**: when the pool hands
out a block from the head of its free list and that block still carries a
hash, the hash is dropped. There is no separate eviction pass and no
"evictable size" to estimate. With `--prefix-storage`, the block also has a
copy on the CPU or CXL tier, so a later request can still find it there.

Full mechanics: **[Prefix caching](./prefix-caching)**.

## What's in CPU / CXL memory

Per-node CPU memory (and per-device CXL memory) hold:

- The shared **second-tier prefix cache** if
  `--enable-prefix-sharing` is on.
- **Spilled KV blocks** from NPU evictions (when offloading is
  enabled).
- **Weights placed there explicitly** via the `placement` field in
  the cluster config (e.g., `"weights": "cxl:0"` for some decoder
  blocks on CXL device 0). See
  **[Examples → CXL memory](/docs/examples/memory-tiers/cxl-memory)**
  for the placement rule syntax.

Unlike NPU memory, CPU/CXL accounting is **per node**, not per
instance. Multiple instances on the same node share the same
`cpu_used` counter.

A host block holds one copy of the instance's KV cache for its tokens,
sized the way vLLM's native offloading stores it. A sharded cache (GQA) is
stored once, split across the ranks. A replicated cache (an MLA latent, a
sparse indexer's keys) is stored once per TP rank that writes it, except for
an MLA cache at TP > 1 and PP 1: vLLM 0.31 writes that layout from TP rank 0
only, so the host holds a single copy, and each GPU's recall loads that copy.
Private and shared pools use the same rule, so instances sharing a pool must
agree on the size.

## How the scheduler uses this

The scheduler does not estimate. It asks the pool, and the pool either
hands over the blocks or reports failure in the same call:

```python
blocks = kv.allocate_slots(request, tokens_to_run_this_step)
if blocks is None:
    ...   # nothing was mutated; the caller decides what to do
```

`num_free_blocks` is exact, so a queued block *is* allocatable. That
all-or-nothing property is what makes the two callers behave differently
and correctly:

- **A running request** that cannot get a block causes a preemption: the
  scheduler drops the tail of its running set, returning that request's
  blocks, and retries.
- **A waiting request** that cannot get a block is simply not admitted this
  step. Admission never preempts, and it stops at the first failure.

Admission also refuses a request whose *whole* sequence would not fit, not
merely its first chunk (`--reserve-full-isl`, on by default, mirroring
vLLM's `scheduler_reserve_full_isl`). Checking only the first chunk lets
chunked prefill admit a request that then grows past capacity, which turns
into a preemption later.

Memory therefore sits at the pool ceiling once a workload has filled it,
rather than oscillating. A block in the free list that still carries a hash
is reusable data, not waste.

## Per-instance vs per-node accounting (gotcha)

The NPU block pool is **per-instance**. Two instances on the same node
have completely separate NPU accounting, even though they're on the same
physical GPU. `npu_used` is derived from the pool rather than tracked
alongside it, so there is exactly one ledger per tier.

`cpu_used` is **per-node**. Two instances on the same node share one
CPU memory budget. If both have spilled prefix blocks to CPU, they
compete for the same `cpu_mem.mem_size` capacity.

This matters for multi-instance configs: `num_instances: 4` with
each instance reserving 60 GB of NPU memory implies each instance
gets its own GPU; but they all share the node's `cpu_mem.mem_size`
GB of host memory.

## Reading memory in the throughput log

The heartbeat block emitted every `--log-interval` simulated seconds
carries one branch per instance and then one per node:

```text
[1.0s] Avg prompt throughput: 9069.0 tokens/s, Avg generation throughput: 224.0 tokens/s
        ├─Running Instance[0]: 9 reqs, Waiting: 0 reqs, Total # 1 NPUs, Each NPU Memory Usage 16486.51 MB (16.771 % Used), Prefix Cache Hit ratio 0.00 %, (0 / 9069)
        └─Node[0]: Total CPU Memory Usage 0.00 MB, 0.000 % Used
```

Reading the memory fields specifically:

- **`Each NPU Memory Usage`** is per rank, in **MB**, and covers weights
  plus active KV plus indexed prefix blocks — the whole `npu_used`
  ledger. The percentage is against `npu_mem.mem_size`, so it tops out
  near `mem_util * 100`, not 100.
- **`Node[i]: Total CPU Memory Usage`** is the node's lower-tier
  total. On a multi-instance node it is followed by each instance's
  share of that total, e.g.
  `(Instance[0]: 61.20 %, Instance[1]: 38.80 %)`.
- With `--prefix-storage CXL` a `CXL[...]` branch is added, one per
  device under `--enable-prefix-sharing` and one per prefix-caching
  instance otherwise.

Full field-by-field reference, including the multi-instance and CXL
variants: **[Reading the output](/docs/simulator/reading-output#heartbeat-block)**.

## Gotchas

1. **OOM at startup** is always a weights-vs-NPU-capacity issue. The
   error message points at exact byte counts; bump `tp_size` or
   reduce model size.
2. **OOM mid-run** is unusual but possible if CXL placement is
   misconfigured. Check the `CXL[...]` branch of the heartbeat block,
   which appears only with `--prefix-storage CXL`.
3. **`block_size` matters for memory granularity, not throughput.**
   Smaller blocks = finer accounting but more overhead per request.
   Default 16 is what vLLM uses.
4. **FP8 KV cache halves the KV byte budget**, but you also need a
   profile bundle for the `*-kvfp8` variant
   (e.g., `bf16-kvfp8`). Without it, the simulator errors out with a
   variant-not-found message.
5. **Weight memory is fixed for the run.** It doesn't grow when you
   add more requests; only KV cache does. The "weight ceiling"
   visible at the top of the throughput log line stays constant.

## What's next

- **[Trace generation](../trace-generation)**: how the latency for
  each iteration is calculated *given* a memory state.
- **[Examples → Prefix caching](/docs/examples/memory-tiers/prefix-caching)**
  and **[CXL memory](/docs/examples/memory-tiers/cxl-memory)**: the
  configuration angle.
