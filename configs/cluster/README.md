# configs/cluster

This directory contains cluster configuration files that define the hardware topology,
instance layout, memory hierarchy, and interconnect parameters for LLMServingSim.

Pass a config file to `python -m serving` via `--cluster-config configs/cluster/{name}.json`.

## Configuration format

```json
{
  "num_nodes": 1,
  "link_bw": 16,
  "link_latency": 0,
  "nodes": [
    {
      "num_instances": 1,
      "cpu_mem": {
        "mem_size": 512,
        "mem_bw": 256,
        "mem_latency": 0
      },
      "instances": [
        {
          "model_name": "Qwen/Qwen3-32B",
          "hardware": "RTXPRO6000",
          "npu_mem": {
            "mem_size": 96,
            "mem_bw": 1597,
            "mem_latency": 0
          },
          "num_npus": 2,
          "tp_size": 2,
          "pd_type": null
        }
      ]
    }
  ]
}
```

### Top-level fields

| Field | Type | Description |
| --- | --- | --- |
| `num_nodes` | Integer | Number of nodes in the cluster |
| `link_bw` | Float or Array<Float> | ASTRA-Sim topology link bandwidth in GiB/s (binary). A scalar is broadcast to all topology dimensions; an array must match the final `npus_count` rank. **Inherited from `profiler/perf/<hw>/hardware.yaml` when omitted** — see below |
| `link_latency` | Float or Array<Float> | ASTRA-Sim topology link latency in ns. A scalar is broadcast to all topology dimensions; an array must match the final `npus_count` rank. **Inherited when omitted** |
| `collective_links` | Object | Optional per-operation `link_bw` / `link_latency` for analytical Ring AllReduce, AllGather and ReduceScatter; missing settings use the common link |

Operation-specific settings preserve tensor sizes and topology. Hardware operation
defaults are inherited only when both common link settings and the operation map
are omitted. An explicit map replaces those defaults, and `{}` disables them.
See the [collective-link reference](../../docs/docs/reference/cluster-config.md#collective-specific-links)
for scalar/per-dimension values, precedence and supported backends. Rebuild
ASTRA-Sim before using these settings.

The RTXPRO6000 Qwen3-32B and Qwen3-30B configs under `bench/examples/` omit
`link_bw`, `link_latency` and `collective_links` to use the measured operation
defaults directly. No per-model bandwidth or extra enable flag is required.
Their canonical example configs also set the target V2 graph policy and
capture grid explicitly. Qwen3-30B's instance memory fractions reproduce the
recorded per-engine KV blocks; its benchmark metadata keeps the original
engine utilization. These example settings do not replace the explicit
topology assumptions in the general scenarios in this directory.

### Per-node fields

| Field | Type | Description |
| --- | --- | --- |
| `num_instances` | Integer | Number of instances on this node |
| `cpu_mem.mem_size` | Float | CPU memory capacity in GiB |
| `cpu_mem.mem_bw` | Float | CPU memory bandwidth in GB/s |
| `cpu_mem.mem_latency` | Float | CPU memory latency in ns |

### Per-instance fields

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `model_name` | String | Yes | HuggingFace model identifier (must match `configs/model/`) |
| `hardware` | String | Yes | Hardware name matching `profiler/perf/{hardware}/` |
| `npu_mem` | Object | No | NPU memory config (`mem_size` in GiB, `mem_bw` in GB/s, `mem_latency` in ns; optional `mem_util`, see below). **`mem_size` / `mem_bw` / `mem_latency` are inherited from `hardware.yaml` when omitted**; `mem_util` is a calibration knob and is not |
| `pd_type` | String/null | Yes | `"prefill"`, `"decode"`, or `null` for combined |
| `num_npus` | Integer | * | Total GPUs for this instance (inferred from `tp_size * pp_size` if omitted) |
| `tp_size` | Integer | * | Tensor parallel degree (inferred from `num_npus // pp_size` if omitted) |
| `pp_size` | Integer | No | Pipeline parallel degree (default: 1) |
| `ep_size` | Integer | No | Expert parallel degree (default: `tp_size` for MoE, 1 for dense). `1` at `tp_size > 1` without `dp_group` is expert parallelism off: every rank holds every expert at `1/tp_size` width, which needs a native table acquired with `--ep 1` |
| `dp_group` | String/null | No | DP group ID. Instances with the same string form one data-parallel group, wave-synchronized per iteration; for MoE they also share experts across the group |
| `cudagraph` | Object | No | Target forward graph mode and capture grid; applies to independent instances as well as DP members. See the [graph contract](../../docs/docs/reference/cluster-config.md#cuda-graph-contract) |
| `max_num_seqs` | Integer | No | Per-instance override for `--max-num-seqs` (`0` = unlimited) |
| `max_num_batched_tokens` | Integer | No | Per-instance override for `--max-num-batched-tokens` (`0` = capped at the model's `max_position_embeddings`, see below) |
| `long_prefill_token_threshold` | Integer | No | Per-instance override for `--long-prefill-token-threshold` |
| `block_size` | Integer | No | Per-instance override for `--block-size` |
| `enable_chunked_prefill` | Boolean | No | Per-instance override for `--enable-chunked-prefill` |
| `enable_prefix_caching` | Boolean | No | Per-instance override for `--enable-prefix-caching` |
| `npu_mem.mem_util` | Float | No | Fraction of `npu_mem.mem_size` an instance may use for weights plus KV cache. Per-instance override for `--npu-memory-utilization` (default `0.9`) |
| `reserve_full_isl` | Boolean | No | Admit only if the request's whole sequence fits, not just its first chunk. Per-instance override for `--reserve-full-isl` (default on) |
| `async_scheduling` | Boolean | No | Compose the next batch while the current one runs. Per-instance override for `--async-scheduling` (default on) |
| `num_speculative_tokens` | Integer | No | Per-instance draft count; requires matching query-length and drafter coverage |
| `spec_acceptance_rate` | Float/null | No | Per-instance acceptance-rate override; null uses a matching entry in `configs/spec_decode.json`, or raises if speculation is requested without one |
| `spec_acceptance_policy` | String | No | Per-instance `FIXED`, `DECAY` or `CUSTOM` acceptance policy |
| `enable_local_offloading` | Boolean | No | Per-instance override for `--enable-local-offloading` |
| `enable_attn_offloading` | Boolean | No | Per-instance override for `--enable-attn-offloading` |
| `enable_sub_batch_interleaving` | Boolean | No | Per-instance override for `--enable-sub-batch-interleaving` |
| `enable_block_copy` | Boolean | No | Per-instance override for `--enable-block-copy`. Reuses a block's built rows across layers of the same shape; a generation-speed knob, not a trace-content one |

\* At least one of `num_npus` or `tp_size` must be provided. The other is inferred.

### Per-instance runtime overrides

The runtime fields listed above (`max_num_seqs`, `max_num_batched_tokens`, etc.) support **per-instance overrides** in the cluster config. This enables heterogeneous deployments where different instances in the same cluster use different scheduler limits. `cudagraph` is a config-only object, not a CLI override.

**Precedence rule:**

```text
per-instance value (from cluster config) > global CLI value (from --flag)
```

For each field, the runtime reads `instance.get("<field>", args.<field>)` — if the field is present in the cluster config, it takes precedence; otherwise the global CLI value is used.

**Unlimited semantics:**
Setting either batching limit to `0` maps it to infinity via the `_runtime_limit` helper:

- `max_num_seqs: 0` → no limit on concurrent sequences
- `max_num_batched_tokens: 0` → **not** actually unbounded. The scheduler then takes
  `min(max_num_batched_tokens, max_position_embeddings)`, so the effective budget is the
  model's context length from its `configs/model/` entry (4096 on
  `microsoft/Phi-mini-MoE-instruct`, not infinity).

`long_prefill_token_threshold: 0` means *disabled* (no per-request cap), matching the CLI
flag — it is not an "unlimited" sentinel.

**Dtypes are not overridable.** There is no `dtype` or `kv_cache_dtype` field
and no CLI flag below it: a modern checkpoint carries five cache dtypes decided
in four different places, so every one is read from the model config. The
weight dtype still picks the profile variant folder, so
`profiler/perf/{hardware}/{model}/{variant}/tp{N}/` must exist — but the folder
name follows from the config alone, so a missing bundle means *profile this
model*. Serving two precisions of one model is two **model configs**.

> **Calibrate `mem_util` when the KV cache saturates.** It sizes the KV cache,
> and that only affects results once a run actually fills it — below the
> ceiling nothing is preempted and the capacity is invisible, so the default
> `0.9` is fine. When a run does hit the ceiling the default is wrong: the
> simulator does not model vLLM's activation peak or CUDA context, so `0.9`
> here buys more KV cache than `0.9` does in vLLM. Read
> each rank's complete `kv_cache.capacity.per_engine` observation from a new
> bench run's `meta.json` and match its instance's startup block count through
> `mem_util`. Do not treat a DP frontend aggregate as one pool. Historical
> single-engine references retain `kv_cache.num_gpu_blocks`.
> On the bundled RTX 4090 example, `mem_util: 0.833919` matches the recorded
> capacity of 2,588 blocks. A new single-engine run (DP 1) records its capacity
> as `unknown`; its raw `kv_cache.num_gpu_blocks` sums that one engine, so match
> it the same way. The run's `memory` record (vLLM's own terms for each GPU)
> shows what the matched value absorbs besides the weights: memory outside
> PyTorch, the activation peak and the CUDA graph estimate. The
> `saturated_sliding` scenario is matched the same way: `0.467870044` gives the
> 16,384 blocks vLLM 0.33 held for Beam-1.0-6L16E on an A10G with
> `--kv-cache-memory-bytes` of 1 GiB.

**`npu_mem.mem_util` is the nested CLI override.** The other runtime overrides are plain instance keys;
`mem_util` lives inside `npu_mem` because its only job is to scale `mem_size`. It must be a
number in `(0, 1]` — a fraction, so `0.9`, never `90`. The default `0.9` is vLLM 0.19's
`gpu_memory_utilization`; vLLM 0.20 and later default to `0.92`, so a config for a deployment
on those versions should state `mem_util: 0.92`, as the RTXPRO6000 Llama-3.1-8B and Qwen3-32B
examples and the DeepSeek-R1 configs do, unless it is matched to a measured run as above.

**Validation gates:**

- `enable_sub_batch_interleaving: true` requires `enable_attn_offloading: true`
- `enable_sub_batch_interleaving: true` requires `pp_size == 1`: an interleaved trace leaves
  both sub-batches mid-block at every stage edge, so a pipeline stage has no single hidden
  state to pass on

Both are enforced at config load time, against the *effective* values — so inheriting
`--enable-sub-batch-interleaving` from the CLI onto an instance that locally sets
`enable_attn_offloading: false` fails just the same.

**Example: heterogeneous P/D instances**

`single_node_pd_per_instance_config.json` gives the prefill instance a tight
concurrency and a large token budget, and the decode instance the reverse
(hardware fields elided):

```json
{
  "instances": [
    {
      "pd_type": "prefill",
      "tp_size": 1,
      "max_num_seqs": 32,
      "max_num_batched_tokens": 8192,
      "long_prefill_token_threshold": 2048,
      "enable_chunked_prefill": true,
      "block_size": 16
    },
    {
      "pd_type": "decode",
      "tp_size": 1,
      "max_num_seqs": 256,
      "max_num_batched_tokens": 256,
      "enable_chunked_prefill": true,
      "block_size": 16
    }
  ]
}
```

`single_node_heterogeneous.json` is the Qwen3-32B / TP=2 variant, and it does
use `max_num_batched_tokens: 0` plus `enable_chunked_prefill: false` on the
decode instance.

### Hardware facts are inherited from the measured bundle

A cluster config separates deployment choices from hardware parameters.
Both remain explicit user inputs when describing a hypothetical system:

| Fields | Meaning |
| --- | --- |
| `tp_size`, `num_npus`, `mem_util`, `dp_group`, `pd_type` | what you want to simulate |
| `link_bw`, `link_latency`, `npu_mem.mem_size/mem_bw/mem_latency` | what the hardware actually is |

`python -m profiler hardware --hardware <hw>` writes device specifications,
measured NCCL links and explicitly identified assumptions to
`profiler/perf/<hw>/hardware.yaml`. A config that **omits** these keys inherits
the available defaults; not every default is a measured quantity. Every
inherited value is logged with its provenance:

```text
[HardwareDefaults] INFO  link_bw = 16.37 for RTXPRO6000 (inherited from hardware.yaml, measured)
[HardwareDefaults] INFO  link_latency = 16100 for RTXPRO6000 (inherited from hardware.yaml, measured)
[HardwareDefaults] INFO  npu_mem.mem_bw = 1597.6 for RTXPRO6000 (inherited from hardware.yaml, spec)
[HardwareDefaults] INFO  npu_mem.mem_latency = 0 for RTXPRO6000 (inherited from hardware.yaml, assumed)
```

`measured` / `spec` / `assumed` tells you whether a number came from a
benchmark, a device query, or an assumption. The log above is an example, not
a current calibration recommendation. Network `link_bw` is binary GiB/s;
`npu_mem.mem_bw` is decimal GB/s and also controls ASTRA's local reduction
cost. Measured BW and latency are effective parameters under the profiler's
[Ring calibration contract](../../docs/docs/profiler/adding-hardware.md#calibration-contract).
Check its assumptions and residuals before using the pair with another
topology, rank count or local-memory setting.

Three rules:

1. **An explicit value always wins**, with no warning. Describing an 8-GPU
   NVLink node you do not own is the point of the simulator, so
   `"link_bw": 900` is never second-guessed.
2. **A gap is filled from the bundle** and logged.
3. **A gap with nothing to fill it raises.** If the interconnect was never
   measured for that hardware, no number is defensible and the config has to
   say what it wants. `RTX4090` is the worked example: the card is gone, its
   `hardware.yaml` carries `measured: null`, and
   `bench/examples/RTX4090/Llama-3.1-8B/config.json` keeps `link_bw` and
   `link_latency` explicitly — where you can see they are the author's choice.

`link_bw` / `link_latency` are cluster-level while `hardware` is per-instance,
so they are inherited only when every instance shares one hardware label. A
cluster mixing two card types has a link that is neither one's intra-node
measurement, and it raises rather than copying one.

### Parallelism rules

- `num_npus = tp_size * pp_size`
- TP and EP share the same GPUs: non-MoE layers use TP (ALLREDUCE), MoE layers use EP
  (an all-to-all, emitted as ALLGATHER + REDUCESCATTER — vLLM's default backend)
- DP is achieved via multiple instances with the same `dp_group`
- Without `dp_group`: `ep_size <= tp_size`
- For MoE models: `ep_size` must divide `num_local_experts`
- All members of a `dp_group` must agree on `tp_size`, `pp_size` and `ep_size`
- For a **MoE** model in a `dp_group`, `ep_size` is the total EP degree across
  the group, so it must be divisible by the group size, and
  `ep_size / dp_group_size <= tp_size`. For a **dense** model `ep_size` is not a
  degree to spread over the group (there are no experts to shard), so neither
  check applies and plain data parallelism works — see
  `single_node_dp_instance.json`

### DP topology

When `dp_group` is set, `config_builder.py` generates a multi-dimensional
ASTRA-Sim topology, innermost dimension first: `[tp_size, dp_group_size]`, or
`[tp_size, pp_size, dp_group_size]` when `pp_size > 1`. This mirrors vLLM's rank
layout (`all_ranks.reshape(-1, dp, pp, pcp, tp)`); `pp_size` is omitted when it
is 1 so existing DP+TP configs keep their 2-D topology. Collectives are routed
per dimension via `involved_dim`: TP-ALLREDUCE on the TP dim only, and EP on the
DP and TP dims but never PP (vLLM's EP group pins the pipeline stage). All
instances in a DP group share one ASTRA-Sim process with wave-synchronized
scheduling. MoE expert weights are sharded by `ep_size` (each instance holds
`num_local_experts // ep_size` experts), or, with `ep_size: 1` at TP > 1, by TP
(every expert at `1/tp_size` width).

### Optional fields

| Field | Scope | Type | Description |
| --- | --- | --- | --- |
| `placement` | instance | Object | Per-layer placement rules. `default` / `blocks[]` / `layers{}`, each taking `weights`, `kv_loc`, `kv_evict_loc` — one of `npu` / `cpu` / `cxl:<id>`. Full schema on the [website](https://llmservingsim.ai/docs/reference/cluster-config) |
| `power` | node | Object | Power model config (NPU idle/standby/active, CPU, DRAM, link, NIC, storage) |
| `cxl_mem` | top-level | Object | CXL memory expansion parameters (`mem_size`, `mem_bw`, `mem_latency`, `num_devices`) |
| `pim_config` | node cpu_mem | String | Name of a PIM device config in `configs/pim/` |

## Provided configurations

The four modern families are served on many devices, and the PP degrees below
are the **smallest that fit**, not knobs chosen for variety: DeepSeek-V3.2 is
625 GB at fp8 and GLM-5 and MiniMax-M3 are larger still in bf16, against a
96 GB RTX PRO 6000. `MemoryModel` refuses to build below them. PP rather than
TP because only `tp1` is profiled for those three — see
`profiler/perf/<hardware>/<model>/<variant>/`.


| File | Description |
| --- | --- |
| `single_node_single_instance.json` | Single node, Llama-3.1-8B on one GPU (the default config) |
| `single_node_single_instance_H100.json` | Single node, Llama-3.1-70B on H100 with TP=4 |
| `single_node_multi_instance.json` | Single node, two instances |
| `single_node_pd_instance.json` | Single node with prefill/decode disaggregation |
| `single_node_pd_per_instance_config.json` | P/D disaggregation with prefill/decode-specific runtime limits |
| `single_node_moe_single_instance.json` | Single node, Qwen3-MoE with TP=2 EP=2 |
| `single_node_moe_dp_ep_instance.json` | Single node, two MoE instances in one DP group sharing experts over EP=2 |
| `single_node_dp_instance.json` | Single node, DP=2 x TP=2 dense model (4 GPUs) |
| `single_node_dp_pp_instance.json` | Single node, DP=2 x PP=2 dense model (4 GPUs, `tp_size=1`). The dense counterpart to `single_node_moe_dp_pp_instance.json`, and the `dp_pp` validate scenario |
| `rtx4090_single_instance.json` | RTX 4090 (24 GB), Llama-3.1-8B TP=1. `mem_util` calibrated to the validated bench run |
| `rtx4090_tp2_instance.json` | Two RTX 4090s as TP=2, Llama-3.1-8B. A template, not runnable as shipped: only `tp1` is profiled for RTX4090, so profile the ordinary categories with `TP_DEGREES="1,2"` first. `mem_util` is left at the default because there is no validated run |
| `rtx4090_multi_instance.json` | Two independent TP=1 RTX 4090 instances behind the router |
| `single_node_moe_dp_tp_instance.json` | Single node, DP=2 x TP=2 MoE (EP=2, 4 GPUs) |
| `single_node_moe_dp_pp_instance.json` | Single node, DP=2 x PP=2 MoE (EP=2, 4 GPUs) |
| `single_node_moe_dp_tp_pp_instance.json` | Single node, DP=2 x TP=2 x PP=2 MoE (EP=4, 8 GPUs) |
| `single_node_4_instance_2TP.json` | Single node, four TP=2 instances |
| `single_node_heterogeneous.json` | Single node, P/D pair with different per-instance runtime settings |
| `single_node_moe_multi_instance.json` | Single node, two MoE instances |
| `single_node_moe_pd_instance.json` | Single node, MoE with P/D disaggregation |
| `single_node_cxl_instance.json` | Single node with CXL memory expansion |
| `single_node_memory_instance.json` | Single node with weight/KV placement control |
| `single_node_pim_instance.json` | Single node with PIM-enabled memory + power model |
| `single_node_power_instance.json` | Single node with power modeling enabled |
| `single_node_pp_instance.json` | Single node, 4 GPUs as `pp=4` (one pipeline stage each) |
| `single_node_tp_pp_instance.json` | Single node, 4 GPUs as `tp=2 x pp=2` |
| `single_node_moe_pp_instance.json` | Single node, MoE on 4 GPUs as `tp=2 x pp=2` with `ep=2` |
| `dual_node_multi_instance.json` | Two nodes, two instances each |
| `dual_node_moe_dp_ep_intra_inter_instance.json` | Two-node MoE DP+EP example with per-dimension intra/inter link settings |
| `single_node_hybrid_instance.json` | Qwen3.8-27B on one GPU — gated DeltaNet interleaved with full attention. The one modern family that fits a single 96 GB card (50 GiB in bf16) |
| `single_node_hybrid_tp_instance.json` | Qwen3.8-27B at TP=2. The recurrent state is TP-sharded, so this is not just a narrower dense layer |
| `single_node_hybrid_pp_instance.json` | Qwen3.8-27B at PP=2 |
| `single_node_sparse_mla_instance.json` | DeepSeek-V3.2-Exp at PP=16 — MLA plus the DSA indexer, a stack whose first three layers are dense, and the only checkpoint with group-limited expert routing (`n_group 8`, `topk_group 4`) |
| `single_node_sparse_mla_dp_ep_instance.json` | GLM-5, two PP=32 instances in one DP group over EP=2. Same catalog and vLLM path as DeepSeek-V3.2, but `n_group 1` — the unrestricted routing case spelled out |
| `single_node_sparse_gqa_instance.json` | MiniMax-M3 at PP=16 — the other sparse shape: top-16 blocks of 128 over GQA, against DeepSeek's top-2048 tokens over MLA |
| `single_node_mla_instance.json` | DeepSeek-V3.2-Exp-16L64E, the reduced 16-layer checkpoint, on one GPU. The `saturated_mla` scenario fills its KV cache, so the per-GPU weight decides the result |
| `single_node_mla_pp_instance.json` | The same checkpoint at PP=4, four of its 16 layers per stage. Used saturated (`saturated_mla_pp`) and with a shared CPU prefix pool (`mla_pp_cpu_pool`) |
| `single_node_pd_mla_instance.json` | The same checkpoint as a prefill/decode pair over a deliberately slow link (0.001 GiB/s), so each layer's MLA KV send sits on the critical path (`pd_mla`) |
| `single_node_moe_pp_v2_runner_instance.json` | `single_node_moe_pp_instance.json` with `cudagraph.runner: "v2"` declared, which sets the scheduler's async rule for the pipeline (`moe_pp_v2_runner`) |
| `single_node_sliding_instance.json` | Beam-1.0-6L16E, the reduced BF16 Beam (five sliding-window layers and one full-attention layer, 16 experts), on one A10G. Used as is (`sliding`) and with the pool vLLM held under a 1 GiB KV budget (`saturated_sliding`). The link values are stated, not measured: the profiled host has one GPU |
| `single_node_sliding_tp_ep_instance.json` | The same checkpoint at TP=2 with EP=2, Beam's recipe layout: each rank holds half the experts whole (`sliding_tp_ep`) |
| `single_node_sliding_tp_ep_off_instance.json` | The same checkpoint at TP=2 with expert parallelism off: each rank holds every expert at half width (`sliding_tp_ep_off`) |
| `deepseek_r1_single_instance.json` | DeepSeek-R1 on 8×H200 at TP=8 with EP=8 |
| `deepseek_r1_tp8_ep1_single_instance.json` | DeepSeek-R1 at TP=8 with expert parallelism off: every rank holds every expert at 1/8 width, and the MoE block closes with a TP all-reduce. Needs the bundle's TP8 native table with experts sharded over TP (`--tp-refresh 8 --dp 1 --ep 1`) |
| `deepseek_r1_tp1_pp8_single_instance.json` | DeepSeek-R1 at TP=1 × PP=8 |
| `deepseek_r1_dp_ep.json` | DeepSeek-R1 on two 8×H200 nodes, two TP=8 instances in one DP group over EP=16. **Refused until attention-wide sequence parallelism is implemented**: at TP>1 × DP>1, vLLM keeps R1's tokens sharded across TP through attention as well as the MoE (`attention_sequence_parallel`), and the simulator stops before its first trace rather than model only the MoE half. Kept as the layout to run once it is |
| `deepseek_r1_pd_p5en_2node.json` | DeepSeek-R1 P/D disaggregation across two 8×H200 nodes, TP=8 with EP=8 on each side |
| `beam_single_instance.json` | Beam-1.0-501B-A23B-FP8 on 8×H200 at TP=8 with EP=8, the recipe's single-node TEP layout: each rank holds 32 of the 256 experts whole |
| `beam_tp8_ep1_single_instance.json` | Beam at TP=8 with expert parallelism off, the recipe's other single-node layout: every rank holds every expert at 1/8 width, and the MoE block closes with a TP all-reduce |

The DeepSeek-R1 configs read `hardware: H200`, so they run once an H200 profile
of the checkpoint exists (`profiler/profile-deepseek-h200.sh`, vLLM 0.31). The
TP8/EP8 deployments also need that script's `STAGE=moe` tables. The
vLLM 0.20.2 profile they were first validated with is kept, with the simulator
that read it, on branch `legacy/vllm-0.20.2`. Their links are hand-set, not
measured: `link_bw` 450 on the NVLink dimension (the per-direction ring bus
bandwidth, 900 bidirectional / 2) and 50 on the inter-node one (an EFAv3
node's 400 shared by its 8 GPUs), with `link_latency` 1000 / 5000 ns.

Each R1 instance sets `npu_mem.mem_size` to 140.4 GiB, the 143,771 MiB that
`nvidia-smi` lists for an H200. That value stands until the H200 profile records
CUDA's own total, which is what vLLM applies its utilization to. `mem_util` is
0.92, vLLM 0.31's default `gpu_memory_utilization`, as the deployment runs it;
it is not fitted to a benchmark. Each instance also declares
`cudagraph.runner: "v2"`: vLLM 0.31 serves these deployments on Model Runner V2,
which sets graph padding and the pipeline's async admission rule.

The two Beam configs also read `hardware: H200`. They run once
`profiler/profile-beam-h200.sh` (vLLM 0.33) has written that bundle: its
`STAGE=fast` covers the layout with expert parallelism off, and the TP8/EP8 one
also needs `STAGE=moe`. Their links, `mem_size`, `mem_util` and
`cudagraph.runner` are the R1 instances' values. vLLM 0.33's default
`gpu_memory_utilization` is still 0.92, the recipe sets none, and vLLM 0.33
serves Beam on Model Runner V2. Each layout's `mem_util` is to be calibrated to
its bench run's block count, as described under *Calibrate `mem_util` when the
KV cache saturates* above.
