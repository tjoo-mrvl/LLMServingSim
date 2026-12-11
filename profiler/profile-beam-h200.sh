#!/usr/bin/env bash
# =============================================================================
# profile-beam-h200.sh — Beam-1.0-501B-A23B-FP8 layerwise profiler driver
# -----------------------------------------------------------------------------
# Run INSIDE the vLLM 0.33 container, from the repo root (Beam's model code
# exists only in vLLM 0.33):
#     VLLM_VERSION=0.33.0 VLLM_CONTAINER_NAME=vllm033 ./scripts/docker-vllm.sh
# Each profiler process uses ONE GPU + dummy weights (load_format=dummy);
# STAGE=moe runs one such process per GPU. It reads the vendored
# configs/model/reflection/Beam-1.0-501B-A23B-FP8.json and downloads NO weights.
#
# Every command carries the two engine flags of vLLM's Beam recipe for the H200
# (recipes.vllm.ai/reflection/Beam-1.0-501B-A23B, FP8):
#   --kv-cache-dtype fp8   The KV dtype is part of the variant folder, so output
#                          lands in profiler/perf/H200/reflection/
#                          Beam-1.0-501B-A23B-FP8/compressed-tensors-kvfp8/, the
#                          folder the simulator reads for this checkpoint (its
#                          config declares an FP8 KV-cache scheme). Without the
#                          flag the profiler writes compressed-tensors/, which
#                          nothing reads.
#   --moe-backend triton   The expert kernel. Without it vLLM chooses one itself,
#                          and that need not be the recipe's Triton kernel.
# Both are fixed below (RECIPE_FLAGS) rather than read from the environment.
#
# Beam staging (recommended for a bounded H200 window):
#   STAGE=coverage ./profiler/profile-beam-h200.sh  # 0) check the catalog binds every kernel on this vLLM (no CSVs)
#   SMOKE=1 ./profiler/profile-beam-h200.sh         # fast pipeline check (tiny grid, tp=1,8, every MoE path); verify BEFORE the full run
#   STAGE=fast ./profiler/profile-beam-h200.sh      # 1) every category at tp=1 and tp=8 (skew skipped), MoE with EP off + meta.yaml
#   STAGE=moe  ./profiler/profile-beam-h200.sh      # 2) the TP8/EP8 MoE components (profile-moe-ranks.sh)
#   STAGE=skew ./profiler/profile-beam-h200.sh      # 3) add the skew sweep at tp=8 (resume-safe; the long pole)
#   STAGE=full ./profiler/profile-beam-h200.sh      # fast, moe, then skew (default)
#   STAGE=moe-ep-off ./profiler/profile-beam-h200.sh  # only if STAGE=fast stopped before its TP8 MoE target (see MoE below)
#
# WHY tp=1, when 501B parameters fit no single GPU: the CLI rejects a --tp list
# without 1 for every run that measures ordinary categories, as upstream does.
# The TP-stable layers (input_norm, attn_boundary_norm, mlp_boundary_norm,
# logit_softcap, sampler) are measured once at tp=1 and copied into tp8/; the
# other tp=1 tables are by-products that no Beam deployment reads.
#
# WHY skew only at tp=8: a skew sweep runs per TP and is the long pole, and tp=8
# is the only degree a Beam deployment runs. `profile --only-skew` is the one
# profile mode the CLI accepts without tp=1. STAGE=fast reaches a profile that
# both deployments can simulate once STAGE=moe has added the TP8/EP8 tables;
# STAGE=skew then adds accuracy and can be re-run to resume where it left off.
#
# MoE: Beam's routed experts are compressed-tensors FP8 (per-channel weight
# scales, per-token dynamic activation scales), with no shared expert. The
# recipe's two single-node layouts are both measured, each on vLLM's modular
# expert path, where --moe-backend triton selects the kernel for the target:
#   * TEP, TP8 with --enable-expert-parallel: EP8, 32 whole experts per rank.
#     STAGE=moe runs profiler/profile-moe-ranks.sh with TP=EP=${EP:-8}, DP=1:
#     one process per visible GPU (--moe-ranks), each writing only its own
#     ranks' tables; the process that publishes the last rank logs a rank
#     cross-check. With fewer GPUs than ranks each GPU measures several in turn,
#     so CUDA_VISIBLE_DEVICES=0 measures all eight on GPU 0. Per-process logs go
#     to MOE_LOG_DIR (default outputs/profile-beam-h200/).
#   * TP8 alone: expert parallelism off, so every rank holds all 256 experts at
#     1/8 width and rank 0 stands for all of them. STAGE=fast measures it:
#     --ep 1 selects each TP's expert-parallelism-off target.
# --ep 1 also selects the TP1 target, measured first on the live path with the
# engine's own kernel; no deployment reads that table. If it fails, STAGE=fast
# stops before the TP8 target (after the ordinary tables, their TP-stable
# copies and meta.yaml are complete); STAGE=moe-ep-off then measures the TP8
# target alone, with this run's flags.
#
# =============================================================================
# WHY THESE PARAMS (not the profiler defaults)
# =============================================================================
# The same limits as the DeepSeek-R1 driver (profile-deepseek-h200.sh), whose
# table explains each knob against how the simulator looks attention up. What
# differs for Beam:
#
#   Knob                    | default | here      | why
#   ------------------------|---------|-----------|-------------------------------
#   ATTENTION_MAX_KV        | model   | unset     | the profiler's default: Beam's
#                           | context |           | whole context window (1,048,576).
#                           | (1M)    |           | Its 43 sliding-window layers read
#                           |         |           | at most 512 keys, but its 9 full-
#                           |         |           | attention layers read the whole
#                           |         |           | history, and above the reach the
#                           |         |           | simulator extrapolates. Set it
#                           |         |           | only to bound a trial run.
#   MAX_NUM_BATCHED_TOKENS  | 2048    | 16384     | bounds the prefill-chunk axis and
#                           |         |           | the MoE token axis. Twice the
#                           |         |           | recipe's 8192 (max_batched_8k),
#                           |         |           | which the benches use; profile at
#                           |         |           | least as high as the bench and the
#                           |         |           | sim use (--max-num-batched-tokens).
#   MAX_NUM_SEQS            | 256     | 513       | decode-batch (n_decode) axis: mixed
#                           |         |           | shots reach n_decode 512 at 513, so
#                           |         |           | the bench and sim can run at up to
#                           |         |           | 512 (the benches use 256).
#   GPU_MEMORY_UTILIZATION  | 0.9     | unset     | as for R1: not part of the
#                           |         |           | measurement identity; the attention
#                           |         |           | and skew engine pins its KV pool to
#                           |         |           | what the plan can use.
#   MEASUREMENT_ITERATIONS  | 3       | 3 (keep)  | as for R1.
#
# =============================================================================
# STAGED RUN: a small trial first, then extend it
# =============================================================================
# Resume extends the ordinary tables (dense, per_sequence, attention) when the
# limits grow: shots already in the CSV are skipped and rows outside the final
# plan stay. Skew reuses only part of a smaller sweep, so run STAGE=skew once,
# at the final limits. A native MoE table's plan includes the limits, and
# resume refuses a changed plan ("use a new output root"), so run STAGE=moe
# once, at the final limits, in the real root. A trial that ran STAGE=fast
# leaves its EP-off MoE tables at the trial's limits, so the extending
# STAGE=fast ends with that refusal after the ordinary tables, TP-stable copies
# and meta.yaml are complete, and those MoE tables keep the trial's limits.
# Prefer SMOKE=1 (a scratch root) and then the full run. Never set FORCE for
# the extension: it replaces what was measured.
#
#   MAX_NUM_BATCHED_TOKENS=2048 MAX_NUM_SEQS=128 ATTENTION_MAX_KV=16384 \
#       STAGE=fast ./profiler/profile-beam-h200.sh      # trial
#   STAGE=fast ./profiler/profile-beam-h200.sh          # extend to 16384/513
#   STAGE=moe  ./profiler/profile-beam-h200.sh          # once, final limits
#   STAGE=skew ./profiler/profile-beam-h200.sh          # once, final limits
#
# NOTE on skew: skew's kvs/kp axes derive from ATTENTION_MAX_KV, so the full
# context also widens the skew sweep. If the skew stage runs long, coarsen it
# with SKEW_KVS_FACTOR=4 / SKEW_KP_FACTOR=4 (halves those axes) rather than
# lowering ATTENTION_MAX_KV, which would make the attention table extrapolate.
# =============================================================================
set -euo pipefail

STAGE="${STAGE:-full}"          # full | fast | moe | skew | coverage | moe-ep-off
HARDWARE="${HARDWARE:-H200}"
# Output root (--out-root). Unset writes the profiler default, profiler/perf/.
# SMOKE=1 defaults it to a scratch root: its tiny grid has other acquisition
# settings, which a real run on the same root would refuse to resume.
OUT_ROOT="${OUT_ROOT:-}"
# Leave DTYPE unset: Beam's config declares no dtype, so vLLM runs bf16
# activations, and an explicit engine dtype adds an activation suffix to the
# variant folder (e.g. compressed-tensors-actbf16-kvfp8) that the simulator
# never reads.
DTYPE="${DTYPE:-}"
FORCE="${FORCE:-}"             # FORCE=1 -> wipe + re-profile from scratch (default: resume)
VERBOSITY="${VERBOSITY:-}"     # e.g. VERBOSITY=--verbose  (DEBUG + vLLM stdout)
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-}"   # e.g. 0.8; unset = the profiler default (0.9)

MODEL="reflection/Beam-1.0-501B-A23B-FP8"
VARIANT="compressed-tensors-kvfp8"   # what RECIPE_FLAGS resolve to; echoed at the end
RECIPE_FLAGS=(--kv-cache-dtype fp8 --moe-backend triton)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # script lives in profiler/; repo root is its parent
cd "$REPO_ROOT"

# -----------------------------------------------------------------------------
# set_run_flags
# Fills run_flags with the flags every command here shares: RECIPE_FLAGS, the
# ATTENTION_* / MAX_* / MEASUREMENT_ITERATIONS globals, plus DTYPE, FORCE,
# GPU_MEMORY_UTILIZATION and VERBOSITY. --hardware, --tp and --out-root are each caller's own.
# -----------------------------------------------------------------------------
set_run_flags() {
  run_flags=("${RECIPE_FLAGS[@]}"
             --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
             --max-num-seqs "$MAX_NUM_SEQS"
             --attention-chunk-factor "$ATTENTION_CHUNK_FACTOR"
             --attention-kv-factor "$ATTENTION_KV_FACTOR"
             --measurement-iterations "$MEASUREMENT_ITERATIONS")
  [[ -n "${ATTENTION_MAX_KV:-}" ]] && run_flags+=(--attention-max-kv "$ATTENTION_MAX_KV")
  [[ -n "$DTYPE" ]]          && run_flags+=(--dtype "$DTYPE")
  [[ -n "$GPU_MEMORY_UTILIZATION" ]] && run_flags+=(--gpu-memory-utilization "$GPU_MEMORY_UTILIZATION")
  [[ -n "${FORCE:-}" ]]      && run_flags+=(--force)
  [[ -n "${VERBOSITY:-}" ]]  && run_flags+=($VERBOSITY)
  return 0
}

# -----------------------------------------------------------------------------
# run_profile <subcommand> [extra flags...]
# -----------------------------------------------------------------------------
run_profile() {
  local subcommand="$1"; shift
  local run_flags
  set_run_flags
  local cmd=(python3 -m profiler "$subcommand" "$MODEL"
             --hardware "$HARDWARE"
             --tp "$TP_DEGREES"
             "${run_flags[@]}")
  [[ -n "$OUT_ROOT" ]]       && cmd+=(--out-root "$OUT_ROOT")
  cmd+=("$@")
  echo "+ ${cmd[*]}"
  "${cmd[@]}"
}

# -----------------------------------------------------------------------------
# run_moe_stage [extra flags...]
# The TP8/EP8 MoE components, through profile-moe-ranks.sh: one process per
# visible GPU, each measuring only its own EP ranks (--moe-ranks) on one shared
# output root. Returns non-zero if any process fails.
# -----------------------------------------------------------------------------
run_moe_stage() {
  local ep="${EP:-8}"
  local run_flags
  set_run_flags
  MODEL="$MODEL" HARDWARE="$HARDWARE" TP="$ep" DP=1 EP="$ep" OUT_ROOT="$OUT_ROOT" \
    LOG_DIR="${MOE_LOG_DIR:-outputs/profile-beam-h200}" \
    "$REPO_ROOT/profiler/profile-moe-ranks.sh" "${run_flags[@]}" "$@"
}

# No layer-count override is needed: the profiler reads layer_types and
# mlp_layer_types and boots the shortest prefix with every block kind (6 layers:
# 5 sliding + 1 full attention, 3 dense + 3 MoE MLPs); the attention category
# boots a 2-layer sliding + full stack.

# ---- params (all overridable via env; SMOKE=1 = fast pipeline check) ----
smoke_moe_flags=()
if [[ "${SMOKE:-}" == "1" ]]; then
  # Tiny 4D grid at tp=1 and tp=8, no skew, 1 iteration and a coarse MoE grid
  # (one round), then TP8/EP8 rank 0's MoE components -> minutes, not hours.
  # Verifies the whole path -- CSVs written, Beam's layers and both attention
  # kernels bound, the TP-stable copies into tp8/, and all three MoE paths
  # (TP1 live, TP8 with EP off, TP8/EP8) with their FP8 expert checks -- NOT
  # real timing numbers, so it writes a scratch root.
  TP_DEGREES="${TP_DEGREES:-1,8}"; STAGE="fast"
  OUT_ROOT="${OUT_ROOT:-outputs/profile-beam-h200/smoke}"
  # The expert output checks log from inside the vLLM worker, and only verbose
  # mode shows worker logs; without it the smoke log has no sign that they ran.
  # VERBOSITY=--silent still overrides.
  VERBOSITY="${VERBOSITY:---verbose}"
  ATTENTION_MAX_KV="${ATTENTION_MAX_KV:-2048}"
  ATTENTION_CHUNK_FACTOR="${ATTENTION_CHUNK_FACTOR:-2.0}"
  ATTENTION_KV_FACTOR="${ATTENTION_KV_FACTOR:-2.0}"
  MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-1024}"
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
  MEASUREMENT_ITERATIONS="${MEASUREMENT_ITERATIONS:-1}"
  smoke_moe_flags=(--moe-rounds 1 --moe-grid-factor 8)
else
  TP_DEGREES="${TP_DEGREES:-1,8}"
  # ATTENTION_MAX_KV stays unset, so the attention and skew grids reach Beam's
  # whole context window (the profiler default). The run's heartbeat logs the
  # shot count and ETA.
  ATTENTION_MAX_KV="${ATTENTION_MAX_KV:-}"
  ATTENTION_CHUNK_FACTOR="${ATTENTION_CHUNK_FACTOR:-2.0}"
  ATTENTION_KV_FACTOR="${ATTENTION_KV_FACTOR:-2.0}"
  MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-16384}"
  MAX_NUM_SEQS="${MAX_NUM_SEQS:-513}"
  MEASUREMENT_ITERATIONS="${MEASUREMENT_ITERATIONS:-3}"
fi
# The TP degrees the skew stage sweeps; see "WHY skew only at tp=8" above.
SKEW_TP_DEGREES="${SKEW_TP_DEGREES:-8}"
# skew density (only consulted when skew runs). Bump kvs/kp to 4.0 if the
# skew sweep is too slow at the full context.
SKEW_N_FACTOR="${SKEW_N_FACTOR:-2.0}"
SKEW_PC_FACTOR="${SKEW_PC_FACTOR:-2.0}"
SKEW_KP_FACTOR="${SKEW_KP_FACTOR:-2.0}"
SKEW_KVS_FACTOR="${SKEW_KVS_FACTOR:-2.0}"

skew_factor_flags=(--skew-n-factor "$SKEW_N_FACTOR"
                   --skew-pc-factor "$SKEW_PC_FACTOR"
                   --skew-kp-factor "$SKEW_KP_FACTOR"
                   --skew-kvs-factor "$SKEW_KVS_FACTOR")

case "$STAGE" in
  coverage)
    # Structural check at tp=1: does the catalog bind every kernel this vLLM
    # launches with the recipe's KV dtype and expert kernel? Writes no CSVs. Run
    # it first after any vLLM upgrade. It exits non-zero while any gap remains,
    # including the model runner's own "(unscoped)" input-preparation kernels,
    # which no catalog entry binds: read the listed gaps and over-matches, not
    # just the exit status.
    echo ">>> Catalog coverage for Beam on $HARDWARE"
    python3 -m profiler coverage "$MODEL" --hardware "$HARDWARE" "${RECIPE_FLAGS[@]}"
    exit 0 ;;
  moe-ep-off)
    # The TP8 target with expert parallelism off, alone. A MoE slice takes the
    # session's TP list, which must include 1, and refreshes one TP of it.
    echo ">>> Profiling Beam's TP8 MoE with expert parallelism off on $HARDWARE"
    TP_DEGREES="1,8" run_profile slice --tp-refresh 8 --group moe --dp 1 --ep 1
    exit 0 ;;
  fast|moe|skew|full) ;;
  *) echo "ERROR: unknown STAGE='$STAGE' (use full|fast|moe|skew|coverage|moe-ep-off)" >&2; exit 2 ;;
esac

echo ">>> Profiling Beam on $HARDWARE  (tp=$TP_DEGREES, skew tp=$SKEW_TP_DEGREES, STAGE=$STAGE)"
# --ep 1 keeps the main run's MoE tables to the EP-off targets (TP1, TP8);
# STAGE=moe adds TP8/EP8.
if [[ "$STAGE" == fast || "$STAGE" == full ]]; then
  run_profile profile --ep 1 --skip-skew "${smoke_moe_flags[@]+"${smoke_moe_flags[@]}"}"
fi
if [[ "${SMOKE:-}" == "1" ]]; then
  echo ">>> Smoke: TP8/EP8 rank 0's MoE components (coarse grid, one round)"
  TP_DEGREES="1,8" run_profile slice --tp-refresh 8 --group moe \
    --dp 1 --ep 8 --moe-ranks 0 "${smoke_moe_flags[@]}"
elif [[ "$STAGE" == moe || "$STAGE" == full ]]; then
  run_moe_stage
fi
# No --ep here: the CLI refuses native MoE options with --only-skew.
if [[ "$STAGE" == skew || "$STAGE" == full ]]; then
  TP_DEGREES="$SKEW_TP_DEGREES" run_profile profile --only-skew "${skew_factor_flags[@]}"
fi
out="${OUT_ROOT:-profiler/perf}/${HARDWARE}/${MODEL}/${VARIANT}"
echo ">>> Done. Output: ${out}/tp{1,8}/"
echo ">>> Smoke-check Beam's layers, both attention kernels and the Triton expert kernel:"
echo "    cut -d, -f1 ${out}/tp8/dense.csv | sort -u        # qkv_gate_proj, qk_norm_rope, output_gate, attn_boundary_norm, ..."
echo "    cut -d, -f1 ${out}/tp8/attention.csv | sort -u    # attention and sliding_attention"
echo "    grep -hoE '(expert_class|moe_backend_configured): .*' ${out}/meta.yaml | sort | uniq -c   # TritonExperts, triton"
