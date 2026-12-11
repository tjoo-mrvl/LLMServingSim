#!/bin/bash

# Launch vLLM Docker (or podman) for profiler / bench / validate.
# CONTAINER_ENGINE=podman selects podman; see "Container engine" below.
#
# vLLM version: 0.31.0 by default. VLLM_VERSION=0.33.0 selects the 0.33 image,
# for a model only vLLM 0.33 implements (Beam, model_type beam); everything
# else keeps 0.31.
# Give a second container its own name to keep both, e.g. on the H200 box:
#     CONTAINER_ENGINE=podman VLLM_VERSION=0.33.0 VLLM_CONTAINER_NAME=vllm033 \
#         ./scripts/docker-vllm.sh
# VLLM_CONTAINER_NAME defaults to vllm_docker.
#
# Mounts the LLMServingSim repo root as /workspace so the profiler,
# bench, datasets generators, and shared model configs are all visible:
#
#     /workspace/profiler/            profiler package + scripts
#     /workspace/bench/               bench + validate
#     /workspace/workloads/            workload JSONLs and generators
#     /workspace/configs/model/       HF model configs
#
# The working directory defaults to /workspace so any of the modules
# can be run via ``python -m profiler``, ``python -m bench``, etc.
#
# ~/.cache/vllm is mounted alongside the HF cache so torch.compile artifacts
# survive a container recreate. Without it every fresh container pays a cold
# compile -- minutes of CPU with the GPU allocated and idle, which reads as a
# hang.
#
# The official vllm/vllm-openai image already provides vllm, pydantic,
# pyyaml, rich, and huggingface_hub. Three extras are installed on start:
# pandas (the profiler's alpha fit and the simulator's tables), matplotlib
# (bench plots) and datasets (the workload generators).
#
# Pin `nvidia-nccl-cu13` to the requirement declared by the image's torch:
# 2.29.7 for torch 2.13.0+cu130 (vLLM 0.31.0), 2.30.7 for torch 2.14.0+cu130
# (vLLM 0.33.0). The stock image can contain a different installed version;
# keep this constraint when installing extras. This package pin does not
# select the collective backend or force NCCL-only.
#
# scripts/patches/ is applied after the installs -- every .py in the directory,
# unconditionally. Each is idempotent. The retained correctness fix is:
#
#   vllm_m3_mtp_layer_name.py    separates MiniMax-M3's MTP layer-name prefix;
#                                its registered CUDA implementation still
#                                collides with target layer names in 0.31.0
# The SM120 sparse-MLA fix is already upstream in 0.31.0; its backport is removed.
#
# The other two are optional instruments, inert unless their environment
# variable is set. The launcher does not enable either observer:
#
#   vllm_step_shape_log.py       VLLM_STEP_SHAPE_LOG -- per-step shape and
#                                CPU-entry interval, not GPU step duration.
#                                Python execute_model entry runs under graphs.
#   vllm_moe_activated_log.py    VLLM_MOE_ACTIVATED_LOG -- the distinct-expert
#                                count on the modular router path. Enabled by
#                                bench --record-gate-stats, or manually. Needs
#                                --enforce-eager: it calls .unique() inside
#                                the router, which graph capture refuses, and
#                                under replay the Python never runs anyway.
#                                Monolithic routers can bypass this observer.

set -euo pipefail

# Resolve the repo root regardless of where this script is invoked from.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # .../scripts
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"                    # .../LLMServingSim

# Extra host paths to mount, for booting a checkpoint that lives outside the
# repo (real weights, so an MoE model's router is the trained one rather than
# a random projection). Space-separated docker -v specs; mount a local model
# store at the same path on both sides so symlinks inside it still resolve:
#     VLLM_EXTRA_MOUNTS="/data/model:/data/model /srv/models:/srv/models" \
#         ./scripts/docker-vllm.sh
# Then pass the directory to bench as --model, which vLLM takes verbatim.
VLLM_EXTRA_MOUNT_ARGS=()
for spec in ${VLLM_EXTRA_MOUNTS:-}; do
  VLLM_EXTRA_MOUNT_ARGS+=(-v "$spec")
done

# Container engine: docker (the default) or podman:
#     CONTAINER_ENGINE=podman ./scripts/docker-vllm.sh
# The container is the same; podman differs from docker in four ways that this
# script handles, and only when CONTAINER_ENGINE=podman (the docker command line
# is unchanged):
#   * GPUs are CDI devices (--device nvidia.com/gpu=<index>|all), which the
#     host's administrator sets up once with `nvidia-ctk cdi generate`.
#     --gpus is a docker-only flag.
#   * A bind-mount source that does not exist is an error, where docker creates
#     it, so the two cache directories below are created first.
#   * On an SELinux host a bind mount is unreadable from inside the container
#     unless its label is relaxed: --security-opt label=disable.
#   * An unqualified image name is resolved through the host's registry list
#     and may prompt, so podman is given the fully qualified name.
ENGINE="${CONTAINER_ENGINE:-docker}"
case "$ENGINE" in
  docker|podman) ;;
  *) echo "CONTAINER_ENGINE must be docker or podman (got '$ENGINE')" >&2; exit 2 ;;
esac

# The image and the NCCL pin its torch declares (see the pin note at the top).
VERSION="${VLLM_VERSION:-0.31.0}"
case "$VERSION" in
  0.31.0) NCCL_PIN="2.29.7" ;;
  0.33.0) NCCL_PIN="2.30.7" ;;
  *) echo "VLLM_VERSION must be 0.31.0 or 0.33.0 (got '$VERSION'); another version" \
          "needs its torch's nvidia-nccl-cu13 pin added here" >&2; exit 2 ;;
esac
IMAGE="vllm/vllm-openai:v$VERSION"
CONTAINER_NAME="${VLLM_CONTAINER_NAME:-vllm_docker}"
ENGINE_ARGS=()
if [ "$ENGINE" = podman ]; then
  IMAGE="docker.io/$IMAGE"
  ENGINE_ARGS+=(--security-opt label=disable)
fi

# Which GPUs to expose. Defaults to every GPU on the host.
#
# docker: set VLLM_GPUS to a docker device spec to narrow it on a shared
# machine. Note the inner double quotes — they are required, and are part of
# the value:
#     VLLM_GPUS='"device=2,3"' ./scripts/docker-vllm.sh
# Without them docker splits the value on the comma and reads the second field
# as a GPU *count*, failing with "cannot set both Count and DeviceIDs".
#
# podman: VLLM_GPUS is `all` or a comma-separated list of GPU indices
# (VLLM_GPUS=2,3); the docker spelling above is accepted too.
#
# Either engine: VLLM_GPU_ARGS replaces the GPU flags outright, for a host that
# exposes GPUs another way (an OCI hook, a CDI device named by UUID):
#     VLLM_GPU_ARGS='--device nvidia.com/gpu=GPU-<uuid>' ./scripts/docker-vllm.sh
GPU_ARGS=()
if [ -n "${VLLM_GPU_ARGS:-}" ]; then
  read -ra GPU_ARGS <<< "$VLLM_GPU_ARGS"
elif [ "$ENGINE" = podman ]; then
  gpu_spec="${VLLM_GPUS:-all}"
  gpu_spec="${gpu_spec//\"/}"
  gpu_spec="${gpu_spec#device=}"
  if [ "$gpu_spec" = all ]; then
    GPU_ARGS=(--device nvidia.com/gpu=all)
  else
    IFS=, read -ra gpu_ids <<< "$gpu_spec"
    for gpu_id in "${gpu_ids[@]}"; do
      GPU_ARGS+=(--device "nvidia.com/gpu=$gpu_id")
    done
  fi
else
  GPU_ARGS=(--gpus "${VLLM_GPUS:-all}")
fi

# Extra flags for the run command, space-separated and passed through as they
# are, for a container that must start the way a vLLM recipe starts its own.
# Beam's recipe (recipes.vllm.ai) runs with --privileged --ipc=host; under
# podman add --pids-limit=-1:
#     CONTAINER_ENGINE=podman VLLM_VERSION=0.33.0 VLLM_CONTAINER_NAME=vllm033 \
#         VLLM_RUN_ARGS="--privileged --ipc=host --pids-limit=-1" ./scripts/docker-vllm.sh
#   * An --ipc flag replaces --shm-size=16g: a container in the host's IPC
#     namespace uses the host's /dev/shm, and podman refuses --shm-size there.
#   * --privileged exposes every GPU of the host whatever VLLM_GPUS selects, so
#     give it only to a container meant to have all of them.
#   * podman caps a container at 2048 processes and threads unless told
#     otherwise; docker sets no cap. A TP=8 engine's workers, their threads and
#     any JIT build all count against it.
RUN_EXTRA_ARGS=()
SHM_ARGS=(--shm-size=16g)
if [ -n "${VLLM_RUN_ARGS:-}" ]; then
  read -ra RUN_EXTRA_ARGS <<< "$VLLM_RUN_ARGS"
  for arg in "${RUN_EXTRA_ARGS[@]}"; do
    case "$arg" in --ipc|--ipc=*) SHM_ARGS=() ;; esac
  done
fi

RUN_CMD=("$ENGINE" run --name "$CONTAINER_NAME"
  "${GPU_ARGS[@]}"
  -it
  -e HF_TOKEN="${HF_TOKEN:-}"
  -v "$REPO_ROOT":/workspace
  --volume "$HOME/.cache/huggingface":/root/.cache/huggingface
  --volume "$HOME/.cache/vllm":/root/.cache/vllm
  "${VLLM_EXTRA_MOUNT_ARGS[@]+"${VLLM_EXTRA_MOUNT_ARGS[@]}"}"
  "${ENGINE_ARGS[@]+"${ENGINE_ARGS[@]}"}"
  "${SHM_ARGS[@]+"${SHM_ARGS[@]}"}"
  "${RUN_EXTRA_ARGS[@]+"${RUN_EXTRA_ARGS[@]}"}"
  -w /workspace
  --entrypoint /bin/bash
  "$IMAGE"
  -c "pip install datasets matplotlib pandas 'nvidia-nccl-cu13==$NCCL_PIN' \
      && for p in scripts/patches/*.py; do python3 \"\$p\"; done \
      && exec bash")

# VLLM_DRY_RUN=1 prints the command instead of running it, to check what a
# CONTAINER_ENGINE / VLLM_VERSION / VLLM_CONTAINER_NAME / VLLM_GPUS /
# VLLM_GPU_ARGS / VLLM_RUN_ARGS setting turns into. The token's value is never
# printed.
if [ -n "${VLLM_DRY_RUN:-}" ]; then
  for arg in "${RUN_CMD[@]}"; do
    case "$arg" in HF_TOKEN=?*) arg="HF_TOKEN=<redacted>" ;; esac
    printf '%q ' "$arg"
  done
  echo
  exit 0
fi

# After the dry-run exit, so a dry run changes nothing on the host.
if [ "$ENGINE" = podman ]; then
  mkdir -p "$HOME/.cache/huggingface" "$HOME/.cache/vllm"
fi
exec "${RUN_CMD[@]}"
