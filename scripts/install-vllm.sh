#!/bin/bash
# Local CUDA 13 vLLM install helper (requires uv with --torch-backend cu130).
#
# The vllm runs inside the vLLM Docker container by default
# (see docker-vllm.sh). This script is for bare-metal setups where you
# want to install everything into a local uv venv.
#
# vLLM 0.31.0 by default; VLLM_VERSION=0.33.0 installs 0.33, for a model only
# vLLM 0.33 implements (Beam, model_type beam). VLLM_VENV names the venv
# (default .venv), so both versions can sit side by side:
#     VLLM_VERSION=0.33.0 VLLM_VENV=.venv-vllm033 ./scripts/install-vllm.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# The NCCL pin each version's torch declares: torch 2.13.0+cu130 (vLLM 0.31.0)
# and torch 2.14.0+cu130 (vLLM 0.33.0).
VERSION="${VLLM_VERSION:-0.31.0}"
case "$VERSION" in
  0.31.0) NCCL_PIN="2.29.7" ;;
  0.33.0) NCCL_PIN="2.30.7" ;;
  *) echo "VLLM_VERSION must be 0.31.0 or 0.33.0 (got '$VERSION'); another version" \
          "needs its torch's nvidia-nccl-cu13 pin added here" >&2; exit 2 ;;
esac
VENV="${VLLM_VENV:-.venv}"

# Python 3.12 is supported by both vLLM versions and their pinned Torch/Triton.
uv venv --python 3.12 "$VENV"

# Extra deps the profiler / bench / generators import directly:
# datasets (workloads.generators), matplotlib (bench.core.plots), pandas
# (profiler.core.skew + fit_alpha). pandas arrives transitively with
# datasets today, but naming it keeps a datasets release that drops the
# dependency from silently breaking the skew sweep.
# Resolve in one transaction, explicitly targeting this interpreter and the
# CUDA 13 PyTorch packages. NCCL matches the torch's declared pin; it does
# not force the runtime to use NCCL-only communication.
VLLM_USE_PRECOMPILED=1 uv pip install --python "$VENV/bin/python" \
  --torch-backend cu130 --verbose --no-build-isolation \
  "vllm==$VERSION" datasets matplotlib pandas "nvidia-nccl-cu13==$NCCL_PIN"

# Match the container's namespace fix and inert-by-default observers.
for patch in "$SCRIPT_DIR"/patches/*.py; do
  "$VENV/bin/python" "$patch"
done
