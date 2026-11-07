#!/bin/bash
# Create the pinned Python environment of one harness (needs uv).
#
#   bench/harness/setup.sh bfcl
#   bench/harness/setup.sh osworld
#
# Each harness gets its own environment under $HARNESS_ENVS (default
# <repo>/.venv-harness/<name>): BFCL pins numpy 1.26 and OSWorld pins its own
# stack, and neither belongs in the vLLM environment. The wrappers in this
# directory only need the harness's environment plus the standard library, and
# run from the repository root:
#
#   .venv-harness/bfcl/bin/python -m bench.harness.bfcl ...
#   .venv-harness/osworld/bin/python -m bench.harness.osworld \
#       --osworld-dir .venv-harness/OSWorld ...
#
# OSWorld is not a package: its checkout, at the pinned commit, is
# $HARNESS_ENVS/OSWorld, and the VMs it starts need QEMU on the PATH.
#
# Versions are pins, not minimums: a captured workload records which harness
# produced it, so a bump is a deliberate change here.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
HARNESS_ENVS="${HARNESS_ENVS:-$REPO_ROOT/.venv-harness}"

BFCL_VERSION="2026.3.23"
OSWORLD_REPO="https://github.com/xlang-ai/OSWorld.git"
OSWORLD_COMMIT="8903ebeb0efdf74331bd7dc37ed91ccbbff22317"  # 2026-11-03
# qwen-agent, which bfcl-eval imports for every run, imports soundfile without
# declaring it; `import bfcl_eval.__main__` fails without it.
SOUNDFILE_VERSION="0.14.0"

usage() {
  echo "usage: $0 bfcl|osworld" >&2
  exit 2
}

[ $# -eq 1 ] || usage
command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }

case "$1" in
  bfcl)
    # bfcl-eval pins numpy==1.26.4, which has no Python 3.13 wheel. Its memory
    # category embeds with sentence-transformers; the CPU build of torch is
    # enough (the model runs in the vLLM server, not here), and 1.5 GB instead
    # of several GB of CUDA libraries.
    uv venv --python 3.12 "$HARNESS_ENVS/bfcl"
    uv pip install --python "$HARNESS_ENVS/bfcl/bin/python" --torch-backend cpu \
      "bfcl-eval==$BFCL_VERSION" "soundfile==$SOUNDFILE_VERSION"
    ;;
  osworld)
    # OSWorld's requirements.txt, without its torch pin's CUDA build (the
    # accessibility-tree setting runs no model here), at the pinned commit.
    if [ ! -d "$HARNESS_ENVS/OSWorld/.git" ]; then
      git clone --quiet "$OSWORLD_REPO" "$HARNESS_ENVS/OSWorld"
    fi
    git -C "$HARNESS_ENVS/OSWorld" fetch --quiet origin "$OSWORLD_COMMIT" 2>/dev/null || true
    git -C "$HARNESS_ENVS/OSWorld" checkout --quiet "$OSWORLD_COMMIT"
    uv venv --python 3.12 "$HARNESS_ENVS/osworld"
    uv pip install --python "$HARNESS_ENVS/osworld/bin/python" --torch-backend cpu \
      -r "$HARNESS_ENVS/OSWorld/requirements.txt"
    for tool in qemu-system-x86_64 qemu-img; do
      command -v "$tool" >/dev/null || echo "warning: $tool not found; the VMs need it" \
        "(apt-get install qemu-system-x86 qemu-utils)" >&2
    done
    ;;
  *)
    usage
    ;;
esac
