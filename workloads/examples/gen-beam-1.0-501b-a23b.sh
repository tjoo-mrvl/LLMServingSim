#!/bin/bash
# Generate sharegpt-beam-1.0-501b-a23b-300-sps10.jsonl with tokenizer-only defaults.
# Beam's tokenizer is Qwen3's with 12 special tokens added after Qwen3's last
# ID, and the committed file is a copy of sharegpt-qwen3-30b-a3b-300-sps10.jsonl:
# each of its requests encodes to the same token IDs with Beam's tokenizer.
#
# Run inside the vLLM Docker (scripts/docker-vllm.sh) at /workspace.
# ``--model`` accepts an HF id (auto-downloaded into the cache) or
# a local checkpoint path.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

MODEL="${MODEL:-reflection/Beam-1.0-501B-A23B-FP8}"

python3 -m workloads.generators sharegpt \
    --model "$MODEL" \
    --source shibing624/sharegpt_gpt4 \
    --num-reqs 300 --sps 10 --seed 42 \
    --min-input-toks 256 --min-output-toks 512 \
    --output workloads/sharegpt-beam-1.0-501b-a23b-300-sps10.jsonl
