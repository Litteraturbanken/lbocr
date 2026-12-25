#!/bin/bash
# Start vLLM with the merged Fenrir model: bash server/serve.sh MODEL [more vLLM options]
model=$1; shift
# Every page is new, so keeping pictures and prompts for later only costs time and memory.
exec vllm serve "$model" --served-model-name fenrir --dtype bfloat16 --generation-config vllm \
    --max-model-len 8192 --max-num-seqs 32 --gpu-memory-utilization 0.9 \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' --mm-processor-cache-gb 0 --no-enable-prefix-caching "$@"
