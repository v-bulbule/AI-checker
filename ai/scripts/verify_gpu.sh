#!/usr/bin/env sh
# Proves the model runs on the GPU, not the CPU. Run from the project folder after `docker compose up -d`.
set -u
cd "$(dirname "$0")/.."
echo "1) GPU visible on the host:";                 nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || { echo "   FAIL: nvidia-smi not found (install the NVIDIA driver)"; exit 1; }
echo "2) GPU visible inside Docker:";               docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi -L || { echo "   FAIL: install the NVIDIA Container Toolkit and restart Docker"; exit 1; }
echo "3) llama.cpp offloaded the layers to the GPU:"
for s in llm embed; do
  echo "   [$s]"; docker compose logs "$s" 2>&1 | grep -Ei "offloaded|using device|CUDA0|no CUDA|failed to initialize CUDA" | tail -4
done
echo "4) Image used (must contain 'cuda'):";         docker compose images llm | tail -1
echo "5) GPU memory in use by the containers (should be > 2000 MiB for the model):"
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
echo "Tip: while a check runs, 'nvidia-smi -l 1' shows GPU utilisation rising (about 60-100% during generation)."
