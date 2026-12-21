# Proves the model runs on the GPU, not the CPU. Run from the project folder after `docker compose up -d`.
Set-Location (Join-Path $PSScriptRoot "..")
Write-Host "1) GPU visible on the host:"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
Write-Host "2) GPU visible inside Docker:"; docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi -L
Write-Host "3) llama.cpp offloaded the layers to the GPU:"
foreach ($s in "llm","embed") { Write-Host "   [$s]"; docker compose logs $s 2>&1 | Select-String -Pattern "offloaded|using device|CUDA0|no CUDA|failed to initialize CUDA" | Select-Object -Last 4 }
Write-Host "4) Image used (must contain 'cuda'):"; docker compose images llm
Write-Host "5) GPU memory used by the containers (the model needs > 2000 MiB):"; nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
Write-Host "Tip: while a check runs, 'nvidia-smi -l 1' shows GPU utilisation rising."
