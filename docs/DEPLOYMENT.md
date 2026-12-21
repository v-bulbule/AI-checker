# Deployment

1. Copy `.env.example` to `.env`; generate keys with `openssl rand -hex 32`. With `ENV=production` the service refuses to start with auth disabled, short keys/secrets or wildcard CORS.
2. Run models: `ollama pull qwen3:4b nomic-embed-text medgemma1.5` (check exact tags with `ollama list`), or vLLM/llama.cpp.
3. `docker compose up -d --build`; check `GET /ready?deep=true`.
4. Put it behind HTTPS (nginx/Caddy/ALB). Mount `/data` on persistent storage and back it up. Run a single replica (documents/index/rate limits are local to the process).

## MedGemma for OCR
`OCR_VISION_MODE=auto` uses MedGemma only for handwriting/poor scans, `vision` forces it, `off` disables. Images are scaled to 896x896 by the model, so dense typed forms read better with PaddleOCR; test both on your real scans. Output is a transcript to be reviewed, not for clinical decisions. Test: `GET /v1/models/probe?target=vision`, then POST `/v1/sdv/jobs` with `mode=vision`.

## Context window (estimates - verify on your hardware)
| Setup | Practical `LLM_CONTEXT_WINDOW` |
|---|---|
| 8 GB GPU, Qwen3-4B | 16384 (32768 with fp8 KV cache) |
| 16-24 GB GPU | 32768-65536 |
| Model limits | Qwen3-4B 32K native (131K with YaRN), MedGemma 128K |
Longer context is slower and does not improve answers when the retrieved passages are short; raise it only if logs show truncation. For vLLM start with `--max-model-len` equal to the setting. For Ollama the service sends `num_ctx` itself.
