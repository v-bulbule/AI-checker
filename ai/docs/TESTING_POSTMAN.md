# Run and test (MedGemma 1.5 + llama.cpp, 16K)

## Start
Needs Docker with Compose v2, about 8 GB free RAM and 12 GB disk (estimates).

    ./start.sh          # Linux / macOS
    .\start.ps1         # Windows PowerShell

The first run downloads the models, then starts `llm` (16K context), `embed` and `ai-service`. After that they restart with Docker.
NVIDIA GPU: after the first run, `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d`.
Port 8080 taken: add `AI_PORT=8090` to `.env` and change `baseUrl` in Postman.

Check the context size: `docker compose logs llm | grep -i n_ctx`

## Postman
1. Import `postman/ProCTTH_AI.postman_collection.json`.
2. In the collection's Variables set `apiKey` (the text after `backend:` in `.env`) and `adminKey` (after `admin:`). Save.
3. For requests 05 and 14, re-select the file in Body > form-data (`postman/demo_protocol.txt`, `postman/demo_source.png`).
4. Send in order. Wait for 06 to show `indexed` and resend 15 until `done`. On CPU a model call can take minutes.

A 200 means the request worked, not that the answer is right. Read the bodies: `UNABLE_TO_VERIFY` or an `error` field means the model step did not succeed.

## Your local backend
Call `http://localhost:8080` with header `X-API-Key: <backend key>`. If the backend itself runs in Docker, use `http://host.docker.internal:8080`
and change the port mapping from `127.0.0.1:...` so containers can reach it (Linux), or put both on one Docker network and use `http://ai-service:8080`.

## Errors
| Symptom | Check |
|---|---|
| `models` exits with an error | internet / disk; run start again (download resumes) |
| `llm` restarts | memory; set `MODEL_QUANT=Q4_K_S` in `.env` and remove the model volume |
| 401 | wrong key in Postman |
| 429 | rate limit; wait a minute |
| `/ready` degraded | `docker compose logs llm embed` |
