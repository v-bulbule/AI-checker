# ProCTTH AI Service

Standalone AI service for ProCTTH: **AI Check** (answer validation against form rules and the study protocol), **AI SDV** (source-document reading with OCR + optional MedGemma vision model, and reconciliation), a protocol assistant, and a converter for ProCTTH form exports. The frontend and backend call it over HTTP.

- API reference: [docs/API.md](docs/API.md) - machine-readable schema: [docs/openapi.json](docs/openapi.json) (live at `/docs` when `DOCS_ENABLED=true`)
- Deploy: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) - GitHub steps: [docs/GITHUB.md](docs/GITHUB.md)

## Run locally
```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"            # add ".[ocr]" for PaddleOCR
cp .env.example .env                # edit keys, models
ENV=development uvicorn ai_api.main:app --port 8080
pytest -q
```
## Docker
```bash
docker compose up --build           # INSTALL_OCR=true in docker-compose.yml; set "false" for a small image
```
The service keeps only protocol documents, their vector index and SDV jobs (volume `/data`). The caller stores verdicts, queries and reviewer decisions.
