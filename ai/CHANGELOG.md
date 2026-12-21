# Changelog
## 1.3.0 - requirement list of December 2026
- ProCTTH template compatibility (all real field types, edit checks as context); field-level `fieldId` / `questionIds` / `onlyLabels`; `POST /v1/suggest/proctth` with form-setup fallback hints.
- RAG: question-focused dense query, IDF-weighted relevance (rare terms count), cached BM25, Nomic task prefixes, llama.cpp-only embeddings, stale-embedding detection; end-to-end tests in `tests/test_rag_end_to_end.py`.
- Docker: GPU by default (CUDA llama.cpp, -ngl, device reservation) + `docker-compose.cpu.yml` + `scripts/verify_gpu.*`; health-probe log noise removed (Docker probe 60 s).
- AWS: `GET /v1/activity`, idle shutdown after 10 minutes, wake Lambda, backend wake-and-wait, deploy with rollback, GitHub Actions workflow, `scripts/loadtest.py`.
## 1.2.0 - CDA / CRA roles, general review, repeated protocol search (prompt v9)
- **AI Checker = CDA.** Queries follow the data manager's types (`queryCategory`: missing data, data inconsistency, out-of-range, protocol compliance, visit window, AE clarification, medication, laboratory, eligibility) and are written in plain language: neutral, specific, never suggesting the answer. `raisedBy: "CDA"`.
- **AI SDV = CRA.** Drafted SDV queries use the CRA wording ("verify the original source record and clarify the discrepancy") and carry `raisedBy: "CRA"`, `category`.
- **No more NOT_APPLICABLE for a field without a rule or protocol text:** the field is searched again in different words (5 attempts), then reviewed in a labelled GENERAL review from the form data (field wording/range, other answers, form summary, edit checks). Missing/unreadable protocol documents still fail visibly.
- The form summary (now including the edit checks on the field) is always part of the prompt; it is the last thing shortened.

## 1.1.0 - production-readiness audit fixes + AI suggester (prompt v8)
See `docs/AUDIT_FIXES.md` for the item-by-item list (P1-P7, R1-R8, C1-C10, wrong-output modes, production cracks).
- **Fail-closed checker:** NO_ISSUE needs a named protocol passage and complete evidence; no relevance floor -> evidence NONE -> UNABLE_TO_VERIFY; low-confidence/out-of-scope/self-contradicting findings are amber, never green; "No" is never auto-passed from a field title (explicit `noneMeansNothing` opt-in).
- **Guardrails check meaning:** verbatim quote verified against the text the model was shown, limits compared in code (direction + units), invented limits withheld.
- **Retrieval/ingestion:** structure-aware chunker, protective compression, content hashes + protocol version in every cache key, partial/scanned documents reported (`indexed_partial`, OCR on empty pages), protocol-number check on upload, content sniffing.
- **Chunks are stored separately from the uploaded file** (`chunks/<documentId>.json`), with `/chunks` and `/reindex` endpoints; legacy `chunks.json` is migrated automatically.
- **AI suggester:** `/v1/suggest/form` and `/v1/suggest/field` (protocol-grounded entry hints under each field).
- Audit trail, signed verdict reuse, request id in logs, LangSmith hides inputs by default, model digest pin + seed, retry budget + circuit breaker, SDV circular guard fixed.
## 1.0.0
- Standalone HTTP API (`ai_api`): check, forms, ProCTTH converter, documents, SDV, chat, models, health/ready.
- API key + JWT authentication, rate limits, CORS, request ids, JSON logs, production safety checks.
- MedGemma (or any vision model) for OCR via `OCR_VISION_*` settings.
- Dockerfile, docker-compose, GitHub Actions (CI, image publish).
