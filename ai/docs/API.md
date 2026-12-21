# ProCTTH AI Service API v1

Base URL: your deployment, e.g. `https://ai.example.com`. Schema: `docs/openapi.json` (OpenAPI 3.1). JSON uses **camelCase**.

## Authentication
| Caller | Header |
|---|---|
| Backend / server | `X-API-Key: <key>` (or `Authorization: Bearer <key>`) |
| Browser (frontend) | `Authorization: Bearer <JWT>` signed by your backend with `AI_JWT_SECRET`; role claim `data_admin`/`admin` = admin |

Admin-only: upload/delete documents, `/v1/models/*`, `/v1/metrics`. `/health` and `/ready` are public. Never put an API key in browser code; use JWTs there.

## Errors
`{"error":{"code":"...","message":"...","details":...,"requestId":"..."}}` with status 401, 403, 404, 413, 415, 422, 429 (`Retry-After`), 503, 504. Quote `requestId` (also header `X-Request-Id`) when reporting problems.

## Endpoints
| Method & path | Purpose |
|---|---|
| GET `/health`, `/ready?deep=true` | liveness / readiness |
| GET `/v1/version` | service and prompt version |
| POST `/v1/convert/proctth` | ProCTTH export (+ saved values) -> form + answers + warnings |
| POST `/v1/check/proctth` | convert and check in one call |
| POST `/v1/check/field` | AI Check one question |
| POST `/v1/check/submission` | AI Check a submission; returns `results`, `formLevel`, `summary`, `coverage`, `skipped` |
| POST `/v1/check/stale`, `/v1/check/revalidate` | find out-of-date verdicts / re-run only those |
| POST `/v1/forms/validate` | validate AI config of a form |
| POST `/v1/forms/rules/propose` | model-proposed cross-field rules (human approval required) |
| POST/GET/DELETE `/v1/documents[/{id}]` | protocol documents (upload 202, poll `status`: `indexed`, `indexed_partial` = some pages unreadable, `failed`). Optional form fields `protocolNumber` (upload rejected if the document says another number), `protocolVersion`, `effectiveDate` |
| GET `/v1/documents/{id}/chunks` | the chunks the AI can read (stored separately from the uploaded file) |
| POST `/v1/documents/{id}/reindex` | rebuild ONLY this document's chunks from the stored upload (admin) |
| POST `/v1/documents/{id}/supersede?superseded=true` | mark a protocol version superseded: checks that select it become UNABLE_TO_VERIFY (admin) |
| POST `/v1/suggest/form` | **AI suggester** - call when a study/form is PUBLISHED: one cited entry hint per field from the protocol selected for the form |
| POST `/v1/suggest/field` | refresh one hint with the current answers (dynamic) |
| POST `/v1/documents/search` | search in protocol documents |
| POST `/v1/sdv/jobs`, GET `/v1/sdv/jobs/{id}` | read a source document (multipart `file`, `mode`=auto/ocr/vision) |
| POST `/v1/sdv/reconcile` | compare submission with source |
| POST `/v1/chat` | protocol assistant (stateless) |
| GET `/v1/models/config`, `/v1/models/probe?target=llm|vision`, `/v1/metrics` | admin |

## Verdicts
`PASS`, `FAIL`, `NEEDS_REVIEW`, `UNABLE_TO_VERIFY`, `NOT_APPLICABLE`. Model-only findings never produce FAIL. Always read `coverage`: it says how many questions were really checked, how many are required but blank, and why something was not checked (e.g. no protocol document linked).

## Example
```bash
curl -s https://ai.example.com/v1/check/proctth -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"proctthForm": {...export...}, "formValues": {"<fieldId>": "..."}, "options": {"enableAi": true, "knowledgeBaseIds": ["<docId>"]}}'
```
`options.knowledgeBaseIds` links protocol documents (upload via `/v1/documents`). Saved-value shapes are converted per `/v1/convert/proctth`; unsupported items are listed in `warnings` and `conversionWarnings`.
## Statelessness
The service never stores verdicts, queries or reviewer rejections. Persist results in your backend and send them back to `/v1/check/stale`.

## AI suggester (entry hints)
When a study is published, call `POST /v1/suggest/form` with the form. The protocol documents come from `form.protocolDocumentIds` (or a question's own `aiChecker.knowledgeBaseIds`). The response has one entry per field:

```json
{"questionId": "v2date", "status": "SUGGESTED", "text": "Enter a date within 7 days of the Day 1 visit.",
 "citation": "Protocol v2.0, p.12 (Protocol.pdf)", "quote": "Visit 2 must take place within 7 days of the Day 1 visit.", "evidenceStatus": "FOUND"}
```
Show `text` + `citation` in a line under the field. Store the hints with the published form version, together with `protocolDocuments[].sha256`; regenerate when a document changes. While data is being entered, `POST /v1/suggest/field` (with `submission`) returns a refreshed hint that may use values already entered ("within 7 days after the Day 1 date entered (2026-03-01)").
Statuses: `SUGGESTED` (show it), `NONE` (the protocol says nothing about this field: show nothing), `CONFLICTING` (several protocol versions selected), `UNAVAILABLE` (model down: show nothing, never block publishing). A hint is dropped unless its quote exists verbatim in the protocol passage the model was shown and every figure in it is in that text: a missing hint is harmless, a wrong one misleads data entry.

## Evidence status and trust
Every model-based verdict carries `evidenceStatus` (`FOUND`, `PARTIAL`, `INCOMPLETE`, `NONE`, `CONFLICTING`) and a `trace` (request id, prompt hash, model + digest, seed, retrieved chunk ids/coverage, raw-output hash). **A PASS against a protocol always lists the passage it was checked against; without one (or with NONE/INCOMPLETE/CONFLICTING evidence) the result is UNABLE_TO_VERIFY, never PASS.**
Verdicts carry `integrity` (HMAC). When you send `previousResults` back, and for every reviewer `rejection`, the HMAC must verify with `AI_RESULT_SIGNING_KEY` (`ai_api/integrity.py` shows the exact message formats); without the key, reuse is disabled in production.

## Who raises which query (EDC roles)
- **AI Checker = CDA (Clinical Data Associate).** Result fields: `raisedBy: "CDA"`, `queryCategory` (e.g. "Out-of-range value query"), `reviewMode` (`protocol` = checked against protocol text; `general` = no protocol text found, the entry was reviewed on its own merits and the reason says so), `suggestedQuery` (neutral, specific, restates the entered value, never proposes the answer).
- **AI SDV = CRA (Clinical Research Associate).** Each drafted query carries `raisedBy: "CRA"` and `category: "Source data verification (SDV) query"`.
- UI guidance: show a `general` review as "General review (no protocol rule found)", not as protocol compliance.


## ProCTTH-native, field-level and suggestion calls (December 2026)
| Call | Body (key fields) | Notes |
|---|---|---|
| `POST /v1/check/proctth` | `proctthForm`, `formValues`, **`fieldId`** | `fieldId` = check ONLY that field (all matrix rows). 422 `field_not_checkable` if unknown / layout / computed. |
| `POST /v1/suggest/proctth` | `proctthForm`, `options.knowledgeBaseIds` (the ONE protocol), optional `formValues`, **`fieldId`** / `fieldIds` | Response `byFieldId` is keyed by the ProCTTH field id. `source: "protocol"` (cited) or `"form"` (from the field's own setup). |
| `POST /v1/sdv/extract-fields` | `ocrText`, **`onlyLabels`** | Only the lines around those labels are read. |
| `POST /v1/sdv/mapping`, `/v1/sdv/reconcile` | **`questionIds`** | Only those questions are mapped / compared. |
| `GET /v1/activity` (admin) | - | `idleSeconds`, `busy`, `inFlight`, `queued`: real AI work only (probes, metrics, document reads do not count). Used by the idle shutdown. |
Template compatibility: every ProCTTH field type in the ENC-WH-2026-01 templates converts (multiline, singleline, datetime, name, checkbox, matrix...); `calculator`/`formula` are skipped (computed), `section`/`pagebreak` are layout. All `editChecks` are carried as context for the AI.
