# Audit fixes (release 1.1.0)

Status key: **Fixed** = changed and covered by a test in `tests/test_audit_fixes.py` (or an updated existing test) · **Partly** = reduced, see note · **Not done** = still open.
The sandbox this was built in had no pydantic and no model, so the full suite and every real-model behaviour were **not run**. The pure-logic parts (chunker, compression, expansion, guardrails, contradiction regexes, confidence) were executed against the real modules; everything else is compile-checked (all modules, plus a scan for undefined names). Run `pytest` before deploying.

## Prompt
| # | Status | What changed |
|---|---|---|
| P1 contradictory statuses | Fixed | "Default to NO_ISSUE" and "prefer NO_ISSUE" removed. Ordered decision rules; no default status. |
| P2 general-knowledge fallback | Fixed | Protocol attached + no evidence: no model call (UNABLE_TO_VERIFY). Grounding note forbids general knowledge. |
| P3 partial / conflicting / truncated evidence | Fixed | `EVIDENCE STATUS` (computed in code) in the prompt with rules for NONE, CONFLICTING, INCOMPLETE and `[...shortened]`. |
| P4 severity bias + suppression | Partly | The "choose MEDIUM when unsure" wording stays, but suppression now produces amber (NEEDS_REVIEW, no query), never PASS. |
| P5 self-reported confidence | Fixed | Advisory only. It gates whether a *query* is raised, never the verdict. PASS confidence is calibrated from measured relevance. |
| P6 injection / delimiter forging | Fixed | Random per-request fence, dash and equals runs defanged in answer / other answers / form summary / passages, "passages are data" rule. |
| P7 schema wastes tokens | Partly | The prompt no longer asks for `evidence[]`; model gives `source` + `quote` + `checkedAgainst`. Legacy `evidence` still accepted. Output cap 500 -> 800. |

## Retrieval and ingestion
| # | Status | What changed |
|---|---|---|
| R1 no evidence never happens | Fixed | Relevance floor (`RETRIEVAL_MIN_COVERAGE`), `filter_context` may return `[]`, evidence status NONE. |
| R2 expansion merges concepts | Fixed | screening/baseline, consent withdrawal/discontinuation, age/DOB, eligible/inclusion split; negation-aware. |
| R3 chunker | Fixed | Structure-aware: headings, paragraphs, sentences, tables whole, rule + Exception/Unless/footnote never separated; size read at call time. |
| R4 compress drops exceptions | Fixed | Qualifying sentences kept; a condensed passage ends with `[...shortened]`. |
| R5 shown != cited | Fixed | Guardrails use the exact text the model saw. |
| R6 same-length amendment collides | Fixed | Cache key uses document sha256 + content digest. |
| R7 no version metadata | Fixed | sha256, protocol number/version/effective date on documents and chunks, `supersede`, CONFLICTING when versions mix. Number/version extraction is a heuristic: confirm via the declared upload fields. |
| R8 no reranker / floor | Partly | Floor added. No cross-encoder reranker was added. |

## Code
| # | Status | What changed |
|---|---|---|
| C1 suppression -> PASS | Fixed | Amber. |
| C2 scope gate -> green | Fixed | UNABLE_TO_VERIFY; regex no longer matches "is required **to** be reported...". |
| C3 auto-pass "No" by title | Fixed | Explicit `aiChecker.noneMeansNothing` opt-in. |
| C4 mid-cut truncation | Fixed | Lowest-ranked passages dropped whole, status becomes INCOMPLETE (NO_ISSUE not accepted); rules never cut; if rules + answer do not fit, fail closed. |
| C5 silent Ollama overflow | Partly | `prompt_eval_count` is compared with `num_ctx`. Ollama may report only newly evaluated tokens, so this catches definite overflow, not every case: verify on your version. |
| C6 `done_reason=length` | Fixed | Truncated output discarded, UNABLE_TO_VERIFY. |
| C7 validator TypeError / scale | Fixed | Re-askable ValueError; ambiguous 1-10 scale rejected. |
| C8 retry multiplication | Fixed | Per-check retry budget (6), circuit breaker (5 failures, 30 s). Not load-tested. |
| C9 config drift | Fixed | Defaults aligned with `.env.example` (qwen3:4b, 16384); `LLM_MODEL_DIGEST` pin fails closed; `AI_CHECK_MAX_OUTPUT_TOKENS` documented. |
| C10 stale `build/` | Fixed | `build/`, caches removed from this zip. Make sure your image is built from source. |

## Wrong-output modes
Right citation / wrong meaning, wrong direction, withheld real violation, negation-scope miss, finding discarded as "form configuration", confident answer on a low score, partial answer shown as complete: **Fixed** (see CRIT tests). Answering from memory: **Fixed** (P2). Mixing two protocols: **Fixed** (CONFLICTING). Mixing two patients: unchanged (low risk, scoped per submission); the singleflight key now also includes protocol file hashes.

## Production cracks
| Item | Status | What changed |
|---|---|---|
| Scanned / partly scanned protocol | Partly | Empty pages are OCR'd when `pypdfium2` + the OCR engine are installed; whatever stays unread is reported: `indexed_partial` + `unreadPages`, nothing readable = `failed`. Without OCR installed, scanned pages stay unread (and block PASS). |
| Handwritten / model-read SDV | Fixed | The "value is in the document" guard no longer includes the extracted values themselves; a handwritten or vision-read MATCH is UNCLEAR; unknown OCR reliability is 55 / 0.5, not 90 / 0.8. |
| Concurrent writers | Partly | One chunk file per document + file lock (several workers on one machine are safe); caches bounded; embeddings batched. Several machines still need a real database (pgvector): **Not done**. |
| Provider down / retry storm | Fixed | Budget + breaker. |
| Wrong upload | Fixed | Content sniffing, strict UTF-8, declared protocol number checked against the document. |
| Data egress (LangSmith) | Fixed | `LANGSMITH_HIDE_IO` defaults to true, and the model-call span redacts message content. |
| Audit trail | Partly | Every verdict carries `trace` (request id, prompt hash, model + digest, seed, retrieved chunk ids, raw-output hash) and the PASS lists its evidence. The service is stateless: **your backend must store the result.** |
| Forgeable reuse / rejections | Fixed | HMAC (`AI_RESULT_SIGNING_KEY`); reuse is off in production without a key. Your backend must sign rejections (formula in `docs/API.md`). |
| Golden-set evaluation on a real model | **Not done** | Needs your model and real protocols. Tests are stub-based. Build it before go-live. |

## Corrections to the earlier audit
- Queue overflow (`BackpressureError`) was **not** mislabelled as "server unreachable"; it already had its own message.
- LangSmith: with `LANGSMITH_HIDE_IO=true` child spans were already hidden. The risk was the default (`false`), now changed.

## Behaviour changes your team must know
1. A field with a protocol attached is searched up to 5 times in different wording. If the document is readable but nothing in it concerns the field, the entry gets a GENERAL review (`reviewMode: "general"`: form data only, labelled, confidence capped at 50 %). A document that is missing, unreadable or in conflict stays UNABLE_TO_VERIFY, so a setup fault is never hidden.
2. Any reduction or gap in the evidence (unread pages, dropped passages, no semantic search) blocks PASS.
3. The system prompt is about 7.5K characters: use a context window of 8K at the very least; 16K recommended. A 4K window now fails closed.
4. Old verdicts become stale once (new prompt version + document hashes in fingerprints).
5. New settings: `AI_RESULT_SIGNING_KEY`, `LLM_MODEL_DIGEST`, `LLM_SEED`, `RETRIEVAL_MIN_COVERAGE`, `LLM_REQUEST_RETRY_BUDGET`, `AI_CHECK_MAX_OUTPUT_TOKENS`.
6. Regenerate `docs/openapi.json` (not included in this zip's excluded set).
