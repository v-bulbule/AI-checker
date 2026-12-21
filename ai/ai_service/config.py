"""Settings of the AI service.

Read from environment variables / a `.env` file in the working directory (the host application's `.env`
works as is: unknown keys are ignored). Hosts may also override values in code:

    from ai_service.config import settings
    settings.llm_model = "qwen2.5:7b"

Nothing in this file knows about users, databases or file storage: that is the host application's job.
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class AISettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # ---- LLM provider selection ----
    # "ollama" | "llamacpp" | "vllm" — swap with ONE env var (or from the AI Settings screen).
    llm_provider: str = "ollama"
    llm_model: str = "qwen3:4b"          # same as .env.example: one source of truth (was qwen2.5:7b here)
    # Reproducibility / audit: fixed sampling seed, and the model digest the validation was done with.
    # If LLM_MODEL_DIGEST is set and the server reports another digest, every AI check fails closed.
    llm_seed: int = 42
    llm_model_digest: str = ""
    llm_temperature: float = 0.0   # same input -> same verdict (0.1 let borderline cases flip between runs)
    llm_context_window: int = 16384
    # Optional: point chat / embeddings at another machine or port. Empty = the provider's default URL below.
    llm_base_url: str = ""
    embedding_base_url: str = ""

    # ---- Speed (mainly for small local models such as qwen3:1.7b) ----
    # Ollama "thinking" models (qwen3, deepseek-r1, ...) spend most of their time
    # in a hidden reasoning phase. For extraction/mapping that is pure waste, so
    # it is switched OFF by default (Ollama's `think: false`). Set true to re-enable.
    ollama_think: bool = False
    # Keep the model loaded in RAM between calls (no reload delay on each request).
    ollama_keep_alive: str = "30m"
    # Hard cap on generated tokens per call and on waiting time per call. A call
    # that exceeds the timeout is abandoned and the code-based fallback is used.
    llm_max_output_tokens: int = 2048
    llm_timeout_seconds: int = 120
    # Reliability: how many model calls may run at once, and how transient failures (dropped connection, 503) are retried.
    llm_max_concurrency: int = 2
    llm_queue_max_waiting: int = 50          # more waiting calls than this -> rejected fast (backpressure)
    llm_queue_timeout_seconds: float = 120.0 # max time a call may wait for a free model slot
    retrieval_timeout_seconds: float = 30.0  # embedding + search for one question
    request_timeout_seconds: float = 300.0   # whole single-field check, all stages
    llm_json_repair_attempts: int = 1        # re-ask once when the model returns malformed / invalid JSON
    retrieval_candidate_pool: int = 24       # candidates per method before reranking
    retrieval_cache_size: int = 256          # cached retrieval results / query embeddings
    llm_retry_attempts: int = 4
    llm_retry_backoff_seconds: float = 1.5
    # How many form fields are sent to the LLM in one mapping call. Small models
    # answer small batches faster and far more reliably than one giant prompt.
    mapping_batch_size: int = 10
    # "auto": read "Label: value" lines in code and call the LLM only when that is
    # not enough. "llm": always use the LLM as well. "code": never use the LLM.
    extraction_mode: str = "auto"
    # Text is sent to the model in parts of this many characters (a small model reads a short
    # part completely; one long page makes it stop after a few fields) ...
    extraction_chunk_chars: int = 2500
    # ... and each answer is capped. A field list is ~15 tokens per field.
    extraction_max_output_tokens: int = 1500
    mapping_max_output_tokens: int = 300

    # ---- AI Checker (query quality + speed) ----
    # True: a field with no check rule and no protocol document is NOT sent to the model
    # (nothing to compare against = nothing to query; saves a model call per field and
    # removes the "please re-verify" noise). False: the model also sees such fields.
    ai_check_skip_unruled_fields: bool = False     # False: a field without a rule or protocol gets a GENERAL review, not NOT_APPLICABLE
    # START-UP default of the admin toggle "Reuse previous results" (AI Model Settings page).
    # True : when the AI Check runs again on a field whose answer AND protocol / rules / form configuration are
    #        unchanged, the earlier AI verdict is reused (no new model call), and a finding a reviewer already
    #        rejected is not raised again as a query.
    # False: every run is evaluated afresh and a rejected finding may be raised again.
    ai_reuse_previous_results: bool = True
    # Protocol excerpts sent per check. More excerpts = the right rule is more likely to be in front
    # of the model; this is an ACCURACY setting, lower it only if speed matters more.
    ai_check_context_chunks: int = 5
    # Whole-form summary sent with every check: form title/description, every section and field
    # (answered / not answered / required-but-blank), with THIS field marked. Gives the model the
    # form's overall picture, not only sibling answers. Capped so a small model's context is safe.
    ai_check_form_summary: bool = True
    ai_check_form_summary_max_chars: int = 1800
    # Hard cap on the checker's JSON answer. It is ~100 tokens; 400 only stops a runaway.
    ai_check_max_output_tokens: int = 800
    # Retrieval relevance floor: share of the question's own terms a passage must contain. Below it a passage is
    # not evidence (-> evidence status NONE). Tune on the golden set (tests/golden).
    retrieval_min_coverage: float = 0.25
    # Retry budget for ONE field check (all layers together) and a circuit breaker for a failing model server.
    llm_request_retry_budget: int = 6
    llm_breaker_threshold: int = 5          # consecutive transient failures that open the breaker
    llm_breaker_cooldown_seconds: float = 30.0

    # ---- LangSmith tracing (paste your key to switch it on) ----
    # Get a key at https://smith.langchain.com/settings . With a key present every
    # LLM call, OCR step, extraction, mapping and reconciliation run shows up as a
    # trace with its exact inputs/outputs. Leave empty to keep tracing off.
    langsmith_api_key: str = ""
    langsmith_project: str = "ai-checker"
    # EU workspaces use https://eu.api.smith.langchain.com
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    # Set false to keep tracing off even when a key is present.
    langsmith_tracing: bool = True
    # Document text is clinical data. Set true to send traces WITHOUT inputs/outputs.
    langsmith_hide_io: bool = True        # default SAFE: trial data never leaves the server unless you opt in

    # Embeddings can be a different provider than chat (e.g. chat via vLLM, embeddings via Ollama).
    embedding_provider: str = "llamacpp"  # protocol embeddings run through the llama.cpp server only (Nomic text embedding)
    embedding_model: str = "nomic-embed-text"

    # ---- Local inference servers (the only supported providers) ----
    # Ollama
    ollama_base_url: str = "http://localhost:11434"

    # llama.cpp (llama-server) — OpenAI-compatible endpoint, note the /v1.
    # Start it with:  llama-server -m model.gguf --port 8080 -c 8192 --jinja
    llamacpp_base_url: str = "http://localhost:8080/v1"
    # Embeddings need their own llama-server (started with --embedding) because one
    # server instance loads one model. Falls back to llamacpp_base_url if empty.
    llamacpp_embedding_base_url: str = "http://localhost:8081/v1"
    llamacpp_api_key: str = "no-key"  # only checked if you start llama-server with --api-key

    # vLLM local OpenAI-compatible inference server.
    vllm_base_url: str = "http://127.0.0.1:8000/v1"
    vllm_api_key: str = "local-vllm-key"

    # ---- RAG ----
    rag_chunk_size: int = 1000
    rag_chunk_overlap: int = 150
    rag_top_k: int = 5

    # ---- OCR (PaddleOCR PP-OCRv6: small detector + medium recognizer) ----
    # The models download automatically on first use (see app/ocr/ocr_service.py).
    ocr_det_model: str = "PP-OCRv6_small_det"
    ocr_rec_model: str = "PP-OCRv6_medium_rec"
    # Offline machines: folders holding the already-downloaded models ("" = auto-download).
    ocr_det_model_dir: str = ""
    ocr_rec_model_dir: str = ""
    ocr_device: str = ""  # "" = auto, or e.g. "cpu", "gpu:0"
    # Load/download the OCR models when the server starts, not at the first upload.
    ocr_preload: bool = True
    # Used only if the engine reports no confidence scores.
    allow_other_embedding_providers: bool = False    # protocol embeddings: llama.cpp (Nomic) only
    ocr_default_reliability: int = 55     # engines that report no scores must NOT look reliable

    # ---- Handwriting / low-quality documents ----
    # Machine reading of handwriting is unreliable, so a document that looks
    # handwritten or poorly scanned is FLAGGED: its values are never used to raise
    # an automatic query, and a difference is shown as UNCLEAR ("check the paper").
    # A line counts as low-confidence below this recognition score (0-1) ...
    ocr_low_conf_line: float = 0.75
    # ... and the document is flagged when this share of lines is low-confidence
    # or the mean confidence is below ocr_handwriting_mean.
    ocr_low_conf_share: float = 0.25
    ocr_handwriting_mean: float = 0.80
    # Vision model second opinion for flagged images: "auto" | "off" | "always".
    # Set OCR_VISION_MODEL to a vision-capable model (e.g. medgemma1.5, qwen2.5vl:3b, gemma3:4b).
    # By default the vision call goes to the SAME provider as chat (LLM_PROVIDER). To run the vision
    # model on its own server (e.g. chat on vLLM, MedGemma on Ollama) set OCR_VISION_PROVIDER
    # (ollama | llamacpp | vllm) and, if it is not the provider's default URL, OCR_VISION_BASE_URL.
    # With OCR_VISION_PROVIDER set, OCR_VISION_MODEL is the model name sent to that server.
    # Empty OCR_VISION_MODEL = no vision.
    ocr_vision_mode: str = "auto"
    ocr_vision_model: str = ""
    ocr_vision_provider: str = ""
    ocr_vision_base_url: str = ""
    ocr_vision_api_key: str = ""      # only for a vLLM / llama.cpp vision server started with an API key
    ocr_vision_max_side: int = 2200   # px, longest side (small print needs resolution)
    ocr_vision_max_pages: int = 8
    # Ollama only: context for the vision call. Each page costs ~256 tokens on MedGemma/Gemma-3 models,
    # plus the prompt and the transcript, so 8 pages + a long transcript need well over 4096.
    ocr_vision_context_window: int = 16384
    # Cap on the transcript length and on the wait for one vision call (a long page can take minutes on CPU).
    ocr_vision_max_output_tokens: int = 4096
    ocr_vision_timeout_seconds: int = 300

    # ---- Protocol rule packs ----
    # Folder with version-specific rule packs (*.json). Empty = no packs unless the host passes them in.
    protocol_rules_dir: str = ""


settings = AISettings()
