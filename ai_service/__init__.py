"""ai_service: the AI utility, kept apart from any application.

What is in here                              What is NOT in here (the host application owns it)
------------------------------------------   --------------------------------------------------
ai_service.llm         model providers       databases / JSON repositories
ai_service.rag         knowledge-base        file uploads and where files live
                       pipeline (ingest +    users, roles, login, permissions
                       hybrid retrieval)     audit log, queries and their workflow
ai_service.ocr         OCR + vision          HTTP routes
ai_service.validation  rule layers, guardrails
ai_service.checker     AI checker, stale verdicts, rule proposals
ai_service.sdv         source-document reading, mapping, judging
ai_service.assistant   guard-railed chat

The host plugs its storage in through small ports: `ai_service.rag.VectorStore`, `ai_service.rag.DocumentLibrary`
and `ai_service.checker.ai_checker.CheckerHost`. Shared data shapes are in `ai_service.contracts`;
settings (LLM_*, EMBEDDING_*, OCR_*, ...) are in `ai_service.config`.
"""
__version__ = "1.0.0"
