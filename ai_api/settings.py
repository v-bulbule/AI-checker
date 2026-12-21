"""Settings of the HTTP API (server, auth, storage, limits).

Model / OCR / RAG settings belong to the AI package and live in `ai_service/config.py`; both read the same
environment (and `.env`), so there is one place to configure everything. See `.env.example`.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

API_VERSION = "1.0.0"


def _split(raw: str) -> list[str]:
    return [p.strip() for p in (raw or "").split(",") if p.strip()]


class ApiSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    # ---- Server ----
    env: str = "development"                      # "development" | "production"
    port: int = 8000
    log_level: str = "INFO"
    log_json: bool = True                         # one JSON object per log line (production log shippers)
    docs_enabled: bool | None = None              # /docs and /openapi.json. None = on in development, off in production
    cors_origins: str = ""                        # comma separated browser origins allowed to call the API
    root_path: str = ""                           # set when served under a prefix by a reverse proxy, e.g. /ai

    # ---- Storage ----
    data_dir: str = "./data"                      # documents, vector index, SDV jobs. Mount a persistent volume here.

    # ---- Authentication ----
    # Server-to-server keys: "name:key" or just "key", comma separated. Sent as `X-API-Key` or `Authorization: Bearer`.
    # NEVER put these in browser code: a key shipped to a browser is public. Browsers use a user JWT (below).
    api_keys: str = Field(default="", alias="AI_API_KEYS")
    admin_api_keys: str = Field(default="", alias="AI_API_ADMIN_KEYS")
    auth_disabled: bool = Field(default=False, alias="AI_API_AUTH_DISABLED")   # development only
    # User tokens issued by the ProCTTH backend, verified here (the browser sends `Authorization: Bearer <jwt>`).
    # HMAC key shared with the backend. With it, only verdicts this service signed and rejections the backend signed are
    # honoured for reuse. Without it, reuse is OFF in production (a forged "PASS" could otherwise be replayed).
    result_signing_key: str = Field(default="", alias="AI_RESULT_SIGNING_KEY")
    jwt_secret: str = Field(default="", alias="AI_JWT_SECRET")                 # HS* shared secret, or the PEM public key for RS*/ES*
    jwt_algorithms: str = Field(default="HS256", alias="AI_JWT_ALGORITHMS")
    jwt_audience: str = Field(default="", alias="AI_JWT_AUDIENCE")
    jwt_issuer: str = Field(default="", alias="AI_JWT_ISSUER")
    jwt_role_claim: str = Field(default="role", alias="AI_JWT_ROLE_CLAIM")
    jwt_subject_claim: str = Field(default="sub", alias="AI_JWT_SUBJECT_CLAIM")
    jwt_admin_roles: str = Field(default="data_admin,admin", alias="AI_JWT_ADMIN_ROLES")   # roles that may manage documents / models
    jwt_allowed_roles: str = Field(default="", alias="AI_JWT_ALLOWED_ROLES")               # empty = any valid token may call the API

    # ---- Limits ----
    max_upload_mb: int = 25
    max_json_body_mb: int = 8                     # forms with a long history of answers stay far below this
    rate_limit_per_minute: int = 240              # per caller, all endpoints. 0 = off
    rate_limit_heavy_per_minute: int = 30         # per caller, endpoints that call the model (check, sdv, chat, rules)
    check_batch_concurrency: int = 2              # parallel field checks inside one /check/submission call
    sdv_max_concurrent_jobs: int = 2
    sdv_job_ttl_hours: int = 48

    @property
    def is_production(self) -> bool:
        return self.env.strip().lower() == "production"

    @property
    def cors_origin_list(self) -> list[str]:
        return _split(self.cors_origins)

    @property
    def docs_on(self) -> bool:
        return (not self.is_production) if self.docs_enabled is None else bool(self.docs_enabled)

    @property
    def data_path(self) -> Path:
        p = Path(self.data_dir).resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def jwt_enabled(self) -> bool:
        return bool(self.jwt_secret.strip())

    def parsed_keys(self, admin: bool = False) -> list[tuple[str, str]]:
        """-> [(name, key)]"""
        out = []
        for i, item in enumerate(_split(self.admin_api_keys if admin else self.api_keys), 1):
            name, _, key = item.partition(":")
            out.append((name, key) if key else (f"{'admin' if admin else 'client'}-key-{i}", name))
        return out

    def production_problems(self) -> list[str]:
        """Unsafe settings that stop the server from starting when ENV=production."""
        problems = []
        if self.auth_disabled:
            problems.append("AI_API_AUTH_DISABLED must be false")
        if not self.auth_disabled and not (self.parsed_keys() or self.parsed_keys(admin=True) or self.jwt_enabled):
            problems.append("set AI_API_KEYS and/or AI_JWT_SECRET (nobody could call the API)")
        for name, key in self.parsed_keys() + self.parsed_keys(admin=True):
            if len(key) < 24:
                problems.append(f"API key '{name}' is shorter than 24 characters")
        if self.jwt_enabled and self.jwt_algorithms.upper().startswith("HS") and len(self.jwt_secret) < 32:
            problems.append("AI_JWT_SECRET is shorter than 32 characters")
        if "*" in self.cors_origin_list:
            problems.append("CORS_ORIGINS must list explicit origins, not *")
        return problems


@lru_cache
def get_settings() -> ApiSettings:
    return ApiSettings()
