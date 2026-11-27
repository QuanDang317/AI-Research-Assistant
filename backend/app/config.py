import logging
import os
import secrets
from pathlib import Path
from threading import Lock
from typing import List, Optional
from pydantic import Field, PrivateAttr
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_project_path(raw: str) -> str:
    """Resolve relative paths against PROJECT_ROOT while preserving absolute paths."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return str(PROJECT_ROOT)
    normalized = cleaned.replace("\\", os.sep)
    p = Path(normalized)
    if p.is_absolute():
        return str(p)
    return str((PROJECT_ROOT / p).resolve())


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(PROJECT_ROOT / ".env"), extra="ignore")

    APP_NAME: str = "AI Research Assistant"
    ENVIRONMENT: str = "development"
    DEBUG: bool = True

    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.8-flash"
    GEMINI_FALLBACK_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_TIMEOUT_SECONDS: float = 20.0

    # Database
    DATABASE_URL: str = "postgresql://user:password123@localhost:5432/research_db"

    # Qdrant Vector Database
    QDRANT_HOST: str = "localhost"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION_NAME: str = "papers"
    QDRANT_API_KEY: Optional[str] = None

    # Security & Runtime Controls
    CORS_ORIGINS: List[str] = Field(
        default_factory=lambda: [
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )
    ALLOW_LOCAL_FALLBACK: Optional[bool] = None
    MAX_UPLOAD_SIZE_MB: int = 25

    # Authentication & Token Controls
    JWT_SECRET_KEY: str = ""
    JWT_ALGORITHM: str = "HS256"
    JWT_ACCESS_TOKEN_EXPIRE_MINUTES: int = 15
    JWT_REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    COOKIE_SECURE: Optional[bool] = None
    AUTH_RATE_LIMIT_MAX_ATTEMPTS: int = 15
    AUTH_RATE_LIMIT_WINDOW_SECONDS: int = 60
    MAX_FAILED_LOGIN_ATTEMPTS: int = 5
    ACCOUNT_LOCKOUT_MINUTES: int = 15

    # Embedding Models
    # Default to bge-small (384 dim) for fast CPU inference, configurable to bge-large (1024 dim)
    DENSE_EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    DENSE_EMBEDDING_DIM: int = 384
    SPARSE_EMBEDDING_MODEL: str = "Qdrant/bm25"

    # Reranker Model
    RERANKER_MODEL_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    UPLOAD_DIR: str = "./data/papers"

    _ephemeral_jwt_secret: Optional[str] = PrivateAttr(default=None)
    _secret_lock: Lock = PrivateAttr(default_factory=Lock)

    @property
    def local_fallback_enabled(self) -> bool:
        if self.ALLOW_LOCAL_FALLBACK is not None:
            return self.ALLOW_LOCAL_FALLBACK
        return self.ENVIRONMENT.lower() in {"development", "dev", "local", "test"}

    @property
    def max_upload_size_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def default_sqlite_path(self) -> Path:
        return PROJECT_ROOT / "data" / "research.db"

    @property
    def cookie_secure_flag(self) -> bool:
        if self.COOKIE_SECURE is not None:
            return self.COOKIE_SECURE
        return not self.local_fallback_enabled

    def get_effective_jwt_secret(self) -> str:
        secret = (self.JWT_SECRET_KEY or "").strip()
        if secret:
            if not self.local_fallback_enabled and len(secret) < 32:
                raise RuntimeError(
                    "JWT_SECRET_KEY must be at least 32 characters when local fallback is disabled."
                )
            return secret

        if not self.local_fallback_enabled:
            raise RuntimeError(
                "JWT_SECRET_KEY must be configured when local fallback is disabled."
            )

        with self._secret_lock:
            if self._ephemeral_jwt_secret is not None:
                return self._ephemeral_jwt_secret

            if self.ENVIRONMENT.lower() != "test":
                dev_secret_path = str(PROJECT_ROOT / "data" / ".dev_jwt_secret")
                try:
                    if os.path.exists(dev_secret_path):
                        with open(dev_secret_path, "r", encoding="utf-8") as f:
                            persisted = f.read().strip()
                        if len(persisted) >= 32:
                            self._ephemeral_jwt_secret = persisted
                            logger.info(
                                "JWT_SECRET_KEY is not set; loaded persisted local dev secret from %s.",
                                dev_secret_path,
                            )
                            return self._ephemeral_jwt_secret

                    generated = secrets.token_urlsafe(48)
                    os.makedirs(os.path.dirname(dev_secret_path), exist_ok=True)
                    with open(dev_secret_path, "w", encoding="utf-8") as f:
                        f.write(generated)
                    self._ephemeral_jwt_secret = generated
                    logger.warning(
                        "JWT_SECRET_KEY is not set; generated and persisted a local dev secret at %s.",
                        dev_secret_path,
                    )
                    return self._ephemeral_jwt_secret
                except OSError as exc:
                    logger.warning(
                        "Could not persist local dev JWT secret at %s (%s); falling back to in-memory secret.",
                        dev_secret_path,
                        exc,
                    )

            self._ephemeral_jwt_secret = secrets.token_urlsafe(48)
            logger.warning(
                "JWT_SECRET_KEY is not set; generated a process-scoped ephemeral secret for local development. "
                "Active access tokens will be invalidated on restart."
            )
            return self._ephemeral_jwt_secret


settings = Settings()
