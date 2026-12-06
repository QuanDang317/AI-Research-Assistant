import hashlib
import math
import os
import re
from collections import Counter
from typing import Any, Dict, List, Optional

# Prevent accidental connections to external PostgreSQL or ./data/research.db during import
os.environ["DATABASE_URL"] = "sqlite:///:memory:"

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import app.db.qdrant as qdrant_db
import app.db.session as db_session

# Isolated in-memory SQLite engine shared across connections via StaticPool
TEST_ENGINE = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
db_session.enable_sqlite_foreign_keys(TEST_ENGINE)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=TEST_ENGINE)

db_session.engine = TEST_ENGINE
db_session.SessionLocal = TestingSessionLocal
db_session._db_is_fallback = True

# Pre-seed an isolated in-memory Qdrant client before importing routers that instantiate HybridRetriever
qdrant_db._qdrant_client_instance = QdrantClient(location=":memory:")
qdrant_db._qdrant_is_fallback = True

import app.models.chunk  # noqa: F401, E402
import app.models.conversation  # noqa: F401, E402
import app.models.message  # noqa: F401, E402
import app.models.paper  # noqa: F401, E402
import app.models.refresh_token  # noqa: F401, E402
import app.models.user  # noqa: F401, E402
from app.api import chat as chat_api  # noqa: E402
from app.api import papers as papers_api  # noqa: E402
from app.api import search as search_api  # noqa: E402
from app.config import settings  # noqa: E402
from app.core.rate_limit import api_rate_limiter, auth_rate_limiter  # noqa: E402
from app.db.session import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.services import retriever as retriever_service  # noqa: E402
from app.services.embedder import Embedder  # noqa: E402

_OFFLINE_STOPWORDS = frozenset({"the", "of", "and", "a", "an", "in", "on", "to", "for"})
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _hash64(value: str) -> int:
    digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


class DeterministicOfflineEmbedder:
    """
    Lightweight deterministic embedder for offline tests without cached model weights.
    Uses signed feature hashing for normalized dense vectors (default 384d) and
    stopword-filtered term-frequency hashing for sparse BM25-like vectors.
    """

    def __init__(
        self,
        dim: Optional[int] = None,
        dense_model_name: Optional[str] = None,
        sparse_model_name: Optional[str] = None,
    ) -> None:
        self.dim = dim
        self.dense_model_name = dense_model_name or settings.DENSE_EMBEDDING_MODEL
        self.sparse_model_name = sparse_model_name or settings.SPARSE_EMBEDDING_MODEL
        self._initialized = True

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return _TOKEN_RE.findall((text or "").lower())

    @classmethod
    def _content_tokens(cls, text: str) -> List[str]:
        return [tok for tok in cls._tokenize(text) if tok not in _OFFLINE_STOPWORDS]

    def _encode_dense(self, text: str) -> List[float]:
        dim = self.dim or settings.DENSE_EMBEDDING_DIM
        vec = [0.0] * dim
        tokens = self._content_tokens(text) or self._tokenize(text)

        for tok in tokens:
            h = _hash64(f"tok:{tok}")
            idx = h % dim
            sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
            vec[idx] += sign * 1.5

            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    gram = tok[i : i + 3]
                    gh = _hash64(f"ng3:{gram}")
                    g_idx = gh % dim
                    g_sign = 1.0 if ((gh >> 32) & 1) == 0 else -1.0
                    vec[g_idx] += g_sign * 0.5

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def _encode_sparse(self, text: str) -> Dict[str, List[Any]]:
        tokens = self._content_tokens(text)
        if not tokens:
            return {"indices": [], "values": []}

        counts = Counter(tokens)
        bucket_weights: Dict[int, float] = {}
        for tok, count in counts.items():
            idx = (_hash64(f"sp:{tok}") % 2_000_000) + 1
            weight = 1.0 + math.log1p(count)
            bucket_weights[idx] = bucket_weights.get(idx, 0.0) + weight

        sorted_items = sorted(bucket_weights.items(), key=lambda item: item[0])
        return {
            "indices": [idx for idx, _ in sorted_items],
            "values": [val for _, val in sorted_items],
        }

    def embed_texts(self, texts: List[str]) -> List[Dict[str, Any]]:
        if not texts:
            return []
        return [
            {
                "dense": self._encode_dense(t),
                "sparse": self._encode_sparse(t),
            }
            for t in texts
        ]

    def embed_query(self, query: str) -> Dict[str, Any]:
        results = self.embed_texts([query])
        if results:
            return results[0]
        return {"dense": [], "sparse": {"indices": [], "values": []}}


class DeterministicOfflineReranker:
    """
    Lightweight deterministic cross-encoder stub scoring (query, candidate) pairs
    by stopword-filtered token overlap, phrase bonus, and RRF tie-breaking.
    """

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or settings.RERANKER_MODEL_NAME
        self._initialized = True

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        if not candidates or top_k <= 0:
            return []

        q_tokens = DeterministicOfflineEmbedder._content_tokens(query)
        q_set = set(q_tokens)
        q_norm = " ".join(q_tokens)
        q_bigrams = {
            f"{q_tokens[i]} {q_tokens[i + 1]}" for i in range(len(q_tokens) - 1)
        }

        scored: List[Dict[str, Any]] = []
        for candidate in candidates:
            text = candidate.get("text", "")
            d_tokens = DeterministicOfflineEmbedder._content_tokens(text)
            d_set = set(d_tokens)
            d_norm = " ".join(d_tokens)

            overlap_count = len(q_set & d_set)
            rrf_tie = min(float(candidate.get("rrf_score") or 0.0) * 5.0, 0.25)

            if overlap_count == 0:
                score = -8.0 + rrf_tie
            else:
                overlap_ratio = overlap_count / max(1, len(q_set))
                phrase_bonus = 2.0 if (q_norm and len(q_tokens) >= 2 and q_norm in d_norm) else 0.0
                bigram_hits = sum(1 for bg in q_bigrams if bg in d_norm)
                bigram_bonus = 0.5 * min(bigram_hits, 4)
                score = overlap_ratio * 5.0 + phrase_bonus + bigram_bonus + rrf_tie

            cand_copy = dict(candidate)
            cand_copy["rerank_score"] = float(score)
            cand_copy["rerank_applied"] = True
            scored.append(cand_copy)

        scored.sort(key=lambda item: item["rerank_score"], reverse=True)
        return scored[:top_k]


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_registered_user(
    client: TestClient,
    email: str,
    password: str = "StrongPass#2026",
    full_name: str = "Researcher",
):
    response = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "full_name": full_name},
    )
    is_json = response.headers.get("content-type", "").startswith("application/json")
    data = response.json() if is_json else {}
    token = data.get("access_token", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return headers, data, response


@pytest.fixture(autouse=True)
def isolate_test_environment(request, tmp_path, monkeypatch):
    """
    Enforces strict per-test isolation across SQLite, Qdrant, upload storage,
    rate-limiter state, offline model stubs (unless marked @pytest.mark.real_models),
    and external LLM credentials so tests never touch data/research.db, data/papers/,
    live Qdrant, or external Gemini APIs.
    """
    auth_rate_limiter.reset()
    api_rate_limiter.reset()
    Base.metadata.drop_all(bind=TEST_ENGINE)
    Base.metadata.create_all(bind=TEST_ENGINE)

    monkeypatch.setattr(db_session, "engine", TEST_ENGINE)
    monkeypatch.setattr(db_session, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(db_session, "_db_is_fallback", True)
    app.dependency_overrides[get_db] = override_get_db

    monkeypatch.setattr(settings, "ENVIRONMENT", "test")
    isolated_qdrant = QdrantClient(location=":memory:")
    qdrant_db.init_qdrant_collection(isolated_qdrant)
    monkeypatch.setattr(qdrant_db, "_qdrant_client_instance", isolated_qdrant)
    monkeypatch.setattr(qdrant_db, "_qdrant_is_fallback", True)
    monkeypatch.setattr(qdrant_db, "get_qdrant_client", lambda: qdrant_db._qdrant_client_instance)
    monkeypatch.setattr(papers_api, "get_qdrant_client", lambda: qdrant_db._qdrant_client_instance)
    monkeypatch.setattr(retriever_service, "get_qdrant_client", lambda: qdrant_db._qdrant_client_instance)
    monkeypatch.setattr(search_api.retriever, "client", isolated_qdrant)
    monkeypatch.setattr(search_api.query_processor.retriever, "client", isolated_qdrant)
    monkeypatch.setattr(chat_api.retriever, "client", isolated_qdrant)

    use_real_models = bool(request.node.get_closest_marker("real_models"))
    if not use_real_models:
        offline_embedder = DeterministicOfflineEmbedder()
        offline_reranker = DeterministicOfflineReranker()
        monkeypatch.setattr(Embedder, "_instance", offline_embedder)
        monkeypatch.setattr(papers_api, "embedder", offline_embedder)
        monkeypatch.setattr(search_api.retriever, "_embedder", offline_embedder)
        monkeypatch.setattr(search_api.retriever, "_reranker", offline_reranker)
        monkeypatch.setattr(search_api.query_processor.retriever, "_embedder", offline_embedder)
        monkeypatch.setattr(search_api.query_processor.retriever, "_reranker", offline_reranker)
        monkeypatch.setattr(chat_api.retriever, "_embedder", offline_embedder)
        monkeypatch.setattr(chat_api.retriever, "_reranker", offline_reranker)

    upload_dir = tmp_path / "papers"
    upload_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))

    # Keep tests offline/deterministic unless a test explicitly mocks an LLM client
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    monkeypatch.setattr(chat_api.generator, "_client", None)
    monkeypatch.setattr(search_api.query_processor, "_gemini_client", None)

    try:
        yield
    finally:
        auth_rate_limiter.reset()
        api_rate_limiter.reset()
        app.dependency_overrides.clear()
        try:
            isolated_qdrant.close()
        except Exception:
            pass


@pytest.fixture
def db_session_local():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def api_client():
    with TestClient(app) as client:
        yield client


@pytest.fixture
def register_user():
    return create_registered_user


@pytest.fixture
def auth_user_session(api_client):
    headers, data, res = create_registered_user(
        api_client,
        email="user_a@research.local",
        password="StrongPassA#2026",
        full_name="User Alpha",
    )
    assert res.status_code == 201, res.text
    return headers, data["user"]


@pytest.fixture
def auth_headers(auth_user_session):
    return auth_user_session[0]


@pytest.fixture
def auth_user(auth_user_session):
    return auth_user_session[1]


@pytest.fixture
def second_user_session(api_client):
    headers, data, res = create_registered_user(
        api_client,
        email="user_b@research.local",
        password="StrongPassB#2026",
        full_name="User Beta",
    )
    assert res.status_code == 201, res.text
    return headers, data["user"]


@pytest.fixture
def second_user_headers(second_user_session):
    return second_user_session[0]
