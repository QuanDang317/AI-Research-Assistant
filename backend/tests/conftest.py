import os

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
from app.core.rate_limit import auth_rate_limiter  # noqa: E402
from app.db.session import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.services import retriever as retriever_service  # noqa: E402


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
def isolate_test_environment(tmp_path, monkeypatch):
    """
    Enforces strict per-test isolation across SQLite, Qdrant, upload storage,
    rate-limiter state, and external LLM credentials so tests never touch
    data/research.db, data/papers/, live Qdrant, or external Gemini APIs.
    """
    auth_rate_limiter.reset()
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
