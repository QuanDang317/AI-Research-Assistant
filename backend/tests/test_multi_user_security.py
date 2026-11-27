import io
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import auth as auth_api
from app.config import Settings, settings
from app.core.security import hash_password, hash_token, verify_dummy_password, verify_password
from app.main import app
from app.models.paper import Paper
from app.models.refresh_token import RefreshToken
from app.models.user import User
from app.services import sample_library
from tests.test_parser_chunker import create_sample_academic_pdf


def _make_pdf_bytes(tmp_path: Path, filename: str = "paper.pdf", title: str = "Multi-User Security Paper") -> bytes:
    pdf_path = str(tmp_path / filename)
    create_sample_academic_pdf(pdf_path, title=title)
    with open(pdf_path, "rb") as f:
        return f.read()


# ---------------------------------------------------------------------------
# 1. Auth & Token Hardening
# ---------------------------------------------------------------------------


def test_register_login_me_and_validation_errors(api_client, register_user):
    # Weak passwords rejected (422)
    for weak_pw in ("short1A", "alllowercase123", "ALLUPPERCASE123", "NoDigitsHereABC"):
        _, _, res_weak = register_user(api_client, "weak@example.com", weak_pw, "Weak User")
        assert res_weak.status_code == 422

    # Valid registration -> 201
    headers, data, res_ok = register_user(api_client, "Alice@Example.com", "StrongPass#2026", "Alice Researcher")
    assert res_ok.status_code == 201
    assert data["token_type"] == "bearer"
    assert data["access_token"]
    assert data["user"]["email"] == "alice@example.com"
    assert res_ok.cookies.get("refresh_token")

    # Duplicate email (case-insensitive) -> 409
    _, _, res_dup = register_user(api_client, "alice@example.com", "StrongPass#2026", "Alice Clone")
    assert res_dup.status_code == 409

    # /me with Bearer token -> 200
    me_res = api_client.get("/api/v1/auth/me", headers=headers)
    assert me_res.status_code == 200
    assert me_res.json()["email"] == "alice@example.com"

    # Invalid password & unknown email return generic 401 message
    bad_pw_res = api_client.post(
        "/api/v1/auth/login",
        json={"email": "alice@example.com", "password": "WrongPassword#999"},
    )
    assert bad_pw_res.status_code == 401
    assert bad_pw_res.json()["detail"] == "Invalid email or password"

    unknown_res = api_client.post(
        "/api/v1/auth/login",
        json={"email": "nobody@example.com", "password": "WrongPassword#999"},
    )
    assert unknown_res.status_code == 401
    assert unknown_res.json()["detail"] == "Invalid email or password"

    # Valid login -> 200
    login_res = api_client.post(
        "/api/v1/auth/login",
        json={"email": "ALICE@example.com", "password": "StrongPass#2026"},
    )
    assert login_res.status_code == 200
    assert login_res.json()["access_token"]
    assert login_res.cookies.get("refresh_token")


def test_refresh_token_rotation_and_reuse_detection(register_user):
    with TestClient(app) as client:
        _, _, reg_res = register_user(client, "rotate@example.com", "StrongPass#2026", "Rotate User")
        assert reg_res.status_code == 201
        r1 = reg_res.cookies.get("refresh_token")
        assert r1

        # Rotate r1 -> r2
        client.cookies.clear()
        client.cookies.set("refresh_token", r1)
        rot_res = client.post("/api/v1/auth/refresh")
        assert rot_res.status_code == 200
        rot_data = rot_res.json()
        assert rot_data["access_token"]
        r2 = rot_res.cookies.get("refresh_token")
        assert r2 and r2 != r1

        # Reuse attack: replay already-used r1 -> 401 AND revokes entire token family
        client.cookies.clear()
        client.cookies.set("refresh_token", r1)
        reuse_res = client.post("/api/v1/auth/refresh")
        assert reuse_res.status_code == 401
        assert "reuse" in reuse_res.json()["detail"].lower()

        # Newer rotated token r2 from the compromised family must also be rejected -> 401
        client.cookies.clear()
        client.cookies.set("refresh_token", r2)
        victim_res = client.post("/api/v1/auth/refresh")
        assert victim_res.status_code == 401


def test_logout_and_logout_all_revoke_sessions(register_user):
    with TestClient(app) as client:
        headers, _, reg_res = register_user(client, "sessions@example.com", "StrongPass#2026", "Session User")
        assert reg_res.status_code == 201
        token_s1 = reg_res.cookies.get("refresh_token")
        assert token_s1

        # Create a second independent session via login
        client.cookies.clear()
        login_res = client.post(
            "/api/v1/auth/login",
            json={"email": "sessions@example.com", "password": "StrongPass#2026"},
        )
        assert login_res.status_code == 200
        token_s2 = login_res.cookies.get("refresh_token")
        assert token_s2 and token_s2 != token_s1

        # Logout session 1 only
        client.cookies.clear()
        client.cookies.set("refresh_token", token_s1)
        out_res = client.post("/api/v1/auth/logout")
        assert out_res.status_code == 200

        # Session 1 refresh token is revoked; session 2 still works
        client.cookies.clear()
        client.cookies.set("refresh_token", token_s1)
        assert client.post("/api/v1/auth/refresh").status_code == 401

        client.cookies.clear()
        client.cookies.set("refresh_token", token_s2)
        rot_s2 = client.post("/api/v1/auth/refresh")
        assert rot_s2.status_code == 200
        token_s2_new = rot_s2.cookies.get("refresh_token")
        assert token_s2_new

        # Login session 3 and call logout-all -> revokes both session 2 and session 3
        client.cookies.clear()
        login_s3 = client.post(
            "/api/v1/auth/login",
            json={"email": "sessions@example.com", "password": "StrongPass#2026"},
        )
        assert login_s3.status_code == 200
        token_s3 = login_s3.cookies.get("refresh_token")

        all_res = client.post("/api/v1/auth/logout-all", headers=headers)
        assert all_res.status_code == 200
        assert all_res.json()["revoked_count"] >= 2

        for revoked_tok in (token_s2_new, token_s3):
            client.cookies.clear()
            client.cookies.set("refresh_token", revoked_tok)
            assert client.post("/api/v1/auth/refresh").status_code == 401


def test_account_lockout_after_consecutive_failed_logins(api_client, register_user):
    _, _, reg_res = register_user(api_client, "lockme@example.com", "CorrectPass#2026", "Locked User")
    assert reg_res.status_code == 201

    for _ in range(settings.MAX_FAILED_LOGIN_ATTEMPTS):
        res_fail = api_client.post(
            "/api/v1/auth/login",
            json={"email": "lockme@example.com", "password": "WrongPassword#999"},
        )
        assert res_fail.status_code == 401

    # Even the correct password must now return 423 Locked
    res_locked = api_client.post(
        "/api/v1/auth/login",
        json={"email": "lockme@example.com", "password": "CorrectPass#2026"},
    )
    assert res_locked.status_code == 423
    assert "locked" in res_locked.json()["detail"].lower()


def test_login_rejects_password_over_128_chars(api_client):
    res = api_client.post(
        "/api/v1/auth/login",
        json={"email": "longpw@example.com", "password": "a" * 129},
    )
    assert res.status_code == 422

    stored = hash_password("StrongPass#2026")
    assert verify_password("a" * 200, stored) is False
    assert verify_dummy_password("a" * 200) is None


def test_lockout_counter_resets_after_expiry(api_client, db_session_local, register_user):
    _, _, reg_res = register_user(api_client, "expirelock@example.com", "CorrectPass#2026", "Expire Lock User")
    assert reg_res.status_code == 201

    for _ in range(settings.MAX_FAILED_LOGIN_ATTEMPTS):
        res_fail = api_client.post(
            "/api/v1/auth/login",
            json={"email": "expirelock@example.com", "password": "WrongPassword#999"},
        )
        assert res_fail.status_code == 401

    assert (
        api_client.post(
            "/api/v1/auth/login",
            json={"email": "expirelock@example.com", "password": "CorrectPass#2026"},
        ).status_code
        == 423
    )

    user = db_session_local.query(User).filter(User.email == "expirelock@example.com").first()
    assert user is not None
    user.locked_until = datetime.now(timezone.utc) - timedelta(minutes=1)
    db_session_local.commit()

    # After lockout expiry, a single typo must return 401 and reset failed_login_attempts to 1 (not 423)
    res_after_expiry = api_client.post(
        "/api/v1/auth/login",
        json={"email": "expirelock@example.com", "password": "WrongPassword#999"},
    )
    assert res_after_expiry.status_code == 401

    db_session_local.refresh(user)
    assert user.failed_login_attempts == 1
    assert user.locked_until is None

    res_ok = api_client.post(
        "/api/v1/auth/login",
        json={"email": "expirelock@example.com", "password": "CorrectPass#2026"},
    )
    assert res_ok.status_code == 200


def test_refresh_token_atomic_claim_revokes_family_on_race(
    db_session_local, monkeypatch, register_user
):
    with TestClient(app) as client:
        _, _, reg_res = register_user(client, "race@example.com", "StrongPass#2026", "Race User")
        assert reg_res.status_code == 201
        r1 = reg_res.cookies.get("refresh_token")
        assert r1

        r1_row = (
            db_session_local.query(RefreshToken)
            .filter(RefreshToken.token_hash == hash_token(r1))
            .first()
        )
        assert r1_row is not None

        sibling_raw = "sibling-rotated-token-in-same-family"
        sibling_row = RefreshToken(
            user_id=r1_row.user_id,
            token_hash=hash_token(sibling_raw),
            family_id=r1_row.family_id,
            expires_at=datetime.now(timezone.utc) + timedelta(days=7),
        )
        db_session_local.add(sibling_row)
        db_session_local.commit()

        real_ensure_utc = auth_api._ensure_utc
        race_injected = {"done": False}

        def _inject_concurrent_claim(dt):
            if not race_injected["done"]:
                race_injected["done"] = True
                (
                    db_session_local.query(RefreshToken)
                    .filter(RefreshToken.id == r1_row.id, RefreshToken.revoked_at.is_(None))
                    .update({"revoked_at": datetime.now(timezone.utc)}, synchronize_session=False)
                )
                db_session_local.commit()
            return real_ensure_utc(dt)

        monkeypatch.setattr(auth_api, "_ensure_utc", _inject_concurrent_claim)

        client.cookies.clear()
        client.cookies.set("refresh_token", r1)
        race_res = client.post("/api/v1/auth/refresh")
        assert race_res.status_code == 401
        assert "reuse" in race_res.json()["detail"].lower()

        db_session_local.expire_all()
        sibling_after = (
            db_session_local.query(RefreshToken)
            .filter(RefreshToken.id == sibling_row.id)
            .first()
        )
        assert sibling_after is not None
        assert sibling_after.revoked_at is not None

        client.cookies.clear()
        client.cookies.set("refresh_token", sibling_raw)
        assert client.post("/api/v1/auth/refresh").status_code == 401


def test_auth_rate_limiting_returns_429_with_retry_after(api_client, monkeypatch):
    monkeypatch.setattr(settings, "AUTH_RATE_LIMIT_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(settings, "AUTH_RATE_LIMIT_WINDOW_SECONDS", 60)

    for _ in range(3):
        res = api_client.post(
            "/api/v1/auth/login",
            json={"email": "ratelimit@example.com", "password": "SomePassword#123"},
        )
        assert res.status_code == 401

    res_limited = api_client.post(
        "/api/v1/auth/login",
        json={"email": "ratelimit@example.com", "password": "SomePassword#123"},
    )
    assert res_limited.status_code == 429
    assert "Retry-After" in res_limited.headers
    assert int(res_limited.headers["Retry-After"]) >= 1


def test_production_jwt_secret_enforcement():
    with pytest.raises(RuntimeError):
        Settings(ENVIRONMENT="production", JWT_SECRET_KEY="short").get_effective_jwt_secret()

    with pytest.raises(RuntimeError):
        Settings(ENVIRONMENT="production", JWT_SECRET_KEY="").get_effective_jwt_secret()

    valid_secret = "S" * 40
    assert Settings(ENVIRONMENT="production", JWT_SECRET_KEY=valid_secret).get_effective_jwt_secret() == valid_secret


def test_security_http_headers_present_on_health_and_app(api_client):
    for path in ("/health", "/app"):
        res = api_client.get(path, follow_redirects=True)
        assert res.status_code == 200
        assert res.headers.get("X-Content-Type-Options") == "nosniff"
        assert res.headers.get("X-Frame-Options") == "DENY"
        assert res.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
        assert res.headers.get("Permissions-Policy") == "camera=(), microphone=(), geolocation=()"
        csp = res.headers.get("Content-Security-Policy", "")
        assert "worker-src" in csp


# ---------------------------------------------------------------------------
# 2. Cross-Tenant Isolation (User A vs User B)
# ---------------------------------------------------------------------------


def test_unauthenticated_protected_endpoints_return_401(api_client):
    protected_calls = [
        ("GET", "/api/v1/auth/me", None),
        ("POST", "/api/v1/auth/logout-all", None),
        ("GET", "/api/v1/papers", None),
        ("POST", "/api/v1/papers/seed-samples", None),
        ("GET", "/api/v1/papers/x", None),
        ("GET", "/api/v1/papers/x/chunks", None),
        ("GET", "/api/v1/papers/x/file", None),
        ("POST", "/api/v1/papers/x/reindex", None),
        ("DELETE", "/api/v1/papers/x", None),
        ("POST", "/api/v1/search", {"query": "test"}),
        ("POST", "/api/v1/chat", {"query": "test"}),
        ("GET", "/api/v1/conversations", None),
        ("GET", "/api/v1/conversations/x", None),
        ("DELETE", "/api/v1/conversations/x", None),
        ("POST", "/api/v1/compare", {"paper_ids": ["p1", "p2"]}),
    ]
    for method, url, json_body in protected_calls:
        res = api_client.request(method, url, json=json_body)
        assert res.status_code == 401, f"{method} {url} returned {res.status_code}"

    res_upload = api_client.post(
        "/api/v1/papers/upload",
        files={"file": ("unauth.pdf", io.BytesIO(b"%PDF-1.4\n"), "application/pdf")},
    )
    assert res_upload.status_code == 401


def test_cross_tenant_isolation_between_user_a_and_user_b(
    tmp_path, api_client, auth_headers, second_user_headers
):
    pdf_bytes = _make_pdf_bytes(tmp_path, "shared_content.pdf", title="Plant Disease Isolation Study")

    # User A uploads paper P1
    up_a = api_client.post(
        "/api/v1/papers/upload",
        files={"file": ("shared_content.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        headers=auth_headers,
    )
    assert up_a.status_code == 200, up_a.text
    paper_a_id = up_a.json()["id"]

    # User A creates conversation C1
    chat_a = api_client.post(
        "/api/v1/chat",
        json={"query": "What accuracy did the plant disease model achieve?", "paper_ids": [paper_a_id]},
        headers=auth_headers,
    )
    assert chat_a.status_code == 200
    conv_a_id = chat_a.json()["conversation_id"]

    # User B sees empty paper list and 404 on every User A paper resource
    assert api_client.get("/api/v1/papers", headers=second_user_headers).json() == []
    assert api_client.get(f"/api/v1/papers/{paper_a_id}", headers=second_user_headers).status_code == 404
    assert api_client.get(f"/api/v1/papers/{paper_a_id}/chunks", headers=second_user_headers).status_code == 404
    assert api_client.get(f"/api/v1/papers/{paper_a_id}/file", headers=second_user_headers).status_code == 404
    assert api_client.post(f"/api/v1/papers/{paper_a_id}/reindex", headers=second_user_headers).status_code == 404
    assert api_client.delete(f"/api/v1/papers/{paper_a_id}", headers=second_user_headers).status_code == 404

    # User B search (normal & multi-query) returns 0 results for User A's content
    for use_multi in (False, True):
        search_b = api_client.post(
            "/api/v1/search",
            json={"query": "PlantVillage ResNet-50 97.5% accuracy", "use_multi_query": use_multi},
            headers=second_user_headers,
        )
        assert search_b.status_code == 200
        assert search_b.json()["total_results"] == 0
        assert search_b.json()["results"] == []

    # User B cannot access or continue User A's conversation C1
    assert api_client.get("/api/v1/conversations", headers=second_user_headers).json() == []
    assert api_client.get(f"/api/v1/conversations/{conv_a_id}", headers=second_user_headers).status_code == 404
    assert api_client.delete(f"/api/v1/conversations/{conv_a_id}", headers=second_user_headers).status_code == 404
    assert (
        api_client.post(
            "/api/v1/chat",
            json={"conversation_id": conv_a_id, "query": "Follow up"},
            headers=second_user_headers,
        ).status_code
        == 404
    )

    # New chat by User B retrieves 0 chunks from User A
    chat_b = api_client.post(
        "/api/v1/chat",
        json={"query": "PlantVillage ResNet-50 97.5% accuracy"},
        headers=second_user_headers,
    )
    assert chat_b.status_code == 200
    assert chat_b.json()["metadata"]["chunks_retrieved"] == 0
    assert chat_b.json()["citations"] == []
    assert chat_b.json()["retrieved_sources"] == []

    # User B uploads the IDENTICAL PDF -> succeeds with distinct paper_id (per-owner hash isolation)
    up_b = api_client.post(
        "/api/v1/papers/upload",
        files={"file": ("shared_content.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        headers=second_user_headers,
    )
    assert up_b.status_code == 200
    paper_b_id = up_b.json()["id"]
    assert paper_b_id != paper_a_id

    # User B cannot compare across User A's paper_id -> 404
    cmp_res = api_client.post(
        "/api/v1/compare",
        json={"paper_ids": [paper_b_id, paper_a_id]},
        headers=second_user_headers,
    )
    assert cmp_res.status_code == 404

    # User A's paper & conversation remain intact
    assert api_client.get(f"/api/v1/papers/{paper_a_id}", headers=auth_headers).status_code == 200
    assert api_client.get(f"/api/v1/conversations/{conv_a_id}", headers=auth_headers).status_code == 200


# ---------------------------------------------------------------------------
# 3. PDF Evidence File Endpoint & Path Traversal Defense (IMP-012)
# ---------------------------------------------------------------------------


def test_pdf_file_endpoint_and_path_traversal_defense(
    tmp_path, api_client, db_session_local, auth_headers
):
    pdf_bytes = _make_pdf_bytes(tmp_path, "evidence.pdf", title="Evidence Stream Paper")
    up_res = api_client.post(
        "/api/v1/papers/upload",
        files={"file": ("evidence.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        headers=auth_headers,
    )
    assert up_res.status_code == 200
    paper_id = up_res.json()["id"]

    # Owner streams PDF with proper headers
    file_res = api_client.get(f"/api/v1/papers/{paper_id}/file", headers=auth_headers)
    assert file_res.status_code == 200
    assert file_res.headers["content-type"].startswith("application/pdf")
    assert file_res.headers.get("cache-control") == "private, no-store"
    assert file_res.content.startswith(b"%PDF-")

    # Tamper file_path to an existing file outside UPLOAD_DIR -> blocked with 404
    outside_file = tmp_path / "outside_secret.pdf"
    outside_file.write_bytes(b"%PDF-1.4\nsecret")
    paper_row = db_session_local.query(Paper).filter(Paper.id == paper_id).first()
    paper_row.file_path = str(outside_file)
    db_session_local.commit()

    traversal_res = api_client.get(f"/api/v1/papers/{paper_id}/file", headers=auth_headers)
    assert traversal_res.status_code == 404


# ---------------------------------------------------------------------------
# 4. Sample Library Seed Endpoint (POST /api/v1/papers/seed-samples)
# ---------------------------------------------------------------------------


def test_seed_samples_endpoint_idempotency_and_tenant_isolation(
    api_client, monkeypatch, auth_headers, second_user_headers
):
    assert len(sample_library.SAMPLE_PAPERS) == 15
    monkeypatch.setattr(sample_library, "SAMPLE_PAPERS", sample_library.SAMPLE_PAPERS[:2])

    # User A seeds 2 sample papers
    seed_a1 = api_client.post("/api/v1/papers/seed-samples", headers=auth_headers)
    assert seed_a1.status_code == 200, seed_a1.text
    summary_a1 = seed_a1.json()
    assert summary_a1["seeded"] == 2
    assert summary_a1["skipped"] == 0
    assert summary_a1["total_papers"] == 2
    assert summary_a1["total_chunks"] > 0

    # Idempotent re-seed for User A skips existing papers
    seed_a2 = api_client.post("/api/v1/papers/seed-samples", headers=auth_headers)
    assert seed_a2.status_code == 200
    summary_a2 = seed_a2.json()
    assert summary_a2["seeded"] == 0
    assert summary_a2["skipped"] == 2
    assert summary_a2["total_papers"] == 2

    # User B starts empty and can independently seed their own isolated copies
    assert api_client.get("/api/v1/papers", headers=second_user_headers).json() == []
    seed_b = api_client.post("/api/v1/papers/seed-samples", headers=second_user_headers)
    assert seed_b.status_code == 200
    assert seed_b.json()["seeded"] == 2

    papers_a = api_client.get("/api/v1/papers", headers=auth_headers).json()
    papers_b = api_client.get("/api/v1/papers", headers=second_user_headers).json()
    assert len(papers_a) == 2
    assert len(papers_b) == 2
    assert {p["id"] for p in papers_a}.isdisjoint({p["id"] for p in papers_b})


# ---------------------------------------------------------------------------
# 5. Alembic Migration Round-Trip (IMP-011)
# ---------------------------------------------------------------------------


def test_alembic_migration_round_trip(tmp_path):
    backend_dir = Path(__file__).resolve().parents[1]
    db_path = tmp_path / "alembic_roundtrip.db"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_path.as_posix()}"
    env["PYTHONPATH"] = str(backend_dir)

    for args in (
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        [sys.executable, "-m", "alembic", "downgrade", "base"],
        [sys.executable, "-m", "alembic", "upgrade", "head"],
    ):
        proc = subprocess.run(
            args,
            cwd=str(backend_dir),
            env=env,
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"{args} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    conn = sqlite3.connect(str(db_path))
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        expected_tables = {
            "users",
            "refresh_tokens",
            "papers",
            "chunks",
            "conversations",
            "messages",
            "alembic_version",
        }
        assert expected_tables.issubset(tables)
        versions = [row[0] for row in conn.execute("SELECT version_num FROM alembic_version").fetchall()]
        assert versions == ["0001_initial_multi_user"]
    finally:
        conn.close()
