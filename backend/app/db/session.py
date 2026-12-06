import logging
import os
import re
import socket
from typing import Any, Dict
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.engine.url import make_url
from sqlalchemy.orm import declarative_base, sessionmaker
from app.config import PROJECT_ROOT, normalize_database_url, settings

logger = logging.getLogger(__name__)

Base = declarative_base()

_db_is_fallback: bool = False


def _redact_database_url(url: str) -> str:
    """Redact credentials from a database URL before logging."""
    try:
        return make_url(url).render_as_string(hide_password=True)
    except Exception:
        return re.sub(r"://[^/@]+@", "://***:***@", url)


def _sqlite_pragma_on_connect(dbapi_connection: Any, connection_record: Any) -> None:
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
    finally:
        cursor.close()


def _sqlite_file_pragma_on_connect(dbapi_connection: Any, connection_record: Any) -> None:
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA busy_timeout=30000")
    finally:
        cursor.close()


def enable_sqlite_foreign_keys(target_engine: Engine) -> None:
    """Attach a connect listener enforcing SQLite PRAGMA foreign_keys=ON and WAL mode for file DBs."""
    if target_engine.dialect.name != "sqlite":
        return
    is_memory = ":memory:" in str(target_engine.url)
    listener = _sqlite_pragma_on_connect if is_memory else _sqlite_file_pragma_on_connect
    if not event.contains(target_engine, "connect", listener):
        event.listen(target_engine, "connect", listener)


def get_engine() -> Engine:
    """Create the primary SQLAlchemy engine or fall back to SQLite when permitted."""
    global _db_is_fallback
    db_url = normalize_database_url(settings.DATABASE_URL)
    redacted_url = _redact_database_url(db_url)

    try:
        is_sqlite = db_url.lower().startswith("sqlite")
        is_postgres = db_url.lower().startswith("postgresql")

        if is_postgres and settings.local_fallback_enabled:
            parsed = make_url(db_url)
            if parsed.host:
                with socket.create_connection((parsed.host, parsed.port or 5432), timeout=0.25):
                    pass

        if is_sqlite:
            eng = create_engine(
                db_url,
                pool_pre_ping=True,
                connect_args={"check_same_thread": False},
            )
            enable_sqlite_foreign_keys(eng)
        elif is_postgres:
            eng = create_engine(
                db_url,
                pool_pre_ping=True,
                pool_size=settings.DB_POOL_SIZE,
                max_overflow=settings.DB_MAX_OVERFLOW,
                pool_recycle=settings.DB_POOL_RECYCLE,
            )
        else:
            eng = create_engine(
                db_url,
                pool_pre_ping=True,
            )

        with eng.connect():
            pass
        _db_is_fallback = False
        logger.info("Connected to primary database: %s", redacted_url)
        return eng
    except Exception as e:
        if not settings.local_fallback_enabled:
            logger.error(
                "Could not connect to primary database (%s) and local fallback is disabled: %s",
                redacted_url,
                e,
            )
            raise RuntimeError(
                f"Primary database connection failed ({redacted_url}) and local fallback is disabled."
            ) from e

        sqlite_path = PROJECT_ROOT / "data" / "research.db"
        logger.warning(
            "Could not connect to primary database (%s): %s. "
            "Falling back to local SQLite at %s",
            redacted_url,
            e,
            sqlite_path,
        )
        os.makedirs(sqlite_path.parent, exist_ok=True)
        sqlite_url = f"sqlite:///{sqlite_path.as_posix()}"
        fallback_eng = create_engine(sqlite_url, connect_args={"check_same_thread": False})
        enable_sqlite_foreign_keys(fallback_eng)
        _db_is_fallback = True
        return fallback_eng


def is_db_fallback() -> bool:
    """Return True when the active database engine is the local SQLite fallback."""
    return _db_is_fallback


engine = get_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def check_db_health() -> Dict[str, Any]:
    """Probe the active database connection with SELECT 1."""
    backend = "sqlite_fallback" if _db_is_fallback else engine.dialect.name
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return {
            "ok": True,
            "backend": backend,
            "is_fallback": _db_is_fallback,
            "error": None,
        }
    except Exception as e:
        return {
            "ok": False,
            "backend": backend,
            "is_fallback": _db_is_fallback,
            "error": str(e),
        }


def init_db() -> None:
    from app.models import Chunk, Conversation, Message, Paper, RefreshToken, User  # noqa: F401

    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
