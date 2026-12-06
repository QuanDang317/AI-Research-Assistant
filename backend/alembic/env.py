import logging
import os
import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.config import normalize_database_url, settings  # noqa: E402
from app.db.session import Base, _redact_database_url, enable_sqlite_foreign_keys  # noqa: E402
import app.models  # noqa: E402, F401

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

logger = logging.getLogger("alembic.env")
target_metadata = Base.metadata


def _resolve_database_url() -> str:
    raw = os.environ.get("DATABASE_URL") or config.get_main_option("sqlalchemy.url") or settings.DATABASE_URL
    return normalize_database_url(raw)


def _create_migration_engine() -> Engine:
    primary_url = _resolve_database_url()
    redacted_url = _redact_database_url(primary_url)

    try:
        connect_args = (
            {"check_same_thread": False}
            if primary_url.lower().startswith("sqlite")
            else {}
        )
        eng = create_engine(primary_url, pool_pre_ping=True, connect_args=connect_args)
        if eng.dialect.name == "sqlite":
            enable_sqlite_foreign_keys(eng)
        with eng.connect():
            pass
        return eng
    except Exception as exc:
        if not settings.local_fallback_enabled:
            raise RuntimeError(
                f"Alembic could not connect to database ({redacted_url}) and local fallback is disabled."
            ) from exc

        fallback_db_path = Path(BACKEND_DIR).parent / "data" / "research.db"
        logger.warning(
            "Alembic could not connect to primary database (%s): %s. Falling back to %s",
            redacted_url,
            exc,
            fallback_db_path,
        )
        os.makedirs(fallback_db_path.parent, exist_ok=True)
        fallback_eng = create_engine(
            f"sqlite:///{fallback_db_path.as_posix()}",
            connect_args={"check_same_thread": False},
        )
        enable_sqlite_foreign_keys(fallback_eng)
        return fallback_eng


def run_migrations_offline() -> None:
    url = _resolve_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=url.lower().startswith("sqlite"),
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = _create_migration_engine()

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            render_as_batch=(connectable.dialect.name == "sqlite"),
            compare_type=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
