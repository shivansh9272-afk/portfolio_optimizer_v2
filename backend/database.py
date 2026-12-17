"""
database.py
-----------
SQLite engine + session factory (SQLAlchemy 2.x).

Why SQLite: zero setup, a single file (data/wealthly.db) and more than fast
enough for one user. WAL journaling lets the API read while a background job
(price download, model training) writes.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """Declarative base class for all ORM models (see models.py)."""


def utcnow() -> datetime:
    """Naive UTC timestamp (SQLite has no time-zone type, so we store UTC)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def make_engine(db_path: Path) -> Engine:
    """Create the SQLite engine and apply connection-level PRAGMAs."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30},
        pool_pre_ping=True,
    )

    @event.listens_for(engine, "connect")
    def _set_pragmas(dbapi_conn, _record):  # pragma: no cover - trivial
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA journal_mode=WAL")      # concurrent readers + one writer
        cur.execute("PRAGMA synchronous=NORMAL")    # safe with WAL, much faster
        cur.execute("PRAGMA foreign_keys=ON")       # enforce FK constraints
        cur.execute("PRAGMA busy_timeout=30000")    # wait instead of 'database is locked'
        cur.close()

    return engine


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)


def init_db(engine: Engine) -> None:
    """Create all tables that don't exist yet, then add columns that newer
    versions of the app introduced to existing tables (idempotent)."""
    from . import models  # noqa: F401  (register models on Base.metadata)

    Base.metadata.create_all(engine)
    add_missing_columns(engine)


def add_missing_columns(engine: Engine) -> list[str]:
    """Tiny forward-only migration: ALTER TABLE ... ADD COLUMN for every model
    column missing from the database (e.g. ``securities.in_nifty50`` added in
    a later version), so an existing data/wealthly.db keeps working without
    re-downloading anything. Returns the columns that were added."""
    added = []
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            existing = {row[1] for row in conn.exec_driver_sql(f'PRAGMA table_info("{table.name}")')}
            if not existing:
                continue                                   # table was just created by create_all
            for col in table.columns:
                if col.name in existing:
                    continue
                ddl = f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {col.type.compile(engine.dialect)}'
                default = getattr(col.default, "arg", None)
                if default is not None and not callable(default):
                    literal = int(default) if isinstance(default, bool) else default
                    ddl += f" DEFAULT {literal!r}" if isinstance(literal, str) else f" DEFAULT {literal}"
                conn.exec_driver_sql(ddl)
                added.append(f"{table.name}.{col.name}")
            if added:
                for index in table.indexes:                # e.g. the index on a new column
                    index.create(conn, checkfirst=True)
    return added


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Transactional scope for background code: commit on success, rollback on error."""
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
