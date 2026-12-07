"""SQLAlchemy engine, scoped session, and automatic SQLite initialization."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, scoped_session, sessionmaker

Base = declarative_base()

_engine = None
SessionLocal = scoped_session(sessionmaker(autocommit=False, autoflush=False))


def init_db(database_uri: str) -> None:
    """Initialize SQLAlchemy engine, bind scoped session, and create tables."""
    global _engine

    connect_args = {"check_same_thread": False} if database_uri.startswith("sqlite") else {}
    _engine = create_engine(database_uri, connect_args=connect_args, future=True)
    SessionLocal.remove()
    SessionLocal.configure(bind=_engine)

    # Import models before create_all so metadata includes Hazard
    import models  # noqa: F401

    Base.metadata.create_all(bind=_engine)


def get_session():
    """Return the active scoped SQLAlchemy session."""
    return SessionLocal()


def remove_session(exception=None) -> None:
    """Clean up scoped session at the end of a Flask request/teardown."""
    SessionLocal.remove()

