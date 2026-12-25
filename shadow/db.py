"""SQLite access. Modules own their tables and create them with `ensure_schema`."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Iterator

from shadow import config


def connect() -> sqlite3.Connection:
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(config.DB_PATH, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


@contextmanager
def session() -> Iterator[sqlite3.Connection]:
    """Commit on success, roll back on error, always close."""
    connection = connect()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def ensure_schema(script: str) -> None:
    with session() as connection:
        connection.executescript(script)
