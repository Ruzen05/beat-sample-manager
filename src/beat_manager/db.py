"""Async SQLite database manager with WAL mode, foreign keys, and migrations."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(tz=UTC).replace(microsecond=0).isoformat()


class Database:
    """Async SQLite database wrapper with write locking and SQL migrations."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    @property
    def connection(self) -> aiosqlite.Connection:
        """Return the active database connection or raise if disconnected."""
        if self._conn is None:
            raise RuntimeError("Database is not connected. Call `await db.connect()` first.")
        return self._conn

    async def connect(self) -> None:
        """Open the SQLite connection, apply pragmas, and run pending migrations."""
        if self._conn is not None:
            return

        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        conn = await aiosqlite.connect(self.db_path)
        conn.row_factory = aiosqlite.Row
        await conn.execute("PRAGMA journal_mode=WAL;")
        await conn.execute("PRAGMA foreign_keys=ON;")
        await conn.execute("PRAGMA busy_timeout=5000;")
        await conn.commit()

        self._conn = conn
        await self.run_migrations()

    async def close(self) -> None:
        """Close the active SQLite connection if open."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    async def __aenter__(self) -> Database:
        await self.connect()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    @asynccontextmanager
    async def write_transaction(self) -> AsyncIterator[aiosqlite.Connection]:
        """Serialize mutating SQLite operations under an asyncio write lock."""
        conn = self.connection
        async with self._write_lock:
            try:
                yield conn
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

    async def run_migrations(self) -> list[str]:
        """Apply any unapplied `.sql` migration scripts in lexical order."""
        migration_files = sorted(MIGRATIONS_DIR.glob("*.sql"))
        applied_now: list[str] = []

        async with self.write_transaction() as conn:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version TEXT PRIMARY KEY,
                    applied_at TEXT NOT NULL
                )
                """
            )
            cursor = await conn.execute("SELECT version FROM schema_migrations")
            rows = await cursor.fetchall()
            already_applied = {str(row["version"]) for row in rows}

            for migration_path in migration_files:
                version = migration_path.name
                if version in already_applied:
                    continue

                sql = migration_path.read_text(encoding="utf-8")
                await conn.executescript(sql)
                # Re-assert connection pragmas after executescript resets implicit transactions.
                await conn.execute("PRAGMA foreign_keys=ON;")
                await conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                    (version, utc_now_iso()),
                )
                applied_now.append(version)

        return applied_now

    async def fetch_one(
        self, query: str, params: tuple[object, ...] | list[object] = ()
    ) -> aiosqlite.Row | None:
        """Execute a read query and return a single row."""
        cursor = await self.connection.execute(query, params)
        return await cursor.fetchone()

    async def fetch_all(
        self, query: str, params: tuple[object, ...] | list[object] = ()
    ) -> list[aiosqlite.Row]:
        """Execute a read query and return all matching rows."""
        cursor = await self.connection.execute(query, params)
        rows = await cursor.fetchall()
        return list(rows)
