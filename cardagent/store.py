"""Local persistence for service requests (SQLite, standard library).

save() inserts the row, reads it back and validates it inside one transaction,
and returns it only after COMMIT succeeds. Any failure up to and including
COMMIT rolls back and raises StoreError, so an error never leaves a row behind.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import List

SCHEMA = """
CREATE TABLE IF NOT EXISTS service_requests (
    seq         INTEGER PRIMARY KEY,
    request_id  TEXT    NOT NULL UNIQUE,
    customer_id TEXT    NOT NULL,
    queue       TEXT    NOT NULL,
    sla_hours   INTEGER NOT NULL,
    summary     TEXT    NOT NULL,
    created_at  TEXT    NOT NULL
)"""
COLUMNS = ("request_id", "customer_id", "queue", "sla_hours", "summary", "created_at")


class StoreError(Exception):
    pass


class ServiceRequestStore:
    def __init__(self, path: Path):
        self.path = Path(path)

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), isolation_level=None)  # explicit transactions
        conn.execute(SCHEMA)
        return conn

    def _insert(self, conn: sqlite3.Connection, row: dict) -> None:
        conn.execute(f"INSERT INTO service_requests ({', '.join(COLUMNS)}) "
                     f"VALUES ({', '.join('?' * len(COLUMNS))})",
                     tuple(row[c] for c in COLUMNS))

    def _commit(self, conn: sqlite3.Connection) -> None:
        conn.execute("COMMIT")

    def save(self, customer_id: str, queue: str, sla_hours: int, summary: str,
             created_at: str) -> dict:
        """Insert, read back and validate inside one transaction, then commit.

        Any failure before or during COMMIT rolls the transaction back, so a
        StoreError always means no row exists. The row is returned only after
        COMMIT has succeeded.
        """
        try:
            with closing(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")  # serialises id allocation
                try:
                    seq = conn.execute(
                        "SELECT COALESCE(MAX(seq), 0) + 1 FROM service_requests").fetchone()[0]
                    row = {"request_id": f"SR-{seq:06d}", "customer_id": customer_id,
                           "queue": queue, "sla_hours": sla_hours, "summary": summary,
                           "created_at": created_at}
                    self._insert(conn, row)
                    saved = self._get(conn, row["request_id"])
                    if saved != row:
                        raise StoreError("service request read-back did not match")
                    self._commit(conn)
                except BaseException:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
        except (sqlite3.Error, OSError) as e:
            raise StoreError(f"service request not saved: {e.__class__.__name__}") from e
        return saved

    def _get(self, conn: sqlite3.Connection, request_id: str):
        cur = conn.execute(f"SELECT {', '.join(COLUMNS)} FROM service_requests "
                           f"WHERE request_id = ?", (request_id,))
        r = cur.fetchone()
        return dict(zip(COLUMNS, r)) if r else None

    def all_rows(self) -> List[dict]:
        if not self.path.exists():
            return []
        with closing(sqlite3.connect(str(self.path))) as conn:
            cur = conn.execute(f"SELECT {', '.join(COLUMNS)} FROM service_requests ORDER BY seq")
            return [dict(zip(COLUMNS, r)) for r in cur.fetchall()]
