import sqlite3
from pathlib import Path


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                name TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                char_count INTEGER NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                idx INTEGER NOT NULL,
                page INTEGER,
                text TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_files_user ON files(user_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_id, idx);
            CREATE TABLE IF NOT EXISTS usage (
                user_id INTEGER NOT NULL,
                day TEXT NOT NULL,
                units INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (user_id, day)
            );
            """
        )


def add_file(db_path: Path, user_id: int, name: str, stored_path: str,
             chunks: list[tuple[int | None, str]]) -> int:
    char_count = sum(len(text) for _, text in chunks)
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO files (user_id, name, stored_path, char_count) VALUES (?, ?, ?, ?)",
            (user_id, name, stored_path, char_count),
        )
        file_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO chunks (file_id, idx, page, text) VALUES (?, ?, ?, ?)",
            [(file_id, i, page, text) for i, (page, text) in enumerate(chunks)],
        )
    return file_id


def list_files(db_path: Path, user_id: int) -> list[dict]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT f.id, f.name, f.char_count, f.created_at,
                   COUNT(c.id) AS chunk_count, MAX(c.page) AS max_page
            FROM files f LEFT JOIN chunks c ON c.file_id = f.id
            WHERE f.user_id = ?
            GROUP BY f.id ORDER BY f.id
            """,
            (user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_file(db_path: Path, user_id: int, file_id: int) -> str | None:
    """Returns the stored path so the caller can remove it from disk."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT stored_path FROM files WHERE id = ? AND user_id = ?",
            (file_id, user_id),
        ).fetchone()
        if row is None:
            return None
        conn.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))
        conn.execute("DELETE FROM files WHERE id = ?", (file_id,))
    return row["stored_path"]


def get_chunks(db_path: Path, user_id: int, file_ids: list[int]) -> list[dict]:
    if not file_ids:
        return []
    placeholders = ",".join("?" for _ in file_ids)
    with _connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT c.id, c.file_id, c.idx, c.page, c.text, f.name AS file_name
            FROM chunks c JOIN files f ON f.id = c.file_id
            WHERE f.user_id = ? AND c.file_id IN ({placeholders})
            ORDER BY c.file_id, c.idx
            """,
            (user_id, *file_ids),
        ).fetchall()
    return [dict(r) for r in rows]


def source_label(chunk: dict) -> str:
    if chunk.get("page"):
        return f"{chunk['file_name']}، ص.{chunk['page']}"
    return chunk["file_name"]


def consume_usage(db_path: Path, user_id: int, units: int, daily_limit: int) -> tuple[bool, int]:
    """Atomically charge `units` against today's per-user AI budget.
    Returns (allowed, units_used_today). Protects the owner's shared AI
    quota when the bot is public."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT units FROM usage WHERE user_id = ? AND day = date('now')",
            (user_id,),
        ).fetchone()
        used = row["units"] if row else 0
        if used + units > daily_limit:
            return False, used
        conn.execute(
            """
            INSERT INTO usage (user_id, day, units) VALUES (?, date('now'), ?)
            ON CONFLICT(user_id, day) DO UPDATE SET units = units + excluded.units
            """,
            (user_id, units),
        )
    return True, used + units
