"""
DATABASE MODULE - SQLite untuk menyimpan hasil deteksi jalan rusak
"""

import sqlite3
import json
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "road_damage.db"


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row   # supaya hasil query bisa diakses seperti dict
    return conn


def init_db():
    """Buat tabel kalau belum ada."""
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS detections (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            filename       TEXT,
            priority_score REAL    NOT NULL,
            damage_count   INTEGER NOT NULL,
            damages        TEXT    NOT NULL,   -- JSON string
            latitude       REAL,
            longitude      REAL,
            address        TEXT,
            created_at     TEXT    NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def save_detection(filename: str, priority_score: float, damage_count: int,
                   damages: list, latitude: float = None,
                   longitude: float = None, address: str = None) -> int:
    """Simpan satu hasil deteksi, return ID yang baru dibuat."""
    conn = get_connection()
    cur  = conn.execute(
        """INSERT INTO detections
           (filename, priority_score, damage_count, damages,
            latitude, longitude, address, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            filename,
            priority_score,
            damage_count,
            json.dumps(damages),
            latitude,
            longitude,
            address,
            datetime.now().isoformat(timespec="seconds"),
        ),
    )
    conn.commit()
    new_id = cur.lastrowid
    conn.close()
    return new_id


def get_all_detections(order_by: str = "priority_score") -> list:
    """Ambil semua deteksi, diurutkan berdasarkan kolom tertentu."""
    allowed = {"priority_score", "created_at", "damage_count"}
    if order_by not in allowed:
        order_by = "priority_score"

    conn = get_connection()
    rows = conn.execute(
        f"SELECT * FROM detections ORDER BY {order_by} DESC"
    ).fetchall()
    conn.close()

    result = []
    for r in rows:
        d = dict(r)
        d["damages"] = json.loads(d["damages"])
        result.append(d)
    return result


def delete_detection(detection_id: int) -> bool:
    """Hapus satu deteksi berdasarkan ID."""
    conn = get_connection()
    cur  = conn.execute("DELETE FROM detections WHERE id = ?", (detection_id,))
    conn.commit()
    deleted = cur.rowcount > 0
    conn.close()
    return deleted


def get_stats() -> dict:
    """Statistik ringkas untuk dashboard."""
    conn = get_connection()
    row  = conn.execute("""
        SELECT
            COUNT(*)                          AS total,
            ROUND(AVG(priority_score), 2)     AS avg_score,
            ROUND(MAX(priority_score), 2)     AS max_score,
            SUM(damage_count)                 AS total_damages
        FROM detections
    """).fetchone()
    conn.close()
    return dict(row)
