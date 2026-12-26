import sqlite3
from pathlib import Path

class History:
    def __init__(self, path):
        self.path = Path(path)
        with self._connect() as db:
            db.execute("CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY, "
                       "model TEXT NOT NULL, label TEXT NOT NULL, confidence REAL NOT NULL, "
                       "created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)")

    def _connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def add(self, model, label, confidence):
        with self._connect() as db:
            db.execute("INSERT INTO predictions(model, label, confidence) VALUES (?, ?, ?)",
                       (model, label, confidence))

    def recent(self, limit=15):
        with self._connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT model,label,confidence,created_at FROM predictions ORDER BY id DESC LIMIT ?",
                (max(1, min(100, limit)),))]
