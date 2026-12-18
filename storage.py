"""Persistance locale SQLite, export .npy et sauvegarde automatique CSV."""
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

import numpy as np

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "assiduite.db"
DEFAULT_EXPORTS_DIR = Path(__file__).resolve().parent / "exports"


class LocalStore:
    """Stockage local chiffrable/purgeable des profils, séances et essais."""

    def __init__(self, db_path=DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_schema(self):
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS profiles (
                    id TEXT PRIMARY KEY,
                    embedding BLOB NOT NULL,
                    dim INTEGER NOT NULL,
                    sample_count INTEGER NOT NULL,
                    intra_consistency REAL NOT NULL,
                    consent_signed INTEGER NOT NULL DEFAULT 1,
                    consent_date TEXT NOT NULL DEFAULT '',
                    source_root TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS profile_hashes (
                    digest BLOB PRIMARY KEY,
                    person_id TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    course_name TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    threshold REAL NOT NULL,
                    auto_csv_path TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS attendance_records (
                    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                    person_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    recorded_at TEXT NOT NULL DEFAULT '',
                    validation_source TEXT NOT NULL DEFAULT '',
                    distance REAL,
                    latency_s REAL,
                    PRIMARY KEY (session_id, person_id)
                );
                CREATE TABLE IF NOT EXISTS trial_logs (
                    trial_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    trial_type TEXT NOT NULL,
                    expected_id TEXT NOT NULL,
                    predicted_id TEXT NOT NULL,
                    liveness_ok INTEGER NOT NULL,
                    liveness_score REAL NOT NULL,
                    distance REAL,
                    latency_s REAL NOT NULL,
                    blocked INTEGER NOT NULL,
                    notes TEXT NOT NULL DEFAULT ''
                );
                """
            )

    def save_profiles(self, profiles, preserve_consent=True):
        """Enregistre la bibliothèque d'embeddings moyens dans SQLite."""
        now = datetime.now().isoformat(timespec="seconds")
        with closing(self._connect()) as conn, conn:
            existing_consent = {}
            if preserve_consent:
                for row in conn.execute("SELECT id, consent_signed, consent_date FROM profiles"):
                    existing_consent[row["id"]] = (row["consent_signed"], row["consent_date"])
            conn.execute("DELETE FROM profile_hashes")
            conn.execute("DELETE FROM profiles")
            for idx, person_id in enumerate(profiles.ids):
                vector = np.asarray(profiles.matrix[idx], dtype=np.float32)
                signed, cdate = existing_consent.get(person_id, (1, datetime.now().date().isoformat()))
                consistency = float(profiles.consistency.get(person_id, 1.0))
                conn.execute(
                    """
                    INSERT INTO profiles (id, embedding, dim, sample_count, intra_consistency,
                                          consent_signed, consent_date, source_root, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        person_id,
                        vector.tobytes(),
                        int(vector.size),
                        int(profiles.counts[person_id]),
                        consistency,
                        int(signed),
                        cdate,
                        str(profiles.root) if profiles.root else "",
                        now,
                    ),
                )
            for digest, person_id in profiles.hash_owners.items():
                conn.execute(
                    "INSERT OR IGNORE INTO profile_hashes (digest, person_id) VALUES (?, ?)",
                    (sqlite3.Binary(digest), person_id),
                )

    def load_profile_rows(self):
        """Charge les embeddings, métadonnées et empreintes depuis SQLite."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, embedding, dim, sample_count, intra_consistency,
                       consent_signed, consent_date, source_root, updated_at
                FROM profiles ORDER BY id
                """
            ).fetchall()
            hashes = conn.execute("SELECT digest, person_id FROM profile_hashes").fetchall()
        records = []
        for row in rows:
            vector = np.frombuffer(row["embedding"], dtype=np.float32).copy()
            records.append(
                {
                    "id": row["id"],
                    "vector": vector,
                    "sample_count": row["sample_count"],
                    "consistency": row["intra_consistency"],
                    "consent_signed": bool(row["consent_signed"]),
                    "consent_date": row["consent_date"],
                    "source_root": row["source_root"],
                    "updated_at": row["updated_at"],
                }
            )
        hash_owners = {bytes(h["digest"]): h["person_id"] for h in hashes}
        return records, hash_owners

    def set_consent(self, person_id, signed):
        cdate = datetime.now().date().isoformat() if signed else ""
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "UPDATE profiles SET consent_signed = ?, consent_date = ? WHERE id = ?",
                (1 if signed else 0, cdate, person_id),
            )

    def save_session(self, session_id, course_name, started_at, threshold, auto_csv_path, rows):
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, course_name, started_at, threshold, auto_csv_path)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    course_name = excluded.course_name,
                    threshold = excluded.threshold,
                    auto_csv_path = excluded.auto_csv_path
                """,
                (session_id, course_name, started_at.isoformat(timespec="seconds"), float(threshold), str(auto_csv_path)),
            )
            conn.execute("DELETE FROM attendance_records WHERE session_id = ?", (session_id,))
            for record in rows:
                conn.execute(
                    """
                    INSERT INTO attendance_records
                        (session_id, person_id, status, recorded_at, validation_source, distance, latency_s)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        session_id,
                        record["person"],
                        record["status"],
                        record["time"],
                        record["source"],
                        record["distance"],
                        record["latency"],
                    ),
                )

    def list_sessions(self, limit=25):
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT s.session_id, s.course_name, s.started_at, s.threshold, s.auto_csv_path,
                       SUM(CASE WHEN a.status = 'Présent' THEN 1 ELSE 0 END) AS present_count,
                       COUNT(a.person_id) AS total_count
                FROM sessions s
                LEFT JOIN attendance_records a ON a.session_id = s.session_id
                GROUP BY s.session_id
                ORDER BY s.started_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def log_trial(self, trial_type, expected_id, predicted_id, liveness_ok, liveness_score, distance, latency_s, notes=""):
        blocked = 1 if (not liveness_ok or predicted_id == "Non reconnu") else 0
        now = datetime.now().isoformat(timespec="seconds")
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT INTO trial_logs
                    (created_at, trial_type, expected_id, predicted_id, liveness_ok,
                     liveness_score, distance, latency_s, blocked, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    trial_type,
                    expected_id,
                    predicted_id,
                    1 if liveness_ok else 0,
                    float(liveness_score),
                    None if distance is None else float(distance),
                    float(latency_s),
                    blocked,
                    notes,
                ),
            )

    def list_trials(self, limit=200):
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM trial_logs ORDER BY trial_id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def clear_trials(self):
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM trial_logs")

    def purge_all(self):
        """Suppression complète des données biométriques et journaux (droit à l'effacement)."""
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                DELETE FROM attendance_records;
                DELETE FROM sessions;
                DELETE FROM profile_hashes;
                DELETE FROM profiles;
                DELETE FROM trial_logs;
                """
            )


def export_npy_library(profiles, folder):
    """Exporte la bibliothèque d'embeddings au format .npy + index JSON."""
    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    npy_path = target / "bibliotheque_embeddings.npy"
    meta_path = target / "index_profils.json"
    np.save(npy_path, np.asarray(profiles.matrix, dtype=np.float32))
    payload = {
        "ids": list(profiles.ids),
        "counts": dict(profiles.counts),
        "consistency": {k: round(float(v), 4) for k, v in profiles.consistency.items()},
        "root": str(profiles.root) if profiles.root else "",
        "exported_at": datetime.now().isoformat(timespec="seconds"),
    }
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return npy_path, meta_path


def load_npy_library(folder):
    """Charge une bibliothèque exportée (.npy + index_profils.json)."""
    target = Path(folder)
    npy_path = target / "bibliotheque_embeddings.npy"
    meta_path = target / "index_profils.json"
    if not npy_path.is_file() or not meta_path.is_file():
        raise ValueError("Dossier invalide : bibliotheque_embeddings.npy et index_profils.json requis.")
    matrix = np.load(npy_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return matrix, meta
