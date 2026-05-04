import json
import sqlite3
import threading
import os
from typing import Optional, List, Dict, Any

from config import config
from models import MemoryItem, MemoryLayer


class MemoryRepository:
    def __init__(self):
        self._db: Optional[sqlite3.Connection] = None
        self._db_lock = threading.Lock()

    def initialize(self):
        os.makedirs(os.path.dirname(config.SQLITE_PATH), exist_ok=True)
        self._db = sqlite3.connect(config.SQLITE_PATH, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                layer TEXT NOT NULL,
                user_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata TEXT,
                memory_type TEXT,
                importance REAL DEFAULT 0.5,
                retrieval_count INTEGER DEFAULT 0,
                last_retrieved TEXT,
                forgetting_score REAL DEFAULT 0.0,
                birth_round INTEGER DEFAULT 0,
                retrieval_history TEXT
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS fact_index (
                memory_id TEXT PRIMARY KEY,
                facts TEXT NOT NULL,
                FOREIGN KEY (memory_id) REFERENCES memories(id)
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS profiles (
                user_id TEXT PRIMARY KEY,
                profile_data TEXT NOT NULL,
                last_updated TEXT
            )
        """)
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS skills (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT,
                content TEXT,
                confidence REAL DEFAULT 0.5,
                maturity_score REAL DEFAULT 0.0,
                usage_count INTEGER DEFAULT 0,
                created_at TEXT
            )
        """)
        self._db.commit()

    @property
    def db(self) -> Optional[sqlite3.Connection]:
        return self._db

    @property
    def lock(self) -> threading.Lock:
        return self._db_lock

    def save_memory(self, item: MemoryItem, facts: List[str]):
        if not self._db:
            return
        with self._db_lock:
            self._db.execute(
                "INSERT OR REPLACE INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (item.id, item.content, item.layer.value, item.user_id,
                 item.created_at, json.dumps(item.metadata, ensure_ascii=False),
                 item.memory_type, item.importance, item.retrieval_count,
                 item.last_retrieved, item.forgetting_score, item.birth_round,
                 json.dumps(item.retrieval_history))
            )
            self._db.execute(
                "INSERT OR REPLACE INTO fact_index VALUES (?, ?)",
                (item.id, json.dumps(facts, ensure_ascii=False))
            )
            self._db.commit()

    def delete_memory(self, memory_id: str):
        if not self._db:
            return
        with self._db_lock:
            self._db.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            self._db.execute("DELETE FROM fact_index WHERE memory_id = ?", (memory_id,))
            self._db.commit()

    def load_all_memories(self) -> List[MemoryItem]:
        if not self._db:
            return []
        items = []
        cursor = self._db.execute(
            "SELECT id, content, layer, user_id, created_at, metadata, "
            "memory_type, importance, retrieval_count, last_retrieved, "
            "forgetting_score, birth_round, retrieval_history FROM memories"
        )
        for row in cursor:
            retrieval_hist = []
            try:
                retrieval_hist = json.loads(row[12]) if row[12] else []
            except Exception:
                retrieval_hist = []
            items.append(MemoryItem(
                id=row[0], content=row[1], layer=MemoryLayer(row[2]),
                user_id=row[3], created_at=row[4],
                metadata=json.loads(row[5]) if row[5] else None,
                memory_type=row[6],
                importance=row[7] if row[7] is not None else 0.5,
                retrieval_count=row[8] if row[8] is not None else 0,
                last_retrieved=row[9],
                forgetting_score=row[10] if row[10] is not None else 0.0,
                birth_round=row[11] if row[11] is not None else 0,
                retrieval_history=retrieval_hist,
            ))
        return items

    def load_fact_index(self) -> Dict[str, List[str]]:
        if not self._db:
            return {}
        result = {}
        cursor = self._db.execute("SELECT memory_id, facts FROM fact_index")
        for row in cursor:
            result[row[0]] = json.loads(row[1])
        return result

    def save_profile(self, user_id: str, profile_dict: Dict[str, Any], last_updated: str):
        if not self._db:
            return
        with self._db_lock:
            self._db.execute(
                "INSERT OR REPLACE INTO profiles VALUES (?, ?, ?)",
                (user_id, json.dumps(profile_dict, ensure_ascii=False), last_updated)
            )
            self._db.commit()

    def load_profiles(self) -> Dict[str, Dict[str, Any]]:
        if not self._db:
            return {}
        result = {}
        cursor = self._db.execute("SELECT user_id, profile_data FROM profiles")
        for row in cursor:
            result[row[0]] = json.loads(row[1])
        return result

    def save_skill(self, skill_data: Dict[str, Any]):
        if not self._db:
            return
        with self._db_lock:
            self._db.execute(
                "INSERT OR REPLACE INTO skills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (skill_data["id"], skill_data["user_id"], skill_data["name"],
                 skill_data.get("description"), skill_data.get("content"),
                 skill_data.get("confidence", 0.5), skill_data.get("maturity_score", 0.0),
                 skill_data.get("usage_count", 0), skill_data.get("created_at"))
            )
            self._db.commit()

    def load_skills(self) -> List[Dict[str, Any]]:
        if not self._db:
            return []
        cursor = self._db.execute(
            "SELECT id, user_id, name, description, content, confidence, "
            "maturity_score, usage_count, created_at FROM skills"
        )
        return [
            {"id": r[0], "user_id": r[1], "name": r[2], "description": r[3],
             "content": r[4], "confidence": r[5], "maturity_score": r[6],
             "usage_count": r[7], "created_at": r[8]}
            for r in cursor
        ]

    def delete_skill(self, user_id: str, name: str):
        if not self._db:
            return
        with self._db_lock:
            self._db.execute("DELETE FROM skills WHERE user_id = ? AND name = ?", (user_id, name))
            self._db.commit()

    def update_memory_field(self, memory_id: str, **fields):
        if not self._db:
            return
        sets = ", ".join(f"{k} = ?" for k in fields)
        values = list(fields.values()) + [memory_id]
        with self._db_lock:
            self._db.execute(f"UPDATE memories SET {sets} WHERE id = ?", values)
            self._db.commit()


memory_repository = MemoryRepository()
