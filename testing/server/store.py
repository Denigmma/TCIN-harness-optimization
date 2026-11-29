"""Persist private participant sessions, paired conversations and votes."""

import hashlib
import json
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from fastapi import HTTPException

from .report import install_view


def digest(value):
    """Hash a high-entropy credential before persistence."""
    return hashlib.sha256(value.encode()).hexdigest()


def pack(value):
    """Serialize a JSON-compatible object with human-readable Unicode."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class Store:
    """Use short SQLite transactions and fenced turn leases."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY, name TEXT NOT NULL,
                    login TEXT NOT NULL UNIQUE, recovery TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS consents (
                    uid INTEGER PRIMARY KEY REFERENCES users,
                    version INTEGER NOT NULL, accepted REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tokens (
                    hash TEXT PRIMARY KEY, uid INTEGER NOT NULL REFERENCES users,
                    expires INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY, uid INTEGER NOT NULL REFERENCES users,
                    actor TEXT NOT NULL, harness TEXT NOT NULL, advisor TEXT NOT NULL,
                    active_side TEXT NOT NULL, created REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS turns (
                    chat TEXT NOT NULL REFERENCES chats, seq INTEGER NOT NULL,
                    request_id TEXT NOT NULL, prompt TEXT NOT NULL, attachments TEXT NOT NULL,
                    a TEXT, b TEXT, lease TEXT, expires REAL, error TEXT,
                    PRIMARY KEY(chat,seq), UNIQUE(chat,request_id)
                );
                CREATE TABLE IF NOT EXISTS attempts (
                    chat TEXT NOT NULL, seq INTEGER NOT NULL, lease TEXT NOT NULL,
                    side TEXT NOT NULL, started REAL NOT NULL, ended REAL,
                    status TEXT NOT NULL, error_type TEXT,
                    PRIMARY KEY(chat,seq,lease,side),
                    FOREIGN KEY(chat,seq) REFERENCES turns(chat,seq)
                );
                CREATE TABLE IF NOT EXISTS votes (
                    chat TEXT NOT NULL REFERENCES chats, seq INTEGER NOT NULL,
                    winner TEXT NOT NULL, tags TEXT NOT NULL, note TEXT NOT NULL,
                    submitted REAL NOT NULL, PRIMARY KEY(chat,seq)
                );
            """)
            install_view(db)

    @contextmanager
    def connect(self, *, write=False):
        """Commit or roll back all changes made inside the context."""
        db = sqlite3.connect(self.path, timeout=20, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def login(self, name, recovery):
        """Create an identity or restore it with the participant's recovery key."""
        token = secrets.token_urlsafe(32)
        issued = None
        with self.connect(write=True) as db:
            user = db.execute(
                "SELECT * FROM users WHERE login=?", (name.casefold(),)
            ).fetchone()
            if user is None:
                if recovery:
                    raise HTTPException(401, "Имя или код восстановления не совпали.")
                issued = secrets.token_urlsafe(18)
                uid = db.execute(
                    "INSERT INTO users(name,login,recovery) VALUES(?,?,?)",
                    (name, name.casefold(), digest(issued)),
                ).lastrowid
            else:
                if not secrets.compare_digest(user["recovery"], digest(recovery)):
                    raise HTTPException(
                        401, "Для входа под этим именем нужен код восстановления."
                    )
                uid = user["id"]
            db.execute(
                "INSERT OR IGNORE INTO consents VALUES(?,1,?)", (uid, time.time())
            )
            db.execute("DELETE FROM tokens WHERE expires < ?", (time.time(),))
            db.execute(
                "INSERT INTO tokens VALUES(?,?,?)",
                (digest(token), uid, time.time() + 86400 * 90),
            )
        return token, issued

    def identify(self, token):
        """Resolve the opaque session cookie."""
        with self.connect() as db:
            row = db.execute(
                "SELECT users.id,name FROM users JOIN tokens ON uid=users.id "
                "WHERE hash=? AND expires>? AND EXISTS "
                "(SELECT 1 FROM consents c WHERE c.uid=users.id AND c.version=1)",
                (digest(token), time.time()),
            ).fetchone()
        if not row:
            raise HTTPException(401, "Войдите по имени.")
        return dict(row)

    def logout(self, token):
        """Revoke this device's credential only."""
        with self.connect(write=True) as db:
            db.execute("DELETE FROM tokens WHERE hash=?", (digest(token),))

    @staticmethod
    def owned(db, uid, chat):
        """Perform the ownership check before exposing conversation data."""
        row = db.execute(
            "SELECT * FROM chats WHERE id=? AND uid=?", (chat, uid)
        ).fetchone()
        if not row:
            raise HTTPException(404, "Диалог не найден.")
        return row

    def create_chat(self, uid, actor, harness, advisor):
        """Randomize A/B assignment once for the whole conversation."""
        chat = secrets.token_urlsafe(15)
        with self.connect(write=True) as db:
            db.execute(
                "INSERT INTO chats VALUES(?,?,?,?,?,?,?)",
                (chat, uid, actor, harness, advisor, secrets.choice("ab"), time.time()),
            )
        return chat

    def list_chats(self, uid):
        """Return blinded summaries of this participant's conversations."""
        with self.connect() as db:
            rows = db.execute(
                """
                SELECT c.id,c.actor,c.harness,c.advisor,c.created,
                       COUNT(CASE WHEN t.a IS NOT NULL AND t.b IS NOT NULL THEN 1 END) AS completed,
                       (SELECT SUBSTR(prompt,1,64) FROM turns WHERE chat=c.id AND seq=1) AS title,
                       (SELECT COUNT(*) FROM votes WHERE chat=c.id) AS ratings
                FROM chats c LEFT JOIN turns t ON t.chat=c.id WHERE uid=?
                GROUP BY c.id ORDER BY c.created DESC
            """,
                (uid,),
            ).fetchall()
            return [dict(r) for r in rows]

    def inspect(self, uid, chat):
        """Expose answers together once both branches have completed."""
        with self.connect() as db:
            cfg = self.owned(db, uid, chat)
            turns = []
            for row in db.execute(
                "SELECT * FROM turns WHERE chat=? ORDER BY seq", (chat,)
            ):
                completed = bool(row["a"] and row["b"])
                active = row["lease"] and row["expires"] > time.time()
                turns.append(
                    {
                        "seq": row["seq"],
                        "request_id": row["request_id"],
                        "message": row["prompt"],
                        "files": [a["name"] for a in json.loads(row["attachments"])],
                        "a": json.loads(row["a"])["answer"] if completed else None,
                        "b": json.loads(row["b"])["answer"] if completed else None,
                        "status": "done"
                        if completed
                        else ("running" if active else "retry"),
                        "error": row["error"],
                    }
                )
            votes = [
                dict(r)
                for r in db.execute(
                    "SELECT seq,winner,tags,note FROM votes WHERE chat=? ORDER BY seq",
                    (chat,),
                )
            ]
            for v in votes:
                v["tags"] = json.loads(v["tags"])
        return {
            **{k: cfg[k] for k in ("id", "actor", "harness", "advisor")},
            "turns": turns,
            "votes": votes,
        }

    def claim(self, uid, chat, request_id, prompt, attachments, retry=False):
        """Reserve one turn, retaining completed branches after transient failures."""
        with self.connect(write=True) as db:
            cfg = dict(self.owned(db, uid, chat))
            row = db.execute(
                "SELECT * FROM turns WHERE chat=? AND request_id=?", (chat, request_id)
            ).fetchone()
            if row:
                if not retry and (
                    row["prompt"] != prompt or row["attachments"] != pack(attachments)
                ):
                    raise HTTPException(409, "Идентификатор запроса уже использован.")
                if row["a"] and row["b"]:
                    return None
                if row["lease"] and row["expires"] > time.time():
                    raise HTTPException(409, "Ответы ещё формируются.")
                seq = row["seq"]
                prompt, attachments = row["prompt"], json.loads(row["attachments"])
            else:
                if retry:
                    raise HTTPException(404, "Запрос не найден.")
                prev = db.execute(
                    "SELECT * FROM turns WHERE chat=? ORDER BY seq DESC LIMIT 1",
                    (chat,),
                ).fetchone()
                if prev and (not prev["a"] or not prev["b"]):
                    raise HTTPException(409, "Сначала завершите предыдущий запрос.")
                seq = prev["seq"] + 1 if prev else 1
                if seq > 10:
                    raise HTTPException(
                        409, "Диалог завершён. Можно поставить оценку или начать новый."
                    )
                db.execute(
                    "INSERT INTO turns(chat,seq,request_id,prompt,attachments) VALUES(?,?,?,?,?)",
                    (chat, seq, request_id, prompt, pack(attachments)),
                )
            db.execute(
                "UPDATE attempts SET status='interrupted', ended=? "
                "WHERE chat=? AND seq=? AND status='running'",
                (time.time(), chat, seq),
            )
            lease = secrets.token_hex(16)
            db.execute(
                "UPDATE turns SET lease=?,expires=?,error=NULL WHERE chat=? AND seq=?",
                (lease, time.time() + 120, chat, seq),
            )
            previous = db.execute(
                "SELECT a,b FROM turns WHERE chat=? AND seq=?", (chat, seq - 1)
            ).fetchone()
            jobs = {}
            for side in ("a", "b"):
                if row and row[side]:
                    continue
                before = (
                    json.loads(previous[side])
                    if previous
                    else {"history": [], "state": None}
                )
                jobs[side] = {"history": before["history"], "state": before["state"]}
                db.execute(
                    "INSERT INTO attempts(chat,seq,lease,side,started,status) "
                    "VALUES(?,?,?,?,?,'running')",
                    (chat, seq, lease, side, time.time()),
                )
            return cfg, seq, lease, jobs, prompt, attachments

    def record(self, chat, seq, lease, side, result):
        """Persist the successful branch independently of its counterpart."""
        if side not in ("a", "b"):
            raise ValueError("Unknown arm")
        with self.connect(write=True) as db:
            db.execute(
                f"UPDATE turns SET {side}=? WHERE chat=? AND seq=? AND lease=?",
                (pack(result), chat, seq, lease),
            )
            db.execute(
                "UPDATE attempts SET ended=?,status='done' "
                "WHERE chat=? AND seq=? AND lease=? AND side=? AND status='running'",
                (time.time(), chat, seq, lease, side),
            )

    def failed(self, chat, seq, lease, side, exc):
        """Keep fault types for retry audits without copying provider error payloads."""
        with self.connect(write=True) as db:
            db.execute(
                "UPDATE attempts SET ended=?,status='failed',error_type=? "
                "WHERE chat=? AND seq=? AND lease=? AND side=? AND status='running'",
                (time.time(), type(exc).__name__, chat, seq, lease, side),
            )

    def heartbeat(self, chat, seq, lease):
        """Renew a long-running provider call without holding a transaction open."""
        with self.connect(write=True) as db:
            db.execute(
                "UPDATE turns SET expires=? WHERE chat=? AND seq=? AND lease=?",
                (time.time() + 120, chat, seq, lease),
            )

    def release(self, chat, seq, lease, error):
        """Release only the lease acquired by the current runner."""
        with self.connect(write=True) as db:
            db.execute(
                "UPDATE turns SET lease=NULL,expires=NULL,error=? WHERE chat=? AND seq=? AND lease=?",
                (error, chat, seq, lease),
            )

    def vote(self, uid, chat, seq, winner, tags, note):
        """Attach the current blind vote to the exact paired transcript prefix."""
        with self.connect(write=True) as db:
            self.owned(db, uid, chat)
            latest = db.execute(
                "SELECT seq,a,b FROM turns WHERE chat=? ORDER BY seq DESC LIMIT 1",
                (chat,),
            ).fetchone()
            if (
                not latest
                or latest["seq"] != seq
                or seq < 5
                or not (latest["a"] and latest["b"])
            ):
                raise HTTPException(
                    409, "Оценка доступна после пяти полных пар ответов."
                )
            db.execute(
                "INSERT INTO votes VALUES(?,?,?,?,?,?) ON CONFLICT(chat,seq) DO UPDATE SET "
                "winner=excluded.winner,tags=excluded.tags,note=excluded.note,submitted=excluded.submitted",
                (chat, seq, winner, pack(tags), note, time.time()),
            )
