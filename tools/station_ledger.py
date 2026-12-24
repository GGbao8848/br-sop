"""One durable event journal per shift. No image data on the decision path."""
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4


SCHEMA = """
CREATE TABLE sessions (
    id TEXT PRIMARY KEY, source TEXT NOT NULL, wall TEXT NOT NULL,
    owner INTEGER NOT NULL, finished INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE rounds (
    id TEXT PRIMARY KEY, session_id TEXT REFERENCES sessions, number INTEGER UNIQUE,
    started TEXT NOT NULL, finished TEXT, status TEXT, point_order TEXT,
    issues TEXT DEFAULT '[]', gaps TEXT DEFAULT '[]'
);
CREATE TABLE inspection_events (
    id TEXT PRIMARY KEY, round_id TEXT NOT NULL REFERENCES rounds,
    seq INTEGER NOT NULL, payload TEXT NOT NULL, UNIQUE(round_id,seq)
);
CREATE TABLE point_results (
    round_id TEXT NOT NULL REFERENCES rounds, point TEXT NOT NULL,
    event_id TEXT NOT NULL REFERENCES inspection_events,
    PRIMARY KEY(round_id,point)
);
CREATE TABLE evidence (
    event_id TEXT PRIMARY KEY REFERENCES inspection_events,
    status TEXT NOT NULL, details TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE system_events (
    id INTEGER PRIMARY KEY, round_id TEXT REFERENCES rounds, kind TEXT, details TEXT
);
CREATE TABLE config_versions (
    session_id TEXT REFERENCES sessions, kind TEXT, details TEXT
);
"""


def pack(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


def alive(pid):
    if os.name == "nt":
        import ctypes as c
        kernel = c.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.restype = c.c_void_p
        handle = kernel.OpenProcess(0x100000, False, pid)
        if not handle:
            return c.get_last_error() != 87  # Access denied is not proof of exit.
        try:
            return kernel.WaitForSingleObject(c.c_void_p(handle), 0) != 0
        finally:
            kernel.CloseHandle(c.c_void_p(handle))
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class Ledger:
    def __init__(self, folder):
        self.path = Path(folder) / "shift.sqlite3"
        self.marker = self.path.with_name(".unclosed")
        self.id = uuid4().hex
        self._keeper = None

    def begin_shift(self):
        # A passive handle prevents last-close WAL checkpoints on every action.
        # Writers still have separate, synchronous FULL transaction connections.
        if self._keeper is not None:
            raise RuntimeError("班次已启动")
        keeper = sqlite3.connect(self.path, check_same_thread=False)
        try:
            keeper.execute("SELECT id FROM sessions").fetchall()
        except Exception:
            keeper.close()
            raise
        self._keeper = keeper

    def end_shift(self):
        if self._keeper is not None:
            self._keeper.close()
            self._keeper = None

    @contextmanager
    def transaction(self):
        with closing(sqlite3.connect(self.path, timeout=.75)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA synchronous=FULL")
            with db:
                yield db

    def create(self, source, wall):
        if self.path.exists():
            raise FileExistsError("班次目录已存在，不可覆盖")
        with self.transaction() as db:
            if db.execute("PRAGMA journal_mode=WAL").fetchone()[0] != "wal":
                raise OSError("本地数据库无法启用 WAL")
            db.executescript(SCHEMA)
            db.execute("INSERT INTO sessions VALUES (?,?,?,?,0)",
                       (self.id, source, wall.isoformat(), os.getpid()))
        self.marker.touch()

    def record(self, kind, data, rid=None):
        with self.transaction() as db:
            if kind in ("setup", "scene"):
                db.execute("INSERT INTO config_versions VALUES (?,?,?)",(self.id,kind,pack(data)))
            else:
                db.execute("INSERT INTO system_events(round_id,kind,details) VALUES (?,?,?)",
                           (rid,kind,pack(data)))

    def open_round(self, piece):
        with self.transaction() as db:
            db.execute("INSERT INTO rounds(id,session_id,number,started,status,point_order) VALUES (?,?,?,?,?,?)",
                       (piece.round_id,self.id,piece.number,piece.begin,piece.status,pack(piece.point_order)))

    def commit(self, rid, event):
        # One transaction reserves the evidence job and enforces one credit per point.
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM rounds WHERE id=? AND finished IS NULL AND session_id=?",
                              (rid,self.id)).fetchone():
                raise ValueError("轮次已归档或身份不符")
            seq = db.execute("SELECT coalesce(max(seq),0)+1 FROM inspection_events WHERE round_id=?",
                             (rid,)).fetchone()[0]
            event.update(round_id=rid, sequence=seq)
            db.execute("INSERT INTO inspection_events VALUES (?,?,?,?)",
                       (event["event_id"],rid,seq,pack(event)))
            if event["state"] == "hit":
                db.execute("INSERT INTO point_results VALUES (?,?,?)",
                           (rid,event["geometry"],event["event_id"]))
            db.execute("INSERT INTO evidence(event_id,status) VALUES (?, 'pending')",(event["event_id"],))
            return self.points(db,rid)

    @staticmethod
    def points(db,rid):
        return frozenset(r[0] for r in db.execute("SELECT point FROM point_results WHERE round_id=?", (rid,)))

    def assets(self, event, status):
        details = {k:v for k,v in event.items() if k.endswith(("File","Pic")) or k.startswith("clip")}
        with self.transaction() as db:
            changed = db.execute("""UPDATE evidence SET status=?,details=? WHERE event_id=? AND
                EXISTS (SELECT 1 FROM inspection_events WHERE id=? AND round_id=?)""",
                (status,pack(details),event["event_id"],event["event_id"],event["round_id"]))
            if not changed.rowcount:
                raise ValueError("留证轮次不匹配")

    def projection(self,piece):
        with self.transaction() as db:
            db.execute("UPDATE rounds SET finished=?,status=?,issues=?,gaps=? WHERE id=?",
                       (piece.end,piece.status,pack(sorted(piece.issues)),pack(piece.gaps),piece.round_id))
            rows=db.execute("""SELECT payload,details,status FROM inspection_events e
                JOIN evidence a ON a.event_id=e.id WHERE round_id=? ORDER BY seq""",(piece.round_id,))
            events=[dict(json.loads(r[0]), **json.loads(r[1]), evidence_status=r[2]) for r in rows]
            return self.points(db,piece.round_id),events

    def finish(self):
        with self.transaction() as db:
            if db.execute("SELECT 1 FROM evidence WHERE status='pending' LIMIT 1").fetchone():
                raise OSError("留证未完成，需恢复")
            db.execute("UPDATE sessions SET finished=1 WHERE id=?",(self.id,))
        self.marker.unlink(missing_ok=True)

    def claim(self):
        if not self.path.is_file():
            raise OSError("缺少班次数据库")
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT * FROM sessions").fetchone()
            if row["finished"]:
                self.marker.unlink(missing_ok=True)
                return None
            if alive(row["owner"]):
                return None
            self.id=row["id"]
            db.execute("UPDATE sessions SET owner=?",(os.getpid(),))
            db.execute("UPDATE evidence SET status='missing' WHERE status='pending'")
            rounds=list(db.execute("SELECT * FROM rounds ORDER BY number"))
            return row,rounds
