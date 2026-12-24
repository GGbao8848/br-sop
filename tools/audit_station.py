"""Audit two completed station benchmark directories. Local files only."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def inspect(root, verify_db):
    stats = read(root/"benchmark.json")
    summaries = [read(p) for p in sorted(root.glob("piece-*/summary.json"))]
    log = [json.loads(s) for s in (root/"timeline.jsonl").read_text(encoding="utf8").splitlines()]
    result = []
    identities = []
    for piece in summaries:
        n = piece["number"]
        views = [e["green"] for e in log if e["kind"]=="display" and e["number"]==n and not e["waiting"]]
        if not views or views[0] or views[-1] != piece["checked"]:
            raise ValueError(f"Round {n}: display mismatch")
        parent = root/f"piece-{n:04d}"
        events = []
        for e in piece["events"]:
            media = [sha256((parent/e[k]).read_bytes()).hexdigest() if e.get(k) else None
                     for k in ("sideFile","topFile","clip")]
            events.append((e["joint"],e["state"],e["side"],e["top"],media))
            if verify_db:
                if e["round_id"] != piece["round_id"] or e["evidence_status"]!="ready" or None in media:
                    raise ValueError(f"Round {n}: incomplete evidence")
                identities.append((e["round_id"],e["event_id"]))
        result.append((n,piece["checked"],piece["issues"],piece["gaps"],events))
    if verify_db:
        with closing(sqlite3.connect((root/"shift.sqlite3").resolve().as_uri()+"?mode=ro",uri=True)) as db:
            if db.execute("PRAGMA integrity_check").fetchone()[0]!="ok" or db.execute("PRAGMA foreign_key_check").fetchall():
                raise ValueError("Invalid ledger")
            if db.execute("SELECT finished FROM sessions").fetchall()!=[(1,)]:
                raise ValueError("Shift not finalized")
            saved = db.execute("""SELECT round_id,e.id FROM inspection_events e
                JOIN rounds r ON e.round_id=r.id ORDER BY r.number,e.seq""").fetchall()
            actions = [(r["round_id"],r["event_id"]) for r in log if r["kind"]=="action"]
            if saved != identities or saved != actions:
                raise ValueError("Journal and report differ")
            for piece in summaries:
                points = db.execute("SELECT point FROM point_results WHERE round_id=? ORDER BY point",
                                    (piece["round_id"],)).fetchall()
                if [row[0] for row in points] != piece["checked"]:
                    raise ValueError("Point set differs")
    print(root.name, stats["frames"], [len(r[1]) for r in result], stats["actions"])
    for k in ("frame_to_tile_ms","judge_to_tile_ms","frame_to_decision_ms"):
        print(k, np.percentile(stats[k],[50,95]).round(1))
    return stats["frames"],result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before",type=Path)
    parser.add_argument("after",type=Path)
    args=parser.parse_args()
    if inspect(args.before,False)!=inspect(args.after,True):
        raise SystemExit("Regression: round, action, gap or media differences")
    print("Matched decisions, displayed progress, journal, screenshots and clips")
