"""Local per-piece evidence. Only the event worker writes reports and clips."""
import csv
import html
import json
import os
import subprocess
from datetime import datetime,timedelta
from threading import Lock
from uuid import uuid4
from station_ledger import Ledger
from pathlib import Path

from field_review import cv, np, COUNT, LABELS, VIEWS
import point_rules


def atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data if isinstance(data, bytes) else data.encode("utf8"))
    os.replace(tmp, path)


def write_clip(path, pairs):
    # Stream to an independent, short H.264 file. Never read an open MP4.
    import imageio_ffmpeg
    tmp = path.with_suffix(".part.mp4")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1536x432", "-r", "25",
           "-i", "-", "-an", "-vcodec", "libx264", "-threads", "1",
           "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) |
                          getattr(subprocess,"BELOW_NORMAL_PRIORITY_CLASS",0)) as proc:
        try:
            for frames in pairs:
                tiles = [cv.resize(img, (768,432)) if img is not None else
                         np.zeros((432,768,3), np.uint8) for img in frames]
                proc.stdin.write(np.hstack(tiles).tobytes())
            proc.stdin.close()
            if proc.wait(timeout=12):
                raise OSError("片段编码失败")
        finally:
            if proc.poll() is None:
                proc.kill()
    os.replace(tmp, path)


class Session:
    def __init__(self, out, start, source="实时判定",wall=None):
        self.out, self.start, self.source = out, start, source
        self.wall=wall or datetime.now()
        self.log_lock=Lock()
        self.pieces = {}
        self.ledger=Ledger(out)
        self.ledger.create(source,self.wall)
        self.failed=False
        self.log_error=False
        self.log("start",start,source=source)
        self.index()

    def stamp(self,at):
        return (self.wall+timedelta(seconds=at-self.start)).isoformat(" ",timespec="milliseconds")

    def log(self,kind,at,**values):
        data=dict(kind=kind,ms=round(1000*(at-self.start)),time=self.stamp(at),**values)
        if kind in ("setup","scene","gap","interruption"):
            self.ledger.record(kind,data,values.get("round_id"))
        try:
            with self.log_lock,(self.out/"timeline.jsonl").open("a",encoding="utf8") as f:
                f.write(json.dumps(data,ensure_ascii=False)+"\n")
        except OSError:
            # A failed secondary export must never undo a committed event.
            self.log_error=True

    def finish(self):
        if self.failed:
            raise OSError("本班存在写入异常，需要恢复")
        self.ledger.finish()

    def index(self):
        links = "".join(
            f'<a href="piece-{n:04d}/review.html"><b>第 {n} 轮　{count}/{COUNT} 已确认</b>'
            f'<span>{status}　{total} 条证据</span><small>{begin}　至　{end or "检测中"}</small></a>'
            for n,(count,status,total,begin,end) in reversed(self.pieces.items()))
        atomic(self.out/"review.html", '<!doctype html><meta charset="utf-8">'
               '<title>BR-SOP · 轮次复核</title><style>body{font:17px/1.8 Microsoft YaHei;'
               'background:#eef3f6;color:#123;margin:5%}a{display:block;background:white;'
               'border-left:5px solid #08786c;color:#06695e;padding:20px;margin:16px 0;'
               'text-decoration:none}span{float:right;color:#914315}small{display:block;color:#486473}</style>'
               f'<h1>BR-SOP　轮次复核</h1>{html.escape(self.source)}　·　{self.out.name}　·　仅视觉记录，不放行'
               + (links or "<p>等待工件到位</p>"))


class Piece:
    def __init__(self, session, number, at=None, point_order=None, *, restore=None):
        self.point_order = point_order
        self.session, self.number = session, number
        self.out = session.out/f"piece-{number:04d}"
        self.events = []
        self.round_id = f"{session.ledger.id}/{number}"
        self.checked = frozenset()
        self.interrupted = False
        self.gate = Lock()
        self.status = "检测中"
        self.begin=session.stamp(session.start if at is None else at)
        self.end=None
        self.issues = set()
        self.gaps = []
        if restore is None:
            session.ledger.open_round(self)
        else:
            self.round_id=restore["id"]
            self.begin=restore["started"]
            self.end=restore["finished"] or datetime.now().isoformat(timespec="milliseconds")
            self.status=restore["status"] if restore["finished"] else "中断归档"
            self.issues=set(json.loads(restore["issues"]))
            self.gaps=json.loads(restore["gaps"])
            if not restore["finished"]:
                self.issues.add("异常退出，原轮次已冻结，禁止续算")
            with session.ledger.transaction() as db:
                self.checked=session.ledger.points(db,self.round_id)

    def interrupt(self):
        with self.gate:
            self.interrupted=True

    def commit(self,event,identity=None):
        with self.gate:
            if self.interrupted:
                event.update(state="unknown",geometry="unknown",joint="",votes=0,
                             reason="轮次中断，待复核")
            _,info=self.check_action(event)
            event["event_id"]=identity or uuid4().hex
            self.checked=self.session.ledger.commit(self.round_id,event)
            return self.checked,info


    def next_target(self, accepted):
        return point_rules.next_target(self.point_order, accepted)

    def check_action(self, event):
        """Apply the point rule to this piece's decision prefix before logging."""
        good, changes, info = point_rules.decide_point(
            self.point_order, set(self.checked), event["geometry"], event["state"],
        )
        event.update(changes)
        event.update(info)
        return good, info

    def publish(self):
        self.out.mkdir(exist_ok=True)
        if getattr(self.session,"log_error",False):
            self.issues.add("时间线写入失败，以数据库为准")
        accepted,self.events=self.session.ledger.projection(self)
        for e in self.events:
            if e["evidence_status"] in ("failed","missing"):
                self.issues.add("留证不完整，请复核原片")
                e.setdefault("clipNote","留证未完成，请复核原片")
        plain = [{k:v for k,v in r.items() if not k.endswith("Pic")} for r in self.events]
        missing=sorted(set(LABELS[:COUNT])-accepted)
        pending=bool(missing or self.issues or self.gaps or any(
            e["state"] in ("unknown","out_of_order") or e["evidence_status"]=="pending" for e in self.events))
        data = dict(source=self.session.source, run=f"第 {self.number} 轮 · {self.status}",
                    number=self.number,round_id=self.round_id,begin=self.begin,end=self.end,status=self.status,
                    checked=sorted(accepted),needs_review=pending,
                    target_count=COUNT, missing=missing,
                    events=plain, gaps=self.gaps, issues=sorted(self.issues),
                    incomplete=bool(self.issues or self.gaps or (self.end and missing)))
        if self.point_order is not None:
            data.update(point_order=self.point_order, next_expected=self.next_target(accepted),
                        order_errors=sum(e["state"] == "out_of_order" for e in self.events))
        if plain:
            temp = self.out/"events.tmp"
            with temp.open("w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in plain for k in r)))
                writer.writeheader()
                writer.writerows(plain)
            try:os.replace(temp,self.out/"events.csv")
            except PermissionError:
                # An operator may have the CSV open in Excel during inspection.
                self.issues.add("CSV 被占用，请查看网页记录")
                data.update(issues=sorted(self.issues),incomplete=True)
        atomic(self.out/"summary.json", json.dumps(data,ensure_ascii=False,indent=2))
        template = Path(__file__).with_name("dual_review_1214.html").read_text(encoding="utf8")
        data["events"] = self.events
        encoded = json.dumps([data],ensure_ascii=False).replace("<","\\u003c")
        atomic(self.out/"review.html", template.replace("/*DATA*/",encoded))
        status=self.status
        if pending:status+=" · 需复核"
        self.session.pieces[self.number] = (len(accepted),status,len(plain),self.begin,self.end)
        self.session.index()

    def verify_event(self,event):
        if event.get("round_id") != self.round_id:
            raise ValueError("留证任务与轮次不符")

    def screenshots(self, event, images):
        self.verify_event(event)
        # Sequence was assigned at commit, independent of archive lag.
        self.out.mkdir(exist_ok=True)
        stem = f"{event['sequence']:04d}"
        for v, img in images.items():
            if img is None:
                continue
            ok, buf = cv.imencode(".jpg",img,[cv.IMWRITE_JPEG_QUALITY,96])
            if not ok:
                raise OSError("截图编码失败")
            name = stem+"-"+v+".jpg"
            atomic(self.out/name,buf.tobytes())
            event[v+"File"]=name
            event[v+"Pic"] = dict(image=name,w=1920,h=1080,marks=[])
        return self.out/(stem+".mp4")

    def save(self, event):
        if "event_id" in event:
            self.verify_event(event)
        for v in VIEWS:
            if v+"Pic" not in event:
                continue
            for key in ("rect","marks"):
                if v+key in event:
                    event[v+"Pic"][key] = event[v+key]
        if "event_id" not in event:
            self.commit(event,uuid4().hex)
        event["clipNote"]="片段生成中，刷新查看"
        self.session.ledger.assets(event,"pending")
        self.publish()

    def complete_clip(self,event,path,future):
        self.verify_event(event)
        status="ready"
        try:
            missing=future.result()
            event["clip"]=path.name
            event["clipNote"]="左侧视 · 右俯视，黑帧表示该路缺帧。" + (
                "对时不确定，两路画面仅供分别核对。" if event.get("offset_ms") is None else "")
            if isinstance(missing,dict) and any(missing.values()):
                status="partial"
                event["clipMissing"]=missing
                event["clipNote"]+=f" 缺帧：侧视 {missing['side']}，俯视 {missing['top']}，需复核。"
                self.issues.add("复核片段缺帧")
        except Exception:
            status="failed"
            event["clipNote"]="片段写入失败，请查看截图和原始录像"
            self.issues.add("片段写入失败")
        self.session.ledger.assets(event,status)
        self.publish()


def recover_sessions(home):
    """Rebuild reports from dead writers only. Never restart counting a prior part."""
    restored=[]
    for marker in sorted(home.glob("*/.unclosed")):
        ledger=Ledger(marker.parent)
        claim=ledger.claim()
        if claim is None:
            continue
        info,rounds=claim
        session=Session.__new__(Session)
        session.out,session.source,session.ledger=marker.parent,info["source"],ledger
        session.wall=datetime.fromisoformat(info["wall"])
        session.start=0.
        session.log_lock=Lock()
        session.pieces={}
        for row in rounds:
            piece=Piece(session,row["number"],point_order=json.loads(row["point_order"]),restore=row)
            piece.publish()
        session.index()
        ledger.record("recovered",{"rounds":len(rounds)})
        ledger.finish()
        restored.append(marker.parent)
    return restored
