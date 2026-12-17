"""Local per-piece evidence. Only the event worker writes reports and clips."""
import csv
import html
import json
import os
import subprocess
from datetime import datetime,timedelta
from threading import Lock
from pathlib import Path

from field_review import cv, np, COUNT, LABELS, VIEWS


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
        self.log("start",start,source=source)
        self.index()

    def stamp(self,at):
        return (self.wall+timedelta(seconds=at-self.start)).isoformat(" ",timespec="milliseconds")

    def log(self,kind,at,**values):
        data=dict(kind=kind,ms=round(1000*(at-self.start)),time=self.stamp(at),**values)
        with self.log_lock,(self.out/"timeline.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(data,ensure_ascii=False)+"\n")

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
    def __init__(self, session, number, at=None, point_order=None):
        self.point_order = point_order
        self.session, self.number = session, number
        self.out = session.out/f"piece-{number:04d}"
        self.events = []
        self.checked = set()
        self.decided = set()
        self.status = "检测中"
        self.begin=session.stamp(session.start if at is None else at)
        self.end=None
        self.issues = set()
        self.gaps = []

    def next_target(self, accepted):
        if self.point_order is None:
            return None
        return next((code for code in self.point_order if code not in accepted), None)

    def check_action(self, event):
        """Single decision worker, before logging or queuing screenshots.

        Use this piece's logged prefix, never the slower archive or current UI.
        Rejected observations cannot be credited when their turn comes later.
        """
        good = self.decided.copy()
        key = event["geometry"]
        expected = self.next_target(good)
        if event["state"] == "hit":
            if key in good:
                event["state"] = "repeat"
            elif self.point_order is not None and key not in self.point_order:
                event.update(state="unknown", reason="非有效目标编号，需复核")
            elif self.point_order is not None and key != expected:
                event.update(state="out_of_order", reason=f"跳号：应测 {expected}，实测 {key}，未计入")
            else:
                good.add(key)
        info = {}
        if self.point_order is not None:
            info = dict(expected=expected, next_expected=self.next_target(good))
            event.update(info)
        return good, info

    def publish(self):
        self.out.mkdir(exist_ok=True)
        plain = [{k:v for k,v in r.items() if not k.endswith("Pic")} for r in self.events]
        missing=sorted(set(LABELS[:COUNT])-self.checked)
        pending=bool(missing or self.issues or self.gaps or any(
            e["state"] in ("unknown","out_of_order") for e in self.events))
        data = dict(source=self.session.source, run=f"第 {self.number} 轮 · {self.status}",
                    number=self.number,begin=self.begin,end=self.end,status=self.status,
                    checked=sorted(self.checked),needs_review=pending,
                    target_count=COUNT, missing=missing,
                    events=plain, gaps=self.gaps, issues=sorted(self.issues),
                    incomplete=bool(self.issues or self.gaps or (self.end and missing)))
        if self.point_order is not None:
            data.update(point_order=self.point_order, next_expected=self.next_target(self.checked),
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
        self.session.pieces[self.number] = (len(self.checked),status,len(plain),self.begin,self.end)
        self.session.index()

    def screenshots(self, event, images):
        # Save both original frames before running the costly nine-frame check.
        self.out.mkdir(exist_ok=True)
        stem = f"{len(self.events)+1:04d}"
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
        for v in VIEWS:
            if v+"Pic" not in event:
                continue
            for key in ("rect","marks"):
                if v+key in event:
                    event[v+"Pic"][key] = event[v+key]
        key = event["geometry"]
        if key in LABELS[:COUNT] and event["state"]=="hit" and key in self.checked:
            event["state"]="repeat"
        event["clipNote"]="片段生成中，刷新查看"
        self.events.append(event)
        if event["state"]=="hit":
            self.checked.add(key)
        try:
            self.publish()
        except Exception:
            if event["state"]=="hit":
                self.checked.discard(key)
            self.events.pop()
            raise

    def complete_clip(self,event,path,future):
        try:
            future.result()
            event["clip"]=path.name
            event["clipNote"]="左侧视 · 右俯视，黑帧表示该路缺帧。" + (
                "对时不确定，两路画面仅供分别核对。" if event.get("offset_ms") is None else "")
        except Exception:
            event["clipNote"]="片段写入失败，请查看截图和原始录像"
            self.issues.add("片段写入失败")
        self.publish()
