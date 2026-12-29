"""Windows, local-only dual RTSP preview and evidence capture."""
import csv
import ipaddress
import json
import os
from pathlib import Path
import queue
import shutil
import socket
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from urllib.parse import quote, urlsplit
import webbrowser

from field_review import CFG, COUNT, HOME, Model, VIEWS, cv, folder, np, register, resize, run
from field_vision import CAL, LABELS
import field_secret
import live_sop
from live_sop import Live
from field_events import Session, atomic
from datetime import datetime
import argparse

TITLES={"side":"侧视","top":"俯视"}
LAMP_ONLY=False
CURRENT_BLUE="#1466bd"

def point_colors(ok,current=False):
    if current and not ok:return (CURRENT_BLUE,"#ffffff")
    return ("#158353","#ffffff") if ok else ("#ffda67","#463511")

class StudPlan(tk.Canvas):
    """Display the private CAD reference in the same orientation as B_top."""
    def __init__(self,parent):
        super().__init__(parent,bg="#0b1925",highlightthickness=0)
        self.source=None
        self.size=None
        self.good=None
        self.expected=None
        self.requested=(frozenset(),None)
        self.bind("<Map>",self.repaint,add="+")
        self.bind("<Configure>",self.repaint,add="+")
        try:
            points=json.loads((CAL/"production.json").read_text(encoding="utf-8-sig"))
            img=cv.imdecode(np.fromfile(CAL/"production.png",dtype=np.uint8),cv.IMREAD_COLOR)
            if img is None or set(points)!=set(LABELS[:COUNT]):return
            h,w=img.shape[:2]
            self.positions={}
            for code,(x,y) in points.items():
                if not (0<=x<w and 0<=y<h):return
                self.positions[code]=((w-1-x)/w,(h-1-y)/h)
            self.source=cv.rotate(img,cv.ROTATE_180)
        except (OSError,ValueError,TypeError,cv.error):
            return

    def conceal(self):
        self.place_forget()
        # The visible canvas may have resized while off screen. Do not let
        # Tk expose the last layout for one frame when this view is mapped.
        self.delete("all")
        self.size=None
        self.photo=None

    def draw(self,good,expected=None):
        self.requested=(frozenset(good),expected)
        self.repaint()

    def repaint(self,event=None):
        if self.source is None or not self.winfo_ismapped():return
        width,height=self.winfo_width(),self.winfo_height()
        if width<100 or height<80:return
        good,expected=self.requested
        if self.size==(width,height) and self.good==good and self.expected==expected:return
        if self.size!=(width,height):
            self.size=(width,height)
            h,w=self.source.shape[:2]
            # Fit the whole reference with room for the outer ring at every edge.
            pad=24
            scale=min((width-pad*2)/w,(height-pad*2)/h)
            self.w,self.h=round(w*scale),round(h*scale)
            resized=cv.resize(self.source,(self.w,self.h),interpolation=cv.INTER_AREA)
            self.photo=tk.PhotoImage(data=cv.imencode(".ppm",resized)[1].tobytes(),format="PPM")
            self.delete("all")
            self.create_image(width/2,height/2,image=self.photo)
        self.good=good
        self.expected=expected
        self.delete("marker")
        s=max(11,min(23,round(self.w/45)))
        dark="#091925"
        for code,(u,v) in self.positions.items():
            x=width/2+(u-.5)*self.w
            y=height/2+(v-.5)*self.h
            ok=code in good
            bg,fg=point_colors(ok)
            dx,dy=(0,-2) if v<.5 else (0,2)
            if code=="P09":dx,dy=2.6,.8
            if code=="P06":dx,dy=2.6,-.6
            if code=="P07":dx,dy=-2.5,1
            a=max(1.35*s,min(width-1.35*s,x+s*dx))
            b=max(s,min(height-s,y+s*dy))
            self.create_line(x,y,a,b,fill=dark,width=4,tags="marker")
            self.create_line(x,y,a,b,fill=bg,width=2,tags="marker")
            r=s*.48
            self.create_oval(x-r,y-r,x+r,y+r,fill=bg,outline=dark,width=2,tags="marker")
            self.create_oval(x-2,y-2,x+2,y+2,fill=fg,outline="",tags="marker")
            self.create_rectangle(a-1.23*s,b-.73*s,a+1.23*s,b+.73*s,
                                  fill=bg,outline=dark,width=2,tags="marker")
            self.create_text(a,b,text=code,font=("Consolas",-s,"bold"),fill=fg,tags="marker")
            if code==expected and not ok:
                outer=r+max(5,s*.36)
                self.create_oval(x-outer,y-outer,x+outer,y+outer,outline=CURRENT_BLUE,
                                 width=max(4,round(s*.22)),tags=("marker","current"))

def endpoint(host,channel,user,pwd):
    ip=ipaddress.IPv4Address(host.strip())
    if not ip.is_private or ip.is_loopback or ip.is_unspecified:
        raise ValueError("请填写两个局域网相机地址")
    if channel not in ("101","102") or not user or not pwd:raise ValueError("请填写共用账号、密码和通道")
    return "rtsp://"+quote(user,safe="")+":"+quote(pwd,safe="")+"@"+str(ip)+":554/Streaming/Channels/"+channel

class Recorder:
    """One writer per camera. Synchronization metadata is kept alongside the video."""
    def __init__(self,out,start,view):
        self.out=out
        self.start=start
        self.view=view
        self.video=cv.VideoWriter(str(out/(view+".mp4")),cv.VideoWriter_fourcc(*"mp4v"),25,(1920,1080))
        if not self.video.isOpened():raise ValueError("本地视频写入失败")
        self.handle=(out/(view+"_clock.csv")).open("w",encoding="utf8",newline="")
        self.clock=csv.writer(self.handle)
        self.clock.writerow(["ms","source_ms"])
        self.frames=0
        self.pending=queue.Queue(maxsize=24)
        self.failure=None
        self.thread=threading.Thread(target=self.encode,daemon=True,name="record-"+view)
        self.thread.start()

    def write(self,frame,now,pts):
        if self.failure:raise OSError("录像写入失败") from self.failure
        try:self.pending.put_nowait((frame,now,pts))
        except queue.Full:raise OSError("录像积压超过缓存")
        self.frames+=1

    def encode(self):
        count=0
        try:
            while True:
                item=self.pending.get()
                if item is None:break
                frame,now,pts=item
                self.video.write(frame)
                self.clock.writerow([round((now-self.start)*1000,3),round(pts,3)])
                count+=1
                if count%25==0:
                    self.handle.flush()
                    if shutil.disk_usage(self.out).free<600*1024**2:raise OSError("磁盘空间不足")
        except Exception as exc:self.failure=exc
        finally:
            self.video.release()
            self.handle.close()

    def close(self):
        while self.thread.is_alive():
            try:self.pending.put(None,timeout=.1);break
            except queue.Full:continue
        self.thread.join()
        if self.failure:raise OSError("录像未完整保存") from self.failure

class StreamRejected(Exception):
    """An RTSP open failure cannot safely be retried with the same credentials."""


def port_ready(source):
    url=urlsplit(source)
    try:
        with socket.create_connection((url.hostname,url.port or 554),timeout=2):
            return True
    except OSError:
        return False


class Camera:
    def __init__(self,view,source,stop,ui,model):
        self.view,self.stop,self.ui,self.model=view,stop,ui,model
        self.latest=None
        self.lock=threading.Lock()
        self.writer=None
        self.error=""
        self.live=None
        self.last=0
        self.fps=0
        self.delay=0
        self.clock_base=None
        self.preview=None
        self.pose_result=None
        self.arrival=None
        self.arrival_result=None
        self.preview_hint=None
        self.tool_result=None
        self.stream_start=0
        self.update=0
        self.registered=None
        self.inliers=0
        self.worker=threading.Thread(target=self.capture,args=(source,),daemon=True)
        self.annotator=threading.Thread(target=self.paint,daemon=True)
        self.tracker=threading.Thread(target=self.track_pose,daemon=True)

    def start(self):
        self.worker.start()
        if self.view=="side" and self.live.lamp_only:return
        if not getattr(self.live,"arrival_only",False):
            self.annotator.start()
        self.tracker.start()

    def finish(self):
        with self.lock:
            if self.writer:
                writer,self.writer=self.writer,None
                try:writer.close()
                except OSError:self.live.problem(TITLES[self.view]+"录像未完整保存")

    def capture(self,source):
        try:
            while not self.stop.is_set():
                self.error=""
                # No credentials on network probes. OpenCV hides the RTSP status
                # (including 401), so never repeat a failed authenticated open.
                if not port_ready(source):
                    self.ui.put(("text",TITLES[self.view]+"网络不可达，等待恢复"))
                    if self.stop.wait(2):break
                    continue
                if self.stop.is_set():break
                self.read_stream(source)
                if self.stop.is_set():break
                self.live.fault(self.view,time.monotonic(),TITLES[self.view]+"中断，需复核")
                self.last=0
                self.preview=self.latest=None
                self.stream_start=time.monotonic()
                self.tool_result=self.pose_result=None
                self.preview_hint=None
                self.clock_base=None
                self.delay=0
                self.update=0
                self.ui.put(("text",TITLES[self.view]+"信号中断，保留本轮并自动重连"))
                if self.stop.wait(2):break
        except StreamRejected as exc:
            if not self.stop.is_set():
                self.stop.set()
                self.ui.put(("rejected",TITLES[self.view]+str(exc)))
        except Exception:
            if not self.stop.is_set():
                self.ui.put(("error",TITLES[self.view]+"采集或磁盘写入失败，请检查"))
                self.stop.set()
        finally:self.finish()

    def read_stream(self,source):
        cap=None
        try:
            try:
                cap=cv.VideoCapture(source,cv.CAP_FFMPEG,[cv.CAP_PROP_OPEN_TIMEOUT_MSEC,6000,
                    cv.CAP_PROP_READ_TIMEOUT_MSEC,4500,cv.CAP_PROP_N_THREADS,3])
            except cv.error:
                cap=None
            if cap is None or not cap.isOpened():
                raise StreamRejected("取流失败，已停止重试。请核对账号、密码和通道。若提示 401 或设备锁定，请确认解锁后再开始。")
            if cap.get(3)*9!=cap.get(4)*16:
                raise StreamRejected("请使用原始 16:9 画面")
            self.fps=cap.get(cv.CAP_PROP_FPS)
            self.shape=(round(cap.get(3)),round(cap.get(4)))
            if not 24<=self.fps<=26:
                raise StreamRejected("相机须为 25 fps")
            received=False
            while not self.stop.is_set():
                ok,raw=cap.read()
                now=time.monotonic()
                if self.stop.is_set():break
                if not ok:
                    if not received:raise StreamRejected("未收到首帧，已停止重试。请检查网络、通道和凭据。")
                    self.error="视频断流，本轮需复核"
                    break
                received=True
                frame=resize(raw)
                self.last=now
                self.latest=(frame,now)
                pts=cap.get(cv.CAP_PROP_POS_MSEC)
                if pts>0:
                    offset=now-pts/1000
                    self.clock_base=offset if self.clock_base is None else min(self.clock_base,offset)
                    self.delay=offset-self.clock_base
                with self.lock:
                    index=None
                    if self.writer and now>=self.writer.start:
                        index=self.writer.frames
                        try:self.writer.write(frame,now,pts)
                        except OSError:
                            writer,self.writer=self.writer,None
                            index=None
                            self.live.problem(TITLES[self.view]+"录像异常，保留实时检测，请复核")
                            threading.Thread(target=self.drain,args=(writer,),daemon=True).start()
                    if self.live and not self.stop.is_set():
                        self.live.submit(self.view,frame,now,pts,index)
        finally:
            if cap is not None:cap.release()

    def drain(self,writer):
        try:writer.close()
        except OSError:pass

    def paint(self):
        stamp=0
        try:
            while not self.stop.wait(.12 if self.delay>.65 else .065):
                latest=self.latest
                if latest is None:continue
                img,at=latest
                if at==stamp:continue
                stamp=at
                boxes,red,_=self.model.predict(img)
                if self.stop.is_set() or at<self.stream_start:continue
                self.tool_result=(at,boxes,red)
                self.live.observe(self.view,at,img,boxes,None,False)
        except Exception:
            if not self.stop.is_set():
                self.ui.put(("error",TITLES[self.view]+"预览推理异常，请检查标定文件"))
                self.stop.set()

    def inspect_arrival(self, img, at, xy):
        from tool_arrival import Arrival, visible_tools
        if self.arrival is None:
            self.arrival=Arrival()
        live=self.live
        piece=live.piece
        found={}
        if piece and not live.change.hold and xy is not None:
            found=visible_tools(img,xy,COUNT,live.scene)
        if self.arrival_result is not None and self.arrival_result[1] is not piece:
            self.arrival=Arrival()
        stable=self.arrival.update(at,found)
        self.arrival_result=(at,piece,stable)

    def arrivals(self, now):
        result=self.arrival_result
        if (not result or not self.live.piece or result[1] is not self.live.piece
                or self.live.change.hold or not 0<=now-result[0]<.8):
            return {}
        return result[2]

    def track_pose(self):
        # One owner for the mutable locator. No queue of old images.
        stamp=0
        round_id=None
        seeded=False
        try:
            while not self.stop.wait(.04):
                latest=self.latest
                if latest is None:continue
                img,at=latest
                if at<=stamp:continue
                previous=self.pose_result
                change=self.live.change
                piece=self.live.piece
                current=(self.live.origin,self.live.number)
                if self.view=="side":
                    loc=self.model.loc
                    if current!=round_id:
                        loc.prior=loc.keyframe=loc.round_anchor=None
                        self.preview_hint=None
                        round_id=current
                        seeded=False
                        previous=None
                    anchor=getattr(piece,"side_anchor",None)
                    if anchor is not None and not seeded and not change.hold:
                        loc.keyframe=loc.round_anchor=anchor
                        seeded=True
                        previous=None
                interval=.45 if change.waiting or change.hold else (
                    2.5 if previous is not None and previous[1] is not None else .8)
                if self.view=="top" and getattr(self.live,"lamp_only",False):
                    interval=min(interval,1.25)
                if self.view=="side" and seeded:interval=.45
                if getattr(self.live,"arrival_only",False):interval=.15
                if previous is not None and at-stamp<interval:continue
                stamp=at
                xy,n=register(self.model.loc,self.view,img)
                if self.stop.is_set() or at<self.stream_start:continue
                if current!=(self.live.origin,self.live.number):continue
                hint=None
                if self.view=="side" and xy is None and piece is not None and not change.hold:
                    hint=getattr(self.model.loc,"preview_only",None)
                self.preview_hint=(at,hint) if hint is not None else None
                self.pose_result=(at,xy,n)
                self.live.observe(self.view,at,img,None,xy,True)
                if getattr(self.live,"arrival_only",False):
                    self.inspect_arrival(img,at,xy)
        except Exception:
            if not self.stop.is_set():
                self.ui.put(("error",TITLES[self.view]+"配准异常，请检查标定文件"))
                self.stop.set()

    def latest_preview(self,previous=None,visible=True):
        latest=self.latest
        if latest is None:return None
        img,at=latest
        if at==previous:return self.preview
        if self.view=="side" and getattr(self.live,"lamp_only",False):
            return self.lamp_image(img,at,visible)
        tool,pose=self.tool_result,self.pose_result
        origin=max(self.stream_start,self.live.origin)
        boxes,red=tool[1:] if tool and origin<=tool[0]<=at and at-tool[0]<=.20 else (None,None)
        ttl=1.65 if self.view=="top" and getattr(self.live,"lamp_only",False) else 3.0
        xy,n=pose[1:] if pose and origin<=pose[0]<=at and at-pose[0]<=ttl else (None,0)
        hint=self.preview_hint
        tentative=bool(xy is None and hint and pose and hint[0]==pose[0]
                       and origin<=hint[0]<=at and at-hint[0]<=2.
                       and not self.live.change.waiting and not self.live.change.hold)
        self.render(img,at,boxes,red,hint[1] if tentative else xy,n,visible,tentative)
        return self.preview

    def lamp_image(self,img,at,visible):
        if getattr(self.live,"arrival_only",False):
            self.preview=(cv.resize(img,(960,540)) if visible else None,"仅录像",at)
            return
        light=self.live.lamp_preview
        pos=light[1] if light and 0<=at-light[0]<.15 else None
        vis=cv.resize(img,(960,540)) if visible else None
        if visible and pos:
            cv.circle(vis,(pos[0]//2,pos[1]//2),13,(80,220,255),2)
        self.preview=(vis,"仅检测红灯 · "+("发现亮点" if pos else "等待红灯"),at)
        return self.preview

    def annotate(self,img,at):
        # Offline replay stays deterministic and uses the original frame.
        if self.view=="side" and self.live.lamp_only:
            self.lamp_image(img,at,True)
            return
        if getattr(self.live,"arrival_only",False):
            xy,n=register(self.model.loc,self.view,img)
            self.live.observe(self.view,at,img,None,xy,True)
            self.inspect_arrival(img,at,xy)
            self.render(img,at,None,None,xy,n)
            return
        boxes,red,_=self.model.predict(img)
        fresh=at>=self.update
        if fresh:
            self.registered,self.inliers=register(self.model.loc,self.view,img)
            delay=2.5 if self.registered is not None else .8
            if self.delay>.65:delay*=2
            self.update=at+(.45 if self.live.change.waiting or self.live.change.hold else delay)
        registered,n=self.registered,self.inliers
        if self.stop.is_set():return
        self.live.observe(self.view,at,img,boxes,registered,fresh)
        self.render(img,at,boxes,red,registered,n)

    def render(self,img,at,boxes,red,registered,n,visible=True,tentative=False):
        vis=cv.resize(img,(960,540)) if visible else None
        info="配准未通过 · 检查方向和机位"
        if registered is not None:
            info=f"已配准 · {n} 内点"
        if tentative:info="局部遮挡 · 灰点仅供参考"
        scene=getattr(self.live,"scene",None) if self.view=="top" else None
        if scene is not None:
            info+=" · 已学空台"
            if getattr(scene,"lamp_background",None) is not None:info+=" · 已学红色背景"
            if visible:
                for poly in scene.contours:
                    cv.polylines(vis,[poly//2],True,(30,120,255),2)
            if registered is not None:
                blocked=[LABELS[i] for i,pt in enumerate(registered[:COUNT]) if scene.protected(pt)]
                if blocked:info+=" · 遮挡 "+" ".join(blocked)
        elif self.view=="top" and LAMP_ONLY:info+=" · 未学习空台（绿色台面）"
        arrival=getattr(self.live,"arrival_only",False)
        active=self.arrivals(at).values() if arrival else ()
        if visible and registered is not None:
            pts=registered[0] if self.view=="side" else registered
            for k,pt in enumerate(pts):
                x,y=np.rint(pt*.5).astype(int)
                color=(70,216,255) if k<COUNT else (150,138,133)
                if k<COUNT and self.live and (k in active if arrival else LABELS[k] in self.live.checked):color=(105,240,73)
                if scene is not None and k<COUNT and scene.protected(pt):color=(30,120,255)
                if LAMP_ONLY and self.live.change.hold:color=(150,150,150)
                if tentative:color=(185,185,185)
                if self.view=="side":
                    base=tuple(np.rint(registered[1,k]*.5).astype(int))
                    cv.line(vis,(x,y),base,color,1,cv.LINE_AA)
                cv.circle(vis,(x,y),5 if k<COUNT else 3,color,2,cv.LINE_AA)
                if k<COUNT:
                    for col,w in [((0,0,0),3),(color,1)]:
                        cv.putText(vis,LABELS[k],(x+5,y-5),cv.FONT_HERSHEY_SIMPLEX,.48,col,w,cv.LINE_AA)
        if visible and boxes is not None:
            for x,y,u,v in np.rint(boxes*.75).astype(int):
                cv.rectangle(vis,(x,y),(u,v),(255,214,40),2)
        if self.view=="side" and red is not None:info+="   ·   "+("发现红光，待判定" if red>=3 else "最近检测未见红光")
        count="检测更新中" if boxes is None else f"工具框 {len(boxes)}"
        if arrival:count="到位检测"
        self.preview=(vis,f"{self.shape[0]} × {self.shape[1]}  ·  {count}  ·  "+info,at)


def history():
    # Static files are readable even when the workstation is busy or shut down.
    rows=[]
    for path in sorted(HOME.glob("*/review.html"),reverse=True):
        folder_name=path.parent.name
        if not folder_name.replace("-","").isascii() or not folder_name.replace("-","").isalnum():continue
        count=len(list(path.parent.glob("piece-*/summary.json")))
        label={"lamp":"俯视定位演示","lampreplay":"俯视定位回放","demo":"演示 · 不作验收","production":"现场生产","replay":"录像回放","live":"历史留证","capture":"历史录像"}.get(folder_name[23:])
        if not label:continue
        stamp=datetime.strptime(folder_name[:15],"%Y%m%d-%H%M%S").strftime("%Y-%m-%d　%H:%M:%S")
        rows.append(f'<a href="{folder_name}/review.html">{stamp}　{label}　{str(count)+" 轮" if count else "记录"}</a>')
    target=HOME/"history.html"
    atomic(target,'<!doctype html><meta charset="utf-8"><title>BR-SOP 复核</title>'
           '<style>body{margin:4%;font:18px/2 Microsoft YaHei;background:#eef3f6;color:#123}'
           'a{display:block;padding:12px 20px;margin:8px;background:white;color:#06695e}</style>'
           '<h1>BR-SOP　轮次复核</h1>按班次启动时间排列。选择班次，查看每轮双路截图和动作片段。'+"".join(rows))
    webbrowser.open(target.as_uri())


def replay_frames(folder):
    # The PTS clocks start at different origins. Anchor each to its first
    # received frame and retain every jump. No scan caches or old decisions.
    streams={}
    try:
        clocks={}
        for v in VIEWS:
            cap=cv.VideoCapture(str(folder/(v+".mp4")),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,2])
            streams[v]=cap
            if not cap.isOpened() or not 24<=cap.get(5)<=26 or cap.get(3)*9!=cap.get(4)*16:
                raise ValueError("回放需要原始双路 25 fps 录像")
            with (folder/(v+"_clock.csv")).open(encoding="utf-8-sig") as f:
                rows=list(csv.DictReader(f))
            if not rows:raise ValueError("录像缺少采集时间")
            pts=np.array([float(r["source_ms"]) for r in rows])
            arrival=np.array([float(r["ms"]) for r in rows])
            # Some RTSP decoders report zero for both the initial and next frame.
            if len(pts)>2 and pts[0]==pts[1]==0 and 35<=pts[2]<=45:
                pts[0]=-40.
            if not np.isfinite(pts).all() or not np.all(np.diff(pts)>0):
                raise ValueError("源时间戳不可用，无法验证换件")
            clocks[v]=(pts-pts[0]+arrival[0],pts-pts[0]+1)
        for ms,v,i in sorted((ms,v,i) for v in VIEWS for i,ms in enumerate(clocks[v][0])):
            ok,raw=streams[v].read()
            if not ok:raise ValueError("录像提前结束，保留未完成轮次")
            yield v,resize(raw),float(ms)*.001,float(clocks[v][1][i]),i
        if any(c.grab() for c in streams.values()):raise ValueError("时间记录短于视频")
    finally:
        for cap in streams.values():cap.release()


class App:
    def __init__(self,root,replay=None,accept=False,point_order=None,unordered=False):
        self.replay=replay
        self.accept=accept
        self.audit_view=None
        self.session=None
        self.root=root
        label="演示" if live_sop.DEMO else "生产检测"
        root.title(f"BR-SOP   /   {label} · 双路留证")
        root.geometry("1240x750")
        root.minsize(980,650)
        root.configure(bg="#eef2f5")
        root.option_add("*Font",("Microsoft YaHei UI",10))
        self.ui=queue.Queue()
        self.mode="准备中"
        self.cams={}
        self.models={}
        self.out=None
        self.last_report=None
        self.photos={}
        self.updated={}
        self.start_time=0
        self.msg=tk.StringVar(value="正在检查本地模型、标定文件及推理环境…")
        self.clock=tk.StringVar(value="未录制")
        self.status={v:tk.StringVar(value="离线") for v in VIEWS}
        self.images={}
        if LAMP_ONLY:
            from lamp_demo import LampLive
            self.live=LampLive(point_order)
            from lamp_spot import load_settings
            from camera_profile import current
            self.site_camera = current() is not None
            prefix = "site_" if self.site_camera else ""
            if prefix:
                root.title(root.title()+" · 新机位")
            self.scene_path=HOME.parent/(prefix+"top_scene.json")
            self.lamp_path=HOME.parent/(prefix+"lamp_settings.json")
            if self.site_camera and current().short_diagonal:
                self.scene_path=HOME.parent/"bench102_scene.json"
                self.lamp_path=HOME.parent/"bench102_lamp.json"
                root.title(root.title()+" · 102 角度复测")
            try:
                self.live.settings=load_settings(self.lamp_path)
            except (OSError,ValueError,TypeError):
                messagebox.showwarning("红灯配置无效","本次使用默认设置，请进入红灯调试核对并重新保存。")
            self.ordered_targets=self.live.point_order
            self.count_mode=tk.StringVar(value="无序检测" if unordered else "按序检测")
        else:self.live=Live()
        self.tiles=[]
        self.finishing=None
        self.connection_error=""
        try:user,pwd=field_secret.load()
        except Exception:user,pwd="",""
        self.remember=tk.BooleanVar(value=bool(pwd))
        self.inputs={k:tk.StringVar(value=v) for k,v in dict(side=CFG.get("side_ip",""),top=CFG.get("top_ip",""),
                      user=user,pwd=pwd,channel="102").items()}
        self.widgets=[]
        HOME.mkdir(exist_ok=True,parents=True)
        self.setup()
        root.protocol("WM_DELETE_WINDOW",self.quit)
        self.busy("准备中")
        self.thread(self.load)
        self.tick()

    def setup(self):
        style=ttk.Style()
        style.theme_use("clam")
        style.configure("TButton",padding=(12,8),borderwidth=0,background="#dce5ec",foreground="#193b51")
        style.map("TButton",background=[("active","#c8d9e4")])
        style.configure("Main.TButton",background="#06695e",foreground="white")
        style.map("Main.TButton",background=[("disabled","#ccd6da"),("active","#15504d")])
        style.configure("Stop.TButton",background="#a93529",foreground="white")
        style.map("Stop.TButton",background=[("disabled","#ccd6da"),("active","#87291e")])
        def row(bg="#eef2f5",pad=8):
            f=tk.Frame(self.root,bg=bg);f.pack(fill="x",padx=18,pady=pad);return f
        def lab(f,t,**kw):
            a=tk.Label(f,text=t,bg=f.cget("bg"),fg=kw.pop("fg","#203749"),**kw);a.pack(side="left",padx=5);return a
        def btn(f,t,cmd,style="TButton"):
            b=ttk.Button(f,text=t,command=cmd,style=style);b.pack(side="left",padx=4,pady=5);return b
        bar=row(pad=12)
        lab(bar,"BR-SOP  /  "+("演示" if live_sop.DEMO else "生产检测"),font=("Microsoft YaHei UI",18,"bold"))
        lab(bar,"俯视定位 · 侧视红灯 · 不控制产线" if LAMP_ONLY else "反向件   ·   双路视觉确认   ·   不控制产线")
        if LAMP_ONLY:
            self.mode_picker=ttk.Combobox(bar,width=9,textvariable=self.count_mode,
                                          values=("按序检测","无序检测","到位检测"),state="readonly")
            self.mode_picker.pack(side="left",padx=6)
            self.widgets.append(self.mode_picker)
        btn(bar,"相机设置",self.toggle_settings)
        self.show_side=tk.BooleanVar(value=False)
        self.sound=tk.BooleanVar(value=True)
        tk.Checkbutton(bar,text="提示音",variable=self.sound,bg=bar.cget("bg")).pack(side="left")
        toggle=tk.Checkbutton(bar,text="显示侧视画面",variable=self.show_side,
                              command=self.switch_left,bg=bar.cget("bg"),fg="#203749")
        toggle.pack(side="left",padx=8)
        tk.Label(bar,textvariable=self.clock,fg="#9c321b",font=("Consolas",15,"bold"),bg="#eef2f5").pack(side="right")
        f=row("white",2)
        self.settings=f
        f.pack_forget()
        for key,name,w in [("side","侧视",16),("top","俯视",16),("channel","通道",5),("user","共用账号",10),("pwd","共用密码",15)]:
            lab(f,name)
            if key=="channel":
                a=ttk.Combobox(f,width=w,textvariable=self.inputs[key],values=("101","102"),state="readonly")
            else:a=ttk.Entry(f,width=w,textvariable=self.inputs[key],show="*" if key=="pwd" else "")
            a.pack(side="left",padx=2,pady=12)
            self.widgets.append(a)
        remember=tk.Checkbutton(f,text="记住",bg="white",variable=self.remember,command=self.toggle_secret)
        remember.pack(side="left");self.widgets.append(remember)
        self.widgets.append(btn(f,"清除",self.forget))
        f=row(pad=4)
        self.controls=f
        self.connect=btn(f,"开始",self.start,"Main.TButton")
        self.close=btn(f,"结束班次",self.end,"Stop.TButton")
        self.review=btn(f,"本班复核",self.open)
        btn(f,"历史复核",history)
        if LAMP_ONLY:
            from lamp_panel import show
            btn(f,"红灯调试",lambda:show(self))
            from scene_panel import open_scene
            btn(f,"空台学习",lambda:open_scene(self))
            from station_health import show_health
            btn(f,"运行监控",lambda:show_health(self))
        btn(f,"记录目录",lambda:os.startfile(self.out or HOME))
        self.choose=btn(f,"选择回放" if not self.replay else "切回相机",self.select_source)
        self.source=lab(f,"本机双路相机" if not self.replay else "离线回放 · "+self.replay.name,fg="#06695e")
        box=tk.Frame(self.root,bg="#eef2f5");box.pack(padx=18,fill="both",expand=True)
        box.grid_rowconfigure(0,weight=1)
        for i,v in enumerate(VIEWS):
            box.grid_columnconfigure(i,weight=1,uniform="equal")
            a=tk.Frame(box,bg="#102334");a.grid(row=0,column=i,sticky="nsew",padx=3)
            a.pack_propagate(False)
            heading=tk.Label(a,text=TITLES[v],font=("Microsoft YaHei UI",12,"bold"),fg="#9bedde",bg="#102334",anchor="w")
            heading.pack(fill="x",padx=12,pady=5)
            if v=="side":self.left_heading=heading
            tk.Label(a,textvariable=self.status[v],bg="#102334",fg="white",anchor="w").pack(side="bottom",fill="x",pady=7,padx=12)
            # The plan is a static calibration image, not a camera frame.
            # Share the panel, not the live Label whose pixels are cleared on stop.
            body=tk.Frame(a,bg="#0b1925")
            body.pack(expand=True,fill="both")
            self.images[v]=tk.Label(body,bg="#0b1925",fg="#9cb3c1",text="等待连接")
            self.images[v].pack(expand=True,fill="both")
            if v=="side":self.plan=StudPlan(body)
        if self.plan.source is None:
            self.show_side.set(True)
            toggle.config(state="disabled",text="点位图不可用")
        self.switch_left()
        footer=tk.Frame(self.root,bg="#eef2f5")
        footer.pack(fill="x",side="bottom",padx=20,pady=10)
        title=tk.Frame(footer,bg="#eef2f5");title.pack(fill="x",pady=(0,8))
        self.total=lab(title,"",font=("Microsoft YaHei UI",15,"bold"))
        self.outcome=lab(title,"",fg="#365064")
        legend="蓝色 当前应测    黄色 待确认    绿色 已确认" if LAMP_ONLY else "黄色  未测 / 待确认      绿色  已确认"
        self.legend=tk.Label(title,text=legend,bg="#eef2f5",fg="#35505d")
        self.legend.pack(side="right")
        if LAMP_ONLY:
            self.count_mode.trace_add("write",self.refresh_legend)
            self.refresh_legend()
        strip=tk.Frame(footer,bg="#eef2f5");strip.pack(fill="x")
        for i,code in enumerate(LABELS[:COUNT]):
            strip.columnconfigure(i,weight=1,uniform="points")
            cell=tk.Frame(strip);cell.grid(row=0,column=i,sticky="ew",padx=3)
            num=tk.Label(cell,text=code,font=("Consolas",21,"bold"))
            num.pack(fill="x",pady=(9,0))
            state=tk.Label(cell,font=("Microsoft YaHei UI",10,"bold"))
            state.pack(fill="x",pady=(0,9))
            self.tiles.append((cell,num,state))
        tk.Label(footer,textvariable=self.msg,fg="#153c52",bg="#eef2f5",anchor="w",pady=6).pack(fill="x")

    def switch_left(self):
        show_side=self.show_side.get()
        self.left_heading.config(text="侧视" if show_side else "螺柱点位图   ·   与俯视同向")
        if show_side or self.mode not in ("生产中","回放中"):
            self.plan.conceal()
            if show_side:self.updated.pop("side",None)
        else:
            self.plan.place(x=0,y=0,relwidth=1,relheight=1)
            self.plan.repaint()

    def toggle_settings(self):
        if self.settings.winfo_manager():self.settings.pack_forget()
        else:self.settings.pack(before=self.controls,fill="x",padx=18,pady=2)

    def show_arrivals(self):
        cam=self.cams.get("top")
        found={}
        if cam and self.mode in ("生产中","回放中"):
            now=cam.arrival_result[0] if self.replay and cam.arrival_result else time.monotonic()
            found=cam.arrivals(now)
        good={LABELS[i] for i in found.values()}
        self.plan.draw(good)
        self.total.config(text="工具到位")
        self.outcome.config(text="    ".join(f"{k}色工具  {LABELS[found[k]] if k in found else '未到位'}"
                                            for k in ("黑","蓝")),fg="#365064")
        for code,(cell,num,state) in zip(LABELS,self.tiles):
            ok=code in good
            bg,fg=point_colors(ok)
            cell.config(bg=bg)
            num.config(bg=bg,fg=fg)
            state.config(bg=bg,fg=fg,text="已到位" if ok else "未到位")

    def show_points(self):
        if LAMP_ONLY and self.count_mode.get()=="到位检测":
            return self.show_arrivals()
        with self.live.lock:
            good=set(self.live.checked)
            waiting,hold=self.live.change.waiting,self.live.change.hold
            frozen=len(good) if hold and LAMP_ONLY else None
            if frozen is not None:good.clear()
            number=self.live.number
            piece=self.live.piece
            expected=piece.next_target(good) if piece and self.live.session and not (waiting or hold) else None
            wrong_order=self.live.last_state=="out_of_order"
            last_note=self.live.note
        if self.mode in ("生产中","回放中"):
            self.plan.draw(good,expected)
        else:
            self.plan.draw(())
        title="等待上件" if waiting else f"第 {number} 轮"
        self.total.config(text=f"{title}    已确认  {len(good)} / {COUNT}" if frozen is None
                          else f"{title}    暂停 · 保留 {frozen} / {COUNT}")
        warning=self.live.warning
        if hold:warning="轮次存疑 · 请清空台面，归档后重测" if LAMP_ONLY else "暂停确认 · 等待双路恢复，保留本轮"
        if self.live.gap_count:warning=warning or f"本件有 {self.live.gap_count} 处时间跳变，需复核"
        if any(c.delay>.65 for c in self.cams.values()):
            warning=warning or "画面积压，注意录像完整性"
        note="已捕获动作，正在确认…" if time.monotonic()<self.live.pulse_until else last_note
        if frozen is not None:note="请等待离台归档"
        self.outcome.config(text=(warning+"  ·  "+note if warning else note),fg="#a93529" if warning or wrong_order else "#365064")
        while not self.live.feedback.empty():
            part,state=self.live.feedback.get()
            if hold:continue
            if part is self.live.piece and self.sound.get() and not self.replay:
                if state=="hit":self.root.bell()
        for code,(cell,num,state) in zip(LABELS,self.tiles):
            ok=code in good
            bg,fg=point_colors(ok,code==expected)
            if cell.cget("bg")==bg and state.cget("text") not in ("已到位","未到位"):continue
            cell.config(bg=bg)
            num.config(bg=bg,fg=fg)
            state.config(bg=bg,fg=fg,text="✓ 已确认" if ok else "当前应测" if code==expected else "待确认")

        if self.session and self.audit_view!=(waiting,number,good):
            green=[code for code,(cell,_,_) in zip(LABELS,self.tiles) if cell.cget("bg")=="#158353"]
            self.session.log("display",self.live.last_at,number=number,waiting=waiting,green=green)
            self.audit_view=(waiting,number,good)
        return expected

    def refresh_legend(self,*_):
        if self.count_mode.get()=="到位检测":
            self.legend.config(text="黄色 未到位    绿色 已到位")
            return
        ordered=self.count_mode.get()=="按序检测"
        self.legend.config(text=("蓝色 当前应测    " if ordered else "任意顺序    ")+
                           "黄色 待确认    绿色 已确认")

    def busy(self,mode):
        self.mode=mode
        for w in self.widgets:
            w["state"]=("readonly" if isinstance(w,ttk.Combobox) else "normal") if mode=="就绪" else "disabled"
        for btn,on in [(self.connect,mode=="就绪"),(self.close,mode in ("生产中","回放中")),
                       (self.choose,mode=="就绪"),(self.review,self.last_report is not None)]:
            btn["state"]="normal" if on else "disabled"

    def toggle_secret(self):
        if not self.remember.get():field_secret.forget()
        else:
            try:field_secret.save(self.inputs["user"].get(),self.inputs["pwd"].get())
            except ValueError:self.msg.set("填入共用凭据后，连接时将加密保存")

    def forget(self):
        field_secret.forget();self.remember.set(False);self.inputs["pwd"].set("")
        self.msg.set("已移除本机保存的相机密码")

    def thread(self,f,*args):
        def job():
            try:f(*args)
            except Exception as e:
                self.ui.put(("error",str(e) if isinstance(e,ValueError) else "本机处理失败，请检查文件、模型和可用磁盘空间。错误类型 "+type(e).__name__))
        threading.Thread(target=job,daemon=True).start()

    def load(self):
        from field_events import recover_sessions
        restored=recover_sessions(HOME)
        if LAMP_ONLY:
            self.models={"top":self.live.prepare_models()}
            label=self.live.detector_name
        else:
            self.models={v:Model(v) for v in VIEWS}
            label="模型"
        if restored:
            self.last_report=restored[-1]/"review.html"
            label=f"已恢复 {len(restored)} 个中断班次，请复核 · "+label
        self.ui.put(("ready",f"{label} 已就绪 · {self.models['top'].device} · 默认 102 子码流，按开始后自动分轮"))

    def select_source(self):
        if self.replay:
            self.replay=None
        else:
            selected=filedialog.askdirectory(title="选择包含两路 MP4 和时钟 CSV 的采集目录",initialdir=HOME)
            if not selected:return
            self.replay=Path(selected)
        self.choose.config(text="切回相机" if self.replay else "选择回放")
        self.source.config(text="离线回放 · "+self.replay.name if self.replay else "本机双路相机")

    def start(self):
        if self.mode!="就绪":return
        try:
            if shutil.disk_usage(HOME).free<2*1024**3:raise ValueError("剩余空间不足 2 GB")
            urls=dict.fromkeys(VIEWS)
            wall=None
            if self.replay:
                if not all((self.replay/(v+ext)).is_file() for v in VIEWS for ext in (".mp4","_clock.csv")):
                    raise ValueError("请选择含 side、top 两路原片和时钟文件的目录")
                try:wall=datetime.strptime(self.replay.name[:22],"%Y%m%d-%H%M%S-%f")
                except ValueError:raise ValueError("需要保留原始录像时间目录名")
            else:
                d={k:v.get().strip() if k!="pwd" else v.get() for k,v in self.inputs.items()}
                if d["side"]==d["top"]:raise ValueError("两台相机须填写不同的地址")
                urls={v:endpoint(d[v],d["channel"],d["user"],d["pwd"]) for v in VIEWS}
            if LAMP_ONLY:
                from top_scene import Scene
                try:
                    profile=Scene.load(self.scene_path)
                except (ValueError,TypeError,OSError,KeyError,cv.error) as exc:
                    raise ValueError("空台配置异常，请打开空台学习重置") from exc
                with self.live.lock:
                    self.live.configure_scene(profile)
            self.connection_error=""
            self.save_after_connect=not self.replay and self.remember.get()
            self.stop=threading.Event()
            label="demo" if live_sop.DEMO else "replay" if self.replay else "production"
            if LAMP_ONLY:label="lampreplay" if self.replay else "lamp"
            self.out=folder(label)
            self.start_time=time.monotonic()
            source="录像回放 · "+self.replay.name if self.replay else "现场生产"
            if live_sop.DEMO:source="演示 · 不作验收"+(" · 回放" if self.replay else "")
            if LAMP_ONLY:
                mode=self.count_mode.get()
                self.live.arrival_only=mode=="到位检测"
                self.live.point_order=self.ordered_targets if mode=="按序检测" else None
                source+=" · 俯视到位 / 侧视录像" if self.live.arrival_only else " · 俯视定位 / 侧视红灯 / "+mode
            self.session=Session(self.out,self.start_time,source,wall)
            self.last_report=self.out/"review.html"
            self.audit_view=None
            if LAMP_ONLY:
                self.session.log("setup",self.start_time,detector=self.live.detector_name,count_mode=mode,point_order=self.live.point_order,
                                 lamp_settings=vars(self.live.settings),learned_table=bool(profile),
                                 camera_profile="site" if self.site_camera else "default",
                                 learned_red=bool(getattr(profile,"lamp_background",None) is not None),
                                 exclusions=len(profile.polygons) if profile else 0)
            self.live.offline_replay = bool(self.replay)
            self.live.start(self.session)
            self.cams={v:Camera(v,urls[v],self.stop,self.ui,self.models.get(v)) for v in VIEWS}
            for v,c in self.cams.items():
                c.live=self.live
                if not self.replay:c.writer=Recorder(self.out,self.start_time,v)
            self.busy("回放中" if self.replay else "生产中")
            self.plan.draw(())
            self.switch_left()
            if self.replay:self.thread(self.play)
            else:
                for cam in self.cams.values():cam.start()
        except Exception as e:
            if self.live.session:self.disconnect(True)
            self.msg.set(str(e) if isinstance(e,ValueError) else "启动失败，请检查磁盘、模型和相机设置")
            if self.accept:
                self.connection_error=self.msg.get()
                self.root.after(300,self.quit)

    def play(self):
        cams=self.cams
        stop=self.stop
        counts=dict.fromkeys(VIEWS,0)
        session=self.session
        session.log("input",self.start_time,path=str(self.replay),mode="original MP4 + source clocks")
        for v,img,sec,pts,i in replay_frames(self.replay):
            if stop.is_set():return
            c=cams[v]
            c.shape=(1920,1080)
            at=self.start_time+sec
            counts[v]+=1
            self.live.submit(v,img,at,pts,i)
            self.live.inputs.join()
            if i%4==0:
                c.last=time.monotonic()
                c.annotate(img,at)
            if self.live.tasks.qsize()>1:self.live.tasks.join()
            # Only unpaced replay can wait for evidence capacity. Never
            # block the camera threads or wait while holding the live lock.
            if LAMP_ONLY:
                with self.live.slots:pass
                with self.live.media:pass
        session.log("eof",self.live.last_at,frames=counts)
        self.ui.put(("eof","原片结束，正在归档"))

    def end(self):
        if messagebox.askyesno("结束班次","结束当前采集并归档未完成轮次？日常换件无需操作。"):
            self.disconnect()

    def disconnect(self,incomplete=False,reason="停班归档"):
        if self.finishing or not self.live.session:return
        self.stop.set()
        for cam in self.cams.values():cam.finish()
        self.cams={}
        self.photos.clear()
        self.updated.clear()
        for v in VIEWS:
            self.images[v].configure(image="",text="等待开始")
            self.status[v].set("离线")
        self.finishing=self.live.stop(incomplete,reason)
        self.busy("归档中")
        self.plan.draw(())
        self.switch_left()

    def open(self):
        if self.last_report:webbrowser.open(self.last_report.as_uri())

    def tick(self):
        if self.finishing and self.finishing.is_set():
            self.finishing=None
            self.busy("就绪")
            self.msg.set(self.connection_error or self.live.warning or "已归档，可进入本班复核。")
            if self.accept:self.root.after(250,self.quit)
        while not self.ui.empty():
            kind,t=self.ui.get()
            if kind=="rejected":
                self.connection_error=t
                if self.live.session:self.disconnect(True)
            elif kind=="error":
                if self.accept:self.connection_error=t
                if self.live.session:self.disconnect(True)
                elif self.accept:self.root.after(300,self.quit)
                elif LAMP_ONLY and self.mode=="准备中":messagebox.showerror("检测启动失败",t)
            elif kind=="ready":
                self.busy("就绪")
                if self.accept:self.root.after(100,self.connect.invoke)
            elif kind=="eof":self.disconnect(reason="原片结束归档")
            self.msg.set(self.connection_error or t)
        online=0
        for v,cam in self.cams.items():
            if not self.replay and time.monotonic()-cam.last>1.5:
                self.status[v].set("等待画面或信号中断")
                self.images[v].configure(image="",text="无实时画面")
                continue
            visible=v!="side" or self.show_side.get()
            view=cam.preview if self.replay else cam.latest_preview(self.updated.get(v),visible)
            if not view:continue
            online+=1
            img,info,at=view
            if at<self.live.origin:
                self.images[v].configure(image="",text="等待本轮新画面")
                self.status[v].set("正在同步")
                continue
            if cam.delay>.65:info+=f" · 积压约 {cam.delay:.1f} 秒"
            if self.updated.get(v)==at:continue
            self.updated[v]=at
            if v=="side" and not self.show_side.get():
                self.status[v].set("侧视  ·  "+info)
                continue
            label=self.images[v]
            w=max(16,min(label.winfo_width()-4,(label.winfo_height()-4)*16//9))
            data=cv.imencode(".ppm",cv.resize(img,(w,w*9//16)))[1].tobytes()
            self.photos[v]=tk.PhotoImage(data=data,format="PPM")
            label.configure(image=self.photos[v],text="")
            self.status[v].set(info)
        expected=self.show_points()
        if self.mode in ("生产中","回放中"):
            if self.save_after_connect and online==2 and not self.stop.is_set():
                self.save_after_connect=False
                try:field_secret.save(self.inputs["user"].get().strip(),self.inputs["pwd"].get())
                except Exception:messagebox.showwarning("相机设置","本机无法保存凭据，本次检测继续。")
            elapsed=max(0,int(self.live.last_at-self.start_time))
            self.clock.set(f"{self.mode}  {elapsed//60:02}:{elapsed%60:02}")
            piece=self.live.piece
            if online<2 and not self.replay:self.msg.set("等待双路画面 · 信号中断会自动重连，保留当前进度")
            elif getattr(self.live,"arrival_only",False):
                self.msg.set("仅显示当前工具位置，移开即清除。未判定拧紧结果。")
            elif piece and LAMP_ONLY and (piece.point_order is not None or self.live.change.hold):
                if self.live.change.hold:self.msg.set("暂停计点 · 旧记录已保留，请移走工件，等待空台确认后重新放件")
                elif expected:self.msg.set(f"请测 {expected}　｜　跳号不计，轮到时请重新检测")
                elif len(self.live.checked)==COUNT:self.msg.set("视觉点位已齐 · 不作放行判定")
            elif piece:
                remaining="  ".join(k for k in LABELS[:COUNT] if k not in self.live.checked)
                status="待确认　"+remaining if remaining else "视觉点位已齐 · 不作放行判定"
                self.msg.set(status+"　｜　"+self.live.note)
            else:self.msg.set("请放置工件，俯视定位稳定后自动开始。" if LAMP_ONLY else "请放置工件，双路稳定配准后自动开始。")
        else:self.clock.set(self.mode)
        self.root.after(32,self.tick)

    def quit(self):
        if self.mode in ("生产中","回放中") and not messagebox.askyesno("退出","确认停止当前任务并退出？"):return
        if self.cams:self.disconnect()
        def finish():
            if self.finishing and not self.finishing.is_set():self.root.after(100,finish)
            else:self.root.destroy()
        finish()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--replay",type=Path)
    parser.add_argument("--accept",action="store_true")
    parser.add_argument("--demo",action="store_true",help="演示专用弱灯模式，单独归档")
    parser.add_argument("--lamp-demo",action="store_true",help="俯视定位，侧视仅检测红灯")
    rules=parser.add_mutually_exclusive_group()
    rules.add_argument("--unordered",action="store_true",help="仅 --lamp-demo：无序检测")
    rules.add_argument("--point-order",help="仅 --lamp-demo：全部目标编号，逗号分隔；默认按编号递增")
    parser.add_argument("--history",action="store_true")
    parser.add_argument("--channel",choices=("101","102"),default="102")
    args=parser.parse_args()
    LAMP_ONLY=args.lamp_demo
    live_sop.DEMO=args.demo or LAMP_ONLY
    if args.history:
        history()
        raise SystemExit()
    if args.accept and not args.replay:parser.error("--accept 只接受离线录像")
    if (args.unordered or args.point_order is not None) and not LAMP_ONLY:parser.error("检测模式参数仅适用于 --lamp-demo")
    window=tk.Tk()
    if args.accept:window.attributes("-alpha",0)
    try:app=App(window,args.replay,args.accept,args.point_order,args.unordered)
    except ValueError as exc:parser.error(str(exc))
    app.inputs["channel"].set(args.channel)
    window.mainloop()
    if args.accept and app.connection_error:parser.error(app.connection_error)
