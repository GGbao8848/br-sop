"""Operator configuration for a fixed overhead view. No edits during a piece."""
from concurrent.futures import ThreadPoolExecutor
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2 as cv

from field_events import atomic
from field_vision import CAL, TopLocator
from top_scene import Scene, sample


def open_scene(app):
    panel=getattr(app,"scene_panel",None)
    if panel and panel.win.winfo_exists():
        panel.win.lift()
        return
    app.scene_panel=ScenePanel(app)


def validate_empty(polygons, samples, frames):
    scene=Scene.learn(polygons,samples)
    locator=TopLocator(CAL)
    if any(locator.locate(img) is not None for img in frames):
        raise ValueError("检测到工件，请先移走工件")
    return scene


class ScenePanel:
    def __init__(self,app):
        self.app=app
        self.win=w=tk.Toplevel(app.root)
        w.title("俯视机位 · 固定遮挡与空台")
        self.width=min(960, (w.winfo_screenwidth()-64)//16*16,
                       max(480, (w.winfo_screenheight()-260)//9*16))
        ttk.Label(w,text="开始采集后清空台面。沿金属杆或板的外沿点击顶点，每个区域点一次「闭合」。"
                  "\n橙色为遮挡，外扩 38 像素内的螺柱暂停计点。移机后请重新配置并学习空台。").pack(pady=6)
        self.canvas=tk.Canvas(w,width=self.width,height=self.width*9//16,bg="#142537",highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>",self.add)
        self.pending=[]
        self.polys=[]
        self.busy=False
        self.photo=None
        self.pool=ThreadPoolExecutor(max_workers=1)
        w.protocol("WM_DELETE_WINDOW",self.close)
        self.note=tk.StringVar(value="等待俯视实时画面")
        try:
            profile=Scene.load(app.scene_path)
            if profile:
                self.polys=profile.polygons
                self.note.set("已加载本机空台和遮挡配置")
        except (ValueError,OSError,KeyError,TypeError,cv.error):
            self.note.set("配置损坏，请停班后重置")
        row=ttk.Frame(w)
        row.pack(pady=6)
        for name,cmd in (("闭合",self.finish),("撤销",self.undo),("清空草稿",self.clear),
                         ("学习空台并保存",self.learn),("停班重置",self.reset)):
            ttk.Button(row,text=name,command=cmd).pack(side="left",padx=3)
        ttk.Label(w,textvariable=self.note,wraplength=self.width-15).pack(pady=4)
        self.paint()

    def close(self):
        self.pool.shutdown(wait=False,cancel_futures=True)
        self.win.destroy()

    def latest(self):
        cam=self.app.cams.get("top")
        value=cam.latest if cam and not self.app.replay else None
        if value and 0<=time.monotonic()-value[1]<.4:
            return value
        return None

    def paint(self):
        pair=self.latest()
        c=self.canvas
        c.delete("all")
        if pair:
            w=self.width
            img=cv.resize(pair[0],(w,w*9//16))
            self.photo=tk.PhotoImage(master=self.win,data=cv.imencode(".ppm",img)[1].tobytes(),format="PPM")
            c.create_image(0,0,image=self.photo,anchor="nw")
            for poly in self.polys+[self.pending]:
                xy=[v*w/1920 for pt in poly for v in pt]
                if poly is not self.pending:
                    c.create_polygon(*xy,outline="#ff9518",width=3,fill="#ff9518",stipple="gray25")
                elif len(poly)>1:
                    c.create_line(*xy,fill="#ffeb60",width=2)
                for x,y in zip(xy[::2],xy[1::2]):
                    c.create_oval(x-3,y-3,x+3,y+3,fill="#ffeb60")
        else:
            c.create_text(self.width/2,100,text="请切回相机并开始采集，等待俯视新画面",fill="white")
        self.win.after(120,self.paint)

    def add(self,event):
        if self.busy or not self.latest():return
        self.pending.append([int(event.x*1920/self.width),int(event.y*1920/self.width)])
        self.note.set("草稿未保存，请闭合区域后学习空台")

    def finish(self):
        if self.busy:return
        try:Scene(self.polys+[self.pending])
        except ValueError as exc:
            self.note.set(str(exc))
            return
        self.polys.append(self.pending)
        self.pending=[]

    def undo(self):
        if not self.busy and (self.pending or self.polys):
            (self.pending or self.polys).pop()
            self.note.set("草稿未保存，请重新学习空台")

    def clear(self):
        if not self.busy:
            self.pending,self.polys=[],[]
            self.note.set("已清空草稿，学习后才会生效")

    def reset(self):
        if self.busy or self.app.mode!="就绪":
            self.note.set("请先结束班次")
            return
        if messagebox.askyesno("重置机位","删除本机遮挡和空台设置，恢复绿色台面判断？",parent=self.win):
            try:self.app.scene_path.unlink(missing_ok=True)
            except OSError as exc:
                self.note.set(str(exc))
                return
            self.clear()
            self.note.set("已重置，下一班使用绿色台面判断")

    def learn(self):
        if self.busy:return
        if self.pending:
            self.note.set("请先闭合或撤销未完成的区域")
            return
        if not self.latest() or self.app.live.piece is not None:
            self.note.set("请在相机采集、等待上件时学习，不能在检测中换配置")
            return
        if not messagebox.askyesno("空台学习","请确认工件、工具和人员均已离开台面。保持约两秒，保存到本机？",parent=self.win):
            return
        self.busy=True
        self.session=self.app.live.session
        self.samples=[]
        self.frames=[]
        self.future=None
        self.last=0
        self.note.set("采集空台中，请保持台面静止…")
        self.step()

    def step(self):
        live=self.app.live
        try:
            pair=self.latest()
            if (not pair or not self.session or live.session is not self.session or live.piece
                    or not live.streams_ready(time.monotonic())):
                raise ValueError("画面中断或已有工件，未保存")
            img,stamp=pair
            if self.future is None:
                if self.last and not 0<stamp-self.last<.4:
                    raise ValueError("采样不连续，请重新学习")
                self.last=stamp
                self.samples.append(sample(img))
                if len(self.samples) in (1,8):self.frames.append(img)
                if len(self.samples)==8:
                    self.future=self.pool.submit(validate_empty,self.polys,self.samples,self.frames)
            elif self.future.done():
                scene=self.future.result()
                if not scene.empty(img):
                    raise ValueError("台面已变化，未保存")
                content=scene.encode()
                with live.lock:
                    if live.session is not self.session or live.piece or not live.change.waiting:
                        raise ValueError("轮次已变化，未保存")
                    if live.tasks.unfinished_tasks:
                        raise ValueError("上一轮仍有动作处理中，请稍后再学习")
                    atomic(self.app.scene_path,content)
                    live.configure_scene(scene)
                    live.origin=max(live.origin,stamp)
                    live.session.log("scene",stamp,exclusions=len(scene.polygons))
                self.note.set(f"空台已学习，{len(scene.polygons)} 个遮挡区已生效")
                self.busy=False
                return
            self.win.after(150,self.step)
        except (OSError,ValueError,cv.error,RuntimeError) as exc:
            self.note.set(str(exc))
            self.busy=False
