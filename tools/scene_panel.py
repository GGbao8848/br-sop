"""Operator configuration for a fixed overhead view. No edits during a piece."""
from concurrent.futures import ThreadPoolExecutor
import time
import tkinter as tk
from tkinter import messagebox, ttk

import cv2 as cv

from field_events import atomic
from field_vision import CAL, TopLocator
import lamp_background
from top_scene import Scene, sample


def open_scene(app):
    panel=getattr(app,"scene_panel",None)
    if panel and panel.win.winfo_exists():
        panel.win.lift()
        return
    app.scene_panel=ScenePanel(app)


def validate_empty(polygons, samples, frames, side_samples):
    scene=Scene.learn(polygons,samples)
    locator=TopLocator(CAL)
    if any(locator.locate(img) is not None for img in frames):
        raise ValueError("检测到工件，请先移走工件")
    scene.lamp_background=lamp_background.learn(side_samples)
    return scene


class ScenePanel:
    def __init__(self,app):
        self.app=app
        self.win=w=tk.Toplevel(app.root)
        w.title("空台学习 · 俯视相机")
        self.width=min(960, (w.winfo_screenwidth()-64)//16*16,
                       max(480, (w.winfo_screenheight()-360)//9*16))
        self.status=ttk.Label(w,font=("Microsoft YaHei UI",12,"bold"),wraplength=self.width-20)
        self.status.pack(pady=(10,3))
        ttk.Label(w,text="移走工件和工具，关闭工具灯，手离开画面。学习期间保持台面静止，完成后自动保存。",
                  wraplength=self.width-20).pack(pady=(0,6))
        self.canvas=tk.Canvas(w,width=self.width,height=self.width*9//16,bg="#142537",highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind("<Button-1>",self.add)
        self.pending=[]
        self.polys=[]
        self.busy=False
        self.saved=False
        self.photo=None
        self.pool=ThreadPoolExecutor(max_workers=1)
        w.protocol("WM_DELETE_WINDOW",self.close)
        self.note=tk.StringVar()
        try:
            profile=Scene.load(app.scene_path)
            if profile:
                self.polys=list(profile.polygons)
                self.saved=True
        except (ValueError,OSError,KeyError,TypeError,cv.error):
            self.note.set("配置损坏，请停班后删除旧配置")
        self.edit=tk.BooleanVar(w,False)
        options=ttk.Frame(w)
        options.pack(pady=5)
        self.guide=None
        self.toggle=ttk.Checkbutton(options,variable=self.edit,text="可选 · 标记固定遮挡（没有横杆或挡板可跳过）",command=self.refresh)
        self.toggle.pack(side="left")
        ttk.Button(options,text="▶ 看画法示范",command=self.show_guide).pack(side="left",padx=6)
        self.drawer=ttk.Frame(w)
        self.drawer.pack()
        self.tools=ttk.Frame(self.drawer)
        self.hint=ttk.Label(self.tools,wraplength=self.width-20)
        self.hint.pack()
        row=ttk.Frame(self.tools)
        row.pack()
        self.buttons=[]
        for name,cmd in (("完成这个区域",self.finish),("撤销上一步",self.undo),("移除全部遮挡",self.clear)):
            button=ttk.Button(row,text=name,command=cmd)
            button.pack(side="left",padx=3)
            self.buttons.append(button)
        self.progress=ttk.Progressbar(w,maximum=9,length=self.width-30)
        self.progress.pack(pady=5)
        ttk.Label(w,textvariable=self.note,wraplength=self.width-15,foreground="#125c79").pack()
        row=ttk.Frame(w)
        row.pack(pady=8)
        self.primary=ttk.Button(row,style="Main.TButton",command=self.learn)
        self.primary.pack(side="left",padx=5)
        self.done=ttk.Button(row,text="返回主界面",command=self.close)
        self.done.pack(side="left",padx=5)
        self.remove=ttk.Button(row,text="删除已保存配置",command=self.reset)
        self.has_config=app.scene_path.exists()
        self.paint()

    def show_guide(self):
        from scene_guide import MaskGuide
        if self.guide and self.guide.win.winfo_exists():
            self.guide.win.lift()
            self.guide.restart()
        else:
            self.guide=MaskGuide(self.win)

    def blocked(self):
        app=self.app
        live=app.live
        if app.replay:return "回放无法学习。请结束回放，在主界面点「切回相机」"
        if app.mode=="就绪":return "请返回主界面点「开始」，保持台面空置"
        if app.mode!="生产中" or not live.session:return "等待班次启动并连接两路相机"
        if live.piece is not None or not live.change.waiting:
            return "当前轮次未结束，请移走工件并等待归档"
        if not self.latest() or not live.streams_ready(time.monotonic()):
            return "等待俯视和侧视画面恢复稳定"
        if live.tasks.unfinished_tasks:return "等待上一轮动作处理完成"
        if self.pending:return "请先完成遮挡区域，或撤销已点的顶点"
        return ""

    def refresh(self):
        reason=self.blocked()
        n=len(self.pending)
        if self.edit.get():
            self.tools.pack()
            self.hint.configure(text=f"沿边依次单击，矩形点 4 个角。已选 {n} 点。橙色区域及周边 38 像素暂停计点。")
        else:self.tools.pack_forget()
        def enable(button,ok):
            button.configure(state="normal" if ok and not self.busy else "disabled")
        enable(self.toggle,not n)
        for b,ok in zip(self.buttons,(n>=3,n or self.polys,n or self.polys)):
            enable(b,ok)
        if self.app.mode=="就绪" and self.has_config:
            self.remove.pack(side="left",padx=5)
        else:self.remove.pack_forget()
        enable(self.primary,not reason)
        enable(self.done,True)
        label="重新学习并保存" if self.saved else "确认台面已清空，开始学习"
        self.primary.configure(text="学习中…" if self.busy else label)
        title="正在学习，请保持台面静止" if self.busy else reason
        if not title:
            title="已保存空台 · 换台或移机后请重新学习" if self.saved else "相机已就绪 · 请确认画面中只有空台"
        self.status.configure(text=title,foreground="#995400" if reason else "#096658")
        self.toggle.configure(text=f"可选 · 标记固定遮挡（当前 {len(self.polys)} 个，无需遮挡可跳过）")

    def close(self):
        if self.busy:return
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
        self.refresh()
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
            c.create_text(self.width/2,100,text="暂无实时俯视画面",fill="white")
        self.win.after(120,self.paint)

    def add(self,event):
        if self.busy or not self.edit.get() or not self.latest():return
        self.pending.append([int(event.x*1920/self.width),int(event.y*1920/self.width)])
        self.note.set("遮挡未保存，请完成区域后学习空台")

    def finish(self):
        if self.busy:return
        try:Scene(self.polys+[self.pending])
        except ValueError as exc:
            self.note.set(str(exc))
            return
        self.polys.append(self.pending)
        self.pending=[]
        self.note.set("区域已画好，点击学习按钮后才会保存")

    def undo(self):
        if not self.busy and (self.pending or self.polys):
            (self.pending or self.polys).pop()
            self.note.set("草稿未保存，请重新学习空台")

    def clear(self):
        if not self.busy:
            self.pending,self.polys=[],[]
            self.note.set("已移除草稿中的遮挡，重新学习后才会生效")

    def reset(self):
        if self.busy or self.app.mode!="就绪":
            self.note.set("请先结束班次")
            return
        if messagebox.askyesno("重置机位","删除本机遮挡和空台设置，恢复绿色台面判断？",parent=self.win):
            try:self.app.scene_path.unlink(missing_ok=True)
            except OSError as exc:
                self.note.set(str(exc))
                return
            self.has_config=self.saved=False
            self.clear()
            self.note.set("已重置，下一班使用绿色台面判断")

    def learn(self):
        if self.busy:return
        if self.blocked():
            self.refresh()
            return
        self.busy=True
        self.progress["value"]=0
        self.refresh()
        self.session=self.app.live.session
        self.side_samples=[]
        self.side_last=0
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
                side=self.app.cams.get("side")
                latest=side.latest if side else None
                if not latest or abs(latest[1]-stamp)>.35 or latest[1]<=self.side_last:
                    raise ValueError("侧视画面未更新，请检查连接")
                self.side_last=latest[1]
                self.side_samples.append(lamp_background.observe(latest[0]))
                self.last=stamp
                self.samples.append(sample(img))
                self.progress["value"]=len(self.samples)
                self.note.set(f"正在采集空台和侧视红色背景 {len(self.samples)} / 8")
                if len(self.samples) in (1,8):self.frames.append(img)
                if len(self.samples)==8:
                    self.note.set("画面采集完成，正在检查是否有工件…")
                    self.future=self.pool.submit(validate_empty,self.polys,self.samples,self.frames,self.side_samples)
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
                self.has_config=self.saved=True
                self.progress["value"]=9
                self.edit.set(False)
                self.note.set(f"空台与红色背景已生效 · {len(scene.polygons)} 个遮挡区。可以返回主界面放入工件。")
                self.busy=False
                self.refresh()
                return
            self.win.after(150,self.step)
        except (OSError,ValueError,cv.error,RuntimeError) as exc:
            self.note.set(f"学习失败 · {exc}。请排除问题后重试")
            self.progress["value"]=0
            self.busy=False
            self.refresh()
