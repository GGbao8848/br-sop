"""Windows, local-only dual RTSP preview and evidence capture."""
import csv
import ipaddress
import os
from pathlib import Path
import queue
import shutil
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from urllib.parse import quote
import webbrowser

from field_review import CFG, COUNT, HOME, Model, VIEWS, cv, folder, np, register, resize, run
from field_vision import LABELS
import field_secret
from live_sop import Live

TITLES={"side":"侧视","top":"俯视"}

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

    def write(self,frame,now,pts):
        self.video.write(frame)
        self.clock.writerow([round((now-self.start)*1000,3),round(pts,3)])
        self.frames+=1
        if self.frames%25==0:
            self.handle.flush()
            if shutil.disk_usage(self.out).free<600*1024**2: raise OSError("磁盘空间不足")

    def close(self):
        self.video.release()
        self.handle.close()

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
        self.preview=None
        self.worker=threading.Thread(target=self.capture,args=(source,),daemon=True)
        self.annotator=threading.Thread(target=self.paint,daemon=True)

    def start(self):
        self.worker.start()
        self.annotator.start()

    def finish(self):
        with self.lock:
            if self.writer:
                self.writer.close()
                self.writer=None

    def capture(self,source):
        cap=None
        try:
            cap=cv.VideoCapture(source,cv.CAP_FFMPEG,[cv.CAP_PROP_OPEN_TIMEOUT_MSEC,6000,
                cv.CAP_PROP_READ_TIMEOUT_MSEC,4500,cv.CAP_PROP_N_THREADS,3])
            if not cap.isOpened():
                self.error="连接失败，请检查网线、IP、通道和共用凭据"
                return
            if cap.get(3)*9!=cap.get(4)*16:
                self.error="请使用原始 16:9 画面"
                return
            self.fps=cap.get(cv.CAP_PROP_FPS)
            self.shape=(round(cap.get(3)),round(cap.get(4)))
            if not 24<=self.fps<=26:
                self.error="相机须为 25 fps，当前 %.1f"%self.fps
                return
            while not self.stop.is_set():
                ok,raw=cap.read()
                now=time.monotonic()
                if self.stop.is_set():break
                if not ok:
                    self.error="视频断流，本轮需复核"
                    break
                frame=resize(raw)
                self.last=now
                self.latest=(frame,now)
                pts=cap.get(cv.CAP_PROP_POS_MSEC)
                with self.lock:
                    if self.writer and now>=self.writer.start:self.writer.write(frame,now,pts)
                if self.live:
                    try:self.live.submit(self.view,frame,now,pts)
                    except Exception:
                        self.live.note="实时判定异常，录像继续"
                        self.live=None
        except Exception:
            self.error="连接、解码或磁盘写入失败"
        finally:
            if self.error and not self.stop.is_set():
                self.ui.put(("error",TITLES[self.view]+" · "+self.error))
                self.stop.set()
            self.finish()
            if cap is not None:cap.release()

    def paint(self):
        update=0
        registered=None
        stamp=0
        try:
            while not self.stop.wait(.045):
                if self.latest is None:continue
                img,at=self.latest
                if at==stamp:continue
                stamp=at
                boxes,red,_=self.model.predict(img)
                if at>=update:
                    registered,n=register(self.model.loc,self.view,img)
                    update=time.monotonic()+(.85 if self.view=="side" and registered is not None else 1.6)
                vis=cv.resize(img,(960,540))
                info="配准未通过 · 检查方向和机位"
                if registered is not None:
                    info=f"已配准 · {n} 内点"
                    pts=registered[0] if self.view=="side" else registered
                    for k,pt in enumerate(pts):
                        x,y=np.rint(pt*.5).astype(int)
                        color=(70,216,255) if k<COUNT else (150,138,133)
                        if k<COUNT and self.live and LABELS[k] in self.live.checked:color=(105,240,73)
                        if self.view=="side":
                            base=tuple(np.rint(registered[1,k]*.5).astype(int))
                            cv.line(vis,(x,y),base,color,1,cv.LINE_AA)
                        cv.circle(vis,(x,y),5 if k<COUNT else 3,color,2,cv.LINE_AA)
                        if k<COUNT:
                            for col,w in [((0,0,0),3),(color,1)]:
                                cv.putText(vis,LABELS[k],(x+5,y-5),cv.FONT_HERSHEY_SIMPLEX,.48,col,w,cv.LINE_AA)
                for x,y,u,v in np.rint(boxes*.75).astype(int):
                    cv.rectangle(vis,(x,y),(u,v),(255,214,40),2)
                if self.view=="side":info+="   ·   "+("有红光" if red>=10 else "未见红光")
                self.preview=(vis,f"{self.shape[0]} × {self.shape[1]}  ·  工具框 {len(boxes)}  ·  "+info,at)
        except Exception:
            self.ui.put(("error",TITLES[self.view]+"预览推理异常，请检查模型与标定文件"))
            self.stop.set()

class App:
    def __init__(self,root):
        self.root=root
        root.title("双机位现场验证   /   本机内部使用")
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
        self.live=Live()
        self.tiles=[]
        self.round_no=1
        try:user,pwd=field_secret.load()
        except Exception:user,pwd="",""
        self.remember=tk.BooleanVar(value=bool(pwd))
        self.inputs={k:tk.StringVar(value=v) for k,v in dict(side=CFG.get("side_ip",""),top=CFG.get("top_ip",""),
                      user=user,pwd=pwd,channel="101").items()}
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
        lab(bar,"SOP  /  实时验证",font=("Microsoft YaHei UI",18,"bold"))
        lab(bar,"反向件   ·   双路视觉确认   ·   不控制产线")
        btn(bar,"相机设置",self.toggle_settings)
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
        self.connect=btn(f,"连接两台相机",self.connect_pair,"Main.TButton")
        self.close=btn(f,"断开",self.disconnect)
        self.record=btn(f,"开始录制",self.begin,"Main.TButton")
        self.analyze=btn(f,"停止并复核",self.end,"Stop.TButton")
        self.import_btn=btn(f,"复核已有录像",self.import_files)
        self.review=btn(f,"打开报告",self.open)
        btn(f,"记录目录",lambda:os.startfile(self.out or HOME))
        btn(f,"新一件 · 清零",self.new_round,"Main.TButton")
        box=tk.Frame(self.root,bg="#eef2f5");box.pack(padx=18,fill="both",expand=True)
        box.grid_rowconfigure(0,weight=1)
        for i,v in enumerate(VIEWS):
            box.grid_columnconfigure(i,weight=1,uniform="equal")
            a=tk.Frame(box,bg="#102334");a.grid(row=0,column=i,sticky="nsew",padx=3)
            a.pack_propagate(False)
            tk.Label(a,text=TITLES[v],font=("Microsoft YaHei UI",12,"bold"),fg="#9bedde",bg="#102334",anchor="w").pack(fill="x",padx=12,pady=5)
            tk.Label(a,textvariable=self.status[v],bg="#102334",fg="white",anchor="w").pack(side="bottom",fill="x",pady=7,padx=12)
            self.images[v]=tk.Label(a,bg="#0b1925",fg="#9cb3c1",text="等待连接")
            self.images[v].pack(expand=True,fill="both")
        footer=tk.Frame(self.root,bg="#eef2f5")
        footer.pack(fill="x",side="bottom",padx=20,pady=10)
        title=tk.Frame(footer,bg="#eef2f5");title.pack(fill="x",pady=(0,8))
        self.total=lab(title,"",font=("Microsoft YaHei UI",15,"bold"))
        self.outcome=lab(title,"",fg="#365064")
        tk.Label(title,text="黄色  未测 / 待确认      绿色  已确认",bg="#eef2f5",fg="#35505d").pack(side="right")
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

    def toggle_settings(self):
        if self.settings.winfo_manager():self.settings.pack_forget()
        else:self.settings.pack(before=self.controls,fill="x",padx=18,pady=2)

    def new_round(self):
        if self.live.checked and not messagebox.askyesno("新一件","清除本件的点位状态？已保存的录像不受影响。"):return
        self.round_no+=1
        self.live.reset()
        self.show_points()

    def show_points(self):
        good=self.live.checked.copy()
        self.total.config(text=f"第 {self.round_no} 件    已确认  {len(good)} / {COUNT}")
        self.outcome.config(text=self.live.note)
        for code,(cell,num,state) in zip(LABELS,self.tiles):
            ok=code in good
            bg,fg=("#158353","#ffffff") if ok else ("#ffda67","#463511")
            if cell.cget("bg")==bg:continue
            cell.config(bg=bg)
            num.config(bg=bg,fg=fg)
            state.config(bg=bg,fg=fg,text="✓ 已确认" if ok else "待确认")

    def busy(self,mode):
        self.mode=mode
        for w in self.widgets:
            w["state"]=("readonly" if isinstance(w,ttk.Combobox) else "normal") if mode=="离线" else "disabled"
        for btn,on in [(self.connect,mode=="离线"),(self.close,mode in ("连接中","预览")),
                       (self.record,mode=="预览"),(self.analyze,mode=="录制"),(self.import_btn,mode=="离线"),
                       (self.review,self.last_report is not None)]:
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
        self.models={v:Model(v) for v in VIEWS}
        self.ui.put(("ready","两套模型已加载。请核对相机地址、共用凭据和通道，默认 101 主码流。"))

    def connect_pair(self):
        try:
            d={k:v.get().strip() if k!="pwd" else v.get() for k,v in self.inputs.items()}
            if d["side"]==d["top"]:raise ValueError("两台相机须填写不同的地址")
            urls={v:endpoint(d[v],d["channel"],d["user"],d["pwd"]) for v in VIEWS}
            if self.remember.get():field_secret.save(d["user"],d["pwd"])
            else:field_secret.forget()
            self.stop=threading.Event()
            self.live.reset()
            self.cams={v:Camera(v,urls[v],self.stop,self.ui,self.models[v]) for v in VIEWS}
            for cam in self.cams.values():cam.live=self.live
            self.busy("连接中")
            self.msg.set("正在连接，请等两路画面都出现后核对点位…")
            for cam in self.cams.values():cam.start()
        except ValueError as e:self.msg.set(str(e))
        except OSError:self.msg.set("凭据保存失败，请取消记住后重试")

    def disconnect(self):
        if self.cams:
            self.stop.set()
            for cam in self.cams.values():cam.finish()
        self.cams.clear();self.photos.clear();self.updated.clear()
        for v in VIEWS:
            self.images[v].configure(image="",text="等待连接")
            self.status[v].set("离线")
        self.busy("离线")
        self.msg.set("已断开，录制的内容保留在记录目录")

    def begin(self):
        if not all(time.monotonic()-c.last<1 for c in self.cams.values()):
            self.msg.set("请等两路画面恢复");return
        if shutil.disk_usage(HOME).free<2*1024**3:
            self.msg.set("可用空间不足 2 GB，请先腾出空间");return
        self.out=folder("capture")
        self.last_report=None
        self.start_time=time.monotonic()+.45
        try:
            for v,c in self.cams.items():
                with c.lock:c.writer=Recorder(self.out,self.start_time,v)
        except Exception:
            self.disconnect();self.msg.set("录制初始化失败，请检查磁盘及编码器");return
        self.busy("录制")
        self.msg.set("正在本机录制。请记下真实动作顺序，结束后点击「停止并复核」。")

    def end(self,incomplete=False):
        for cam in self.cams.values():cam.finish()
        if incomplete:(self.out/"incomplete.txt").write_text("stream interrupted",encoding="utf8")
        self.disconnect()
        self.process({v:self.out/(v+".mp4") for v in VIEWS},True)

    def import_files(self):
        files={}
        for v in VIEWS:
            path=filedialog.askopenfilename(title="选择"+TITLES[v]+"录像",filetypes=[("视频","*.mp4 *.mkv *.mov *.avi"),("全部","*.*")])
            if not path:return
            files[v]=Path(path)
        self.out=folder("files")
        self.process(files,False)

    def process(self,files,live):
        self.last_report=None
        self.busy("复核")
        self.msg.set("本轮已结束，正在逐帧处理，原始录像不改动。")
        def review():
            data=run(files,self.out,self.models,live,lambda t:self.ui.put(("text",t)))
            msg=f'本轮有 {len(data["events"])} 个亮灯候选，{len(data["gaps"])} 个时间缺口。请打开报告核对。'
            self.ui.put(("done",msg))
        self.thread(review)

    def open(self):
        if self.last_report:webbrowser.open(self.last_report.as_uri())

    def tick(self):
        while not self.ui.empty():
            kind,t=self.ui.get()
            if kind=="error":
                if self.mode=="录制":self.end(True)
                elif self.cams:self.disconnect()
                elif self.models:self.busy("离线")
            elif kind in ("ready","done"):
                if kind=="done":self.last_report=self.out/"review.html"
                self.busy("离线")
            self.msg.set(t)
        online=0
        for v,cam in self.cams.items():
            if time.monotonic()-cam.last>1.5:
                self.status[v].set("等待画面或信号中断")
                self.images[v].configure(image="",text="无实时画面")
                continue
            view=cam.preview
            if not view:continue
            online+=1
            img,info,at=view
            if self.updated.get(v)==at:continue
            self.updated[v]=at
            label=self.images[v]
            w=max(16,min(label.winfo_width()-4,(label.winfo_height()-4)*16//9))
            data=cv.imencode(".ppm",cv.resize(img,(w,w*9//16)))[1].tobytes()
            self.photos[v]=tk.PhotoImage(data=data,format="PPM")
            label.configure(image=self.photos[v],text="")
            self.status[v].set(info)
        if self.mode=="连接中" and online==2:
            self.busy("预览")
            self.msg.set("实时判定中   ·   蓝框为工具，灰圈为干扰点。更换工件请点「新一件」，录像可独立开启。")
        self.show_points()
        if self.mode=="录制":
            elapsed=max(0,int(time.monotonic()-self.start_time))
            counts=" / ".join(str(c.writer.frames if c.writer else 0) for c in self.cams.values())
            self.clock.set(f"REC  {elapsed//60:02}:{elapsed%60:02}   {counts}")
        else:self.clock.set(self.mode)
        self.root.after(90,self.tick)

    def quit(self):
        if self.mode in ("录制","复核") and not messagebox.askyesno("退出","现在退出会中断本轮分析，仍要退出吗？"):return
        if self.mode=="录制":(self.out/"incomplete.txt").write_text("closed by operator",encoding="utf8")
        self.disconnect()
        self.root.destroy()

if __name__=="__main__":
    window=tk.Tk()
    App(window)
    window.mainloop()
