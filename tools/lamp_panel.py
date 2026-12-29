"""Station-local lamp tuning, with a separate preview of unsaved settings."""
import time
import tkinter as tk
from tkinter import ttk, messagebox
from dataclasses import asdict

import cv2 as cv
from lamp_spot import DEFAULT, FIELDS, LampSettings, lamp


def show(app):
    existing=getattr(app,"lamp_window",None)
    if existing and existing.winfo_exists():
        existing.lift()
        return
    win=app.lamp_window=tk.Toplevel(app.root)
    win.title("侧视红灯调试")
    win.resizable(False,False)
    live=app.live
    live.debug=True
    values={k:tk.StringVar(value=str(v)) for k,v in asdict(live.settings).items()}
    def read():
        return LampSettings(**{k:int(v.get()) for k,v in values.items()})
    def reset():
        for k,v in asdict(DEFAULT).items():values[k].set(str(v))
    def save():
        if app.mode!="就绪":return
        try:
            config=read()
            config.save(app.lamp_path)
        except (ValueError,OSError) as e:
            messagebox.showerror("未保存",str(e),parent=win)
            return
        live.settings=config
        mode="快速" if config.rapid else "标准"
        app.msg.set(f"红灯参数已保存 · {mode} · {config.frames} 帧，下次开始生效")
        close()
    def close():
        live.debug=False
        live.debug_frame=None
        live.diagnostic=None
        win.destroy()
    win.protocol("WM_DELETE_WINDOW",close)
    body=ttk.Frame(win,padding=12)
    body.pack()
    canvas=tk.Canvas(body,width=480,height=270,bg="#102334",highlightthickness=0)
    canvas.grid(row=0,column=0,columnspan=4)
    note=ttk.Label(body,text="拖动框选搜索区域。亮点面积按 960×540 计算。")
    note.grid(row=1,column=0,columnspan=4,pady=5)
    status=ttk.Label(body,foreground="#006254",wraplength=475)
    status.grid(row=2,column=0,columnspan=4,sticky="w")
    def start(e):
        canvas.anchor_xy=(e.x,e.y)
    def drag(e):
        if not hasattr(canvas,"anchor_xy"):return
        a,b=canvas.anchor_xy
        x,u=sorted((a,e.x))
        y,v=sorted((b,e.y))
        for key,n in zip(("left","top","right","bottom"),(x/4.8,y/2.7,u/4.8,v/2.7)):
            values[key].set(str(min(100,max(0,round(n)))))
    canvas.bind("<Button-1>",start)
    canvas.bind("<B1-Motion>",drag)
    for i,(k,(label,lo,hi)) in enumerate(FIELDS.items()):
        if k=="rapid":
            ttk.Checkbutton(body,text="快速触发",variable=values[k],onvalue="1",
                            offvalue="0").grid(row=8,column=2,columnspan=2,sticky="w")
            continue
        r,c=3+i//2,2*(i%2)
        ttk.Label(body,text=label).grid(row=r,column=c,sticky="w",pady=3)
        ttk.Spinbox(body,textvariable=values[k],from_=lo,to=hi,width=7).grid(row=r,column=c+1)
    def fast(frames):
        values["rapid"].set("1")
        values["frames"].set(str(frames))
        values["gap"].set("100")
    presets=ttk.Frame(body)
    presets.grid(row=9,column=1,columnspan=2)
    for title,n in (("快速",4),("灵敏",3),("极速",2)):
        ttk.Button(presets,text=f"{title} · {n} 帧",width=10,
                   command=lambda count=n:fast(count)).pack(side="left")
    ttk.Label(body,text="极速 2 帧易受短闪影响。快速模式不排除长亮，仍需俯视确认。").grid(
        row=11,column=0,columnspan=4,sticky="w")
    ttk.Button(body,text="恢复默认值",command=reset).grid(row=9,column=0,pady=8)
    apply=ttk.Button(body,text="保存并应用",command=save)
    apply.grid(row=9,column=3)
    hint=ttk.Label(body,foreground="#984114")
    hint.grid(row=10,column=0,columnspan=4)
    def update():
        busy=app.mode!="就绪"
        apply.configure(state="disabled" if busy else "normal")
        canvas.delete("all")
        try:
            cfg=read()
        except ValueError as e:
            hint.configure(text=str(e)[:55])
            win.after(120,update)
            return
        draft=cfg!=live.settings
        hint.configure(text=("草稿仅预览，" if draft else "")+
                       ("结束班次后可保存" if busy else "保存到本机，重启后保留"))
        frame=getattr(live,"debug_frame",None)
        diag=live.diagnostic or {}
        if not live.piece:
            side=app.cams.get("side")
            frame=side.latest if side and not app.replay else None
            if frame:
                img,stamp=frame
                frame=(stamp,img)
            diag={"reason":"等待工件放稳，仅预览"}
        if not frame or not live.session or time.monotonic()-frame[0]>1:
            canvas.create_text(240,135,text="等待本轮侧视画面",fill="white")
            status.configure(text="开班后可预览，录像回放需等待本轮工件放稳")
        else:
            img=frame[1]
            vis=cv.resize(img,(480,270))
            from camera_profile import current
            background=getattr(live.scene,"lamp_background",None)
            if background is not None:
                hint.configure(text=hint.cget("text")+" · 橙线为已学红色背景")
                mask=cv.resize(background,(480,270),interpolation=cv.INTER_NEAREST)
                outlines=cv.findContours((mask>0).astype("uint8"),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
                cv.drawContours(vis,outlines,-1,(0,150,255),1)
            elif current():
                for x,y,r,b in current().zones:
                    cv.rectangle(vis,(x//4,y//4),(r//4,b//4),(0,150,255),1)
            preview={}
            pos=lamp(img,cfg,preview,background)
            if preview["box"]:
                x,y,w,h=preview["box"]
                cv.rectangle(vis,(x//2-4,y//2-4),((x+w)//2+4,(y+h)//2+4),
                             (80,245,100) if pos else (0,150,255),2)
            canvas.photo=tk.PhotoImage(data=cv.imencode(".ppm",vis)[1].tobytes(),format="PPM")
            canvas.create_image(0,0,image=canvas.photo,anchor="nw")
            status.configure(text=f"预览  R {preview['red']}  面积 {preview['area']}  {preview['reason']}\n"
                             f"实际  {diag.get('frames',0)} 帧  {diag.get('reason','')}  上次 {diag.get('result') or '等待亮灯'}")
        canvas.create_rectangle(*(min(x/2,limit) for x,limit in zip(cfg.bounds(),(479,269,479,269))),
                                outline="#35def3",width=2)
        win.after(120,update)
    update()
