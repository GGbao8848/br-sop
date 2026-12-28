"""Offline illustration only. No camera, calibration or session access."""
import tkinter as tk
from tkinter import ttk


class MaskGuide:
    corners = ((94, 137), (419, 74), (427, 114), (102, 177))
    steps = (
        "先找挡住镜头的固定横杆。没有遮挡就跳过画图，直接学习空台。",
        "勾选「标记固定遮挡」，在实时画面点横杆左上角。",
        "沿上边点右上角。逐个单击，不用按住拖动。",
        "接着点右下角。矩形还差一个角，先别完成。",
        "点左下角。沿边缘绕一圈，不用再点起点。",
        "点击「完成这个区域」。橙色应只盖住横杆，画错可撤销。",
        "检查橙色范围，清空台面后点学习按钮保存。多根横杆分别画。",
    )

    def __init__(self, parent):
        self.win = w = tk.Toplevel(parent)
        w.title("固定遮挡怎么画 · 循环示范")
        w.transient(parent)
        ttk.Label(w, text="只圈固定横杆或挡板，不圈工件和工作台",
                  font=("Microsoft YaHei UI", 12, "bold")).pack(pady=8)
        self.canvas = tk.Canvas(w, width=520, height=254, bg="#102437", highlightthickness=0)
        self.canvas.pack(padx=10)
        self.caption = ttk.Label(w, wraplength=495, width=54, anchor="center", justify="center")
        self.caption.pack(pady=9)
        row = ttk.Frame(w)
        row.pack(pady=(0, 10))
        self.play = ttk.Button(row, text="暂停", command=self.toggle)
        self.play.pack(side="left")
        for text, command in (("下一步", self.next), ("从头看", self.restart), ("返回空台学习", w.destroy)):
            ttk.Button(row, text=text, command=command).pack(side="left", padx=3)
        self.timer = None
        self.restart()

    def pause(self):
        if self.timer is not None:
            self.win.after_cancel(self.timer)
            self.timer = None
        self.play.configure(text="继续")

    def toggle(self):
        if self.timer is None:
            self.tick()
        else:
            self.pause()

    def next(self):
        self.pause()
        self.index = (self.index + 1) % len(self.steps)
        self.draw()

    def restart(self):
        self.pause()
        self.index = -1
        self.tick()

    def tick(self):
        self.play.configure(text="暂停")
        self.index = (self.index + 1) % len(self.steps)
        self.draw()
        self.timer = self.win.after(2400 if self.index in (0, 5, 6) else 1650, self.tick)

    def draw(self):
        c, i = self.canvas, self.index
        c.delete("all")
        c.create_text(16, 17, anchor="w", text=f"示意画面    {i+1} / 7", fill="#a9e9ee")
        c.create_rectangle(39, 36, 480, 201, fill="#986c4a", outline="#d4a77d", width=3)
        for y in range(56, 201, 22):
            c.create_line(41, y, 478, y, fill="#896042")
        c.create_text(103, 54, text="空工作台", fill="white")
        pts = self.corners
        c.create_polygon(pts, fill="#889bac", outline="#263848", width=2)
        c.create_line(97, 144, 419, 82, fill="#dde7ef", width=5)
        c.create_text(260, 126, text="固定横杆", angle=11, fill="#102437")
        if i >= 5:
            c.create_polygon(pts, fill="#ff9518", stipple="gray50", outline="#ff9518", width=3)
        elif i >= 2:
            c.create_line(pts[:i], fill="#ffeb60", width=3)
        for k, (x, y) in enumerate(pts[:i], 1):
            c.create_oval(x-5, y-5, x+5, y+5, fill="#ffeb60", outline="#182b36")
            dx = -15 if k in (1, 4) else 15
            c.create_text(x+dx, y, text=str(k), fill="white", font=("Arial", 13, "bold"))
        for j, (x, label) in enumerate(((140, "完成这个区域"), (380, "学习并保存")), 5):
            c.create_rectangle(x-97, 211, x+97, 245, fill="#08786e" if i == j else "#314658", outline="")
            c.create_text(x, 228, text=label, fill="white")
        if i:
            x, y = pts[i-1] if i <= 4 else (213 if i == 5 else 452, 226)
            c.create_oval(x-11, y-11, x+11, y+11, outline="white", width=2)
            c.create_polygon(x,y,x+5,y+20,x+10,y+14,x+18,y+14, fill="white", outline="#102437")
        self.caption.configure(text=self.steps[i])
