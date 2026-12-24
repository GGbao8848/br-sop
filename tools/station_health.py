"""Read-only station health view. The UI never holds the inference lock."""
import os
import time
import tkinter as tk

from measure_process import memory_counters


def show_health(app):
    panel = getattr(app, "health_panel", None)
    if panel and panel.winfo_exists():
        panel.lift()
        return
    panel = app.health_panel = tk.Toplevel(app.root)
    panel.title("运行监控 · 本机")
    view = tk.Label(panel, font=("Microsoft YaHei UI",11), justify="left",
                    bg="#102334", fg="white", padx=22, pady=16, anchor="nw")
    view.pack(fill="both",expand=True)
    last = time.monotonic(), time.process_time()

    def paint():
        nonlocal last
        now, cpu = time.monotonic(), time.process_time()
        load = 100*(cpu-last[1])/max(.001,now-last[0])/(os.cpu_count() or 1)
        last = now,cpu
        data = app.live.metrics()
        phase = getattr(app.live.change,"phase",None)
        lines = [f"{app.mode}    {phase.value if phase and app.live.session else ''}",
                 f"本进程 CPU   {load:.1f}%"]
        if os.name == "nt":
            mem = memory_counters()
            lines.append(f"工作集   {mem.rss/2**20:.0f} MiB    峰值   {mem.peak/2**20:.0f} MiB")
        for v, cam in list(app.cams.items()):
            age = now-cam.last if cam.last else None
            name = "俯视" if v=="top" else "侧视"
            if age is not None and not app.replay:
                lines.append(f"{name}最近到帧   {age*1000:.0f} ms 前")
            writer = getattr(cam,"writer",None)
            if writer:
                lines.append(f"{name}录像队列   {writer.pending.qsize()} / {writer.pending.maxsize}")
        lines.append("\n任务队列    当前 / 容量    ·    本班峰值")
        for k, title in (("inputs","采集"),("tasks","判定"),("archives","归档"),("feedback","提示")):
            q=data["queues"][k]
            lines.append(f"{title}    {q['depth']} / {q['limit']}    ·    {q['peak']}")
        lines.append("\n最近 256 次    中位 / P95    毫秒")
        for k, title in (("queue","排队"),("vision","视觉判定"),("commit","事务提交")):
            v=data["latency_ms"].get(k)
            lines.append(title + (f"    {v['median']} / {v['p95']}" if v else "    —"))
        lines.append(f"\n已提交   {data['counts'].get('commit',0)}    预警   {data['counts'].get('warning',0)}")
        lines.append(app.live.warning or "无当前告警")
        view.configure(text="\n".join(lines))
        panel.after(1000,paint)
    paint()
