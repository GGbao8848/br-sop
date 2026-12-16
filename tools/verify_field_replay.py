"""Audit the two-round acceptance case against original clocks and rendered Tk tiles."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2 as cv


def require(ok, why):
    if not ok:
        raise ValueError(why)


def verify(out):
    rows = [json.loads(s) for s in (out/"timeline.jsonl").read_text(encoding="utf8").splitlines()]
    def logs(kind):
        return [r for r in rows if r["kind"] == kind]
    source = Path(logs("input")[0]["path"])
    require(len(logs("eof")) == 1, "原片未完整读完")
    require([r["number"] for r in logs("open")] == [1,2], "开轮次数或顺序异常")
    require([r["status"] for r in logs("close")] == ["离台归档","原片结束归档"], "结算原因异常")
    require(all(r["checked"] == [] for r in logs("open")), "开轮时状态非空")
    require(logs("close")[0]["ms"] < logs("open")[1]["ms"], "轮次时间重叠")
    require(len(list(out.glob("piece-*"))) == 2, "出现额外轮次目录")
    rendered = [r for r in logs("display") if not r["waiting"]]
    second = next(r for r in rendered if r["number"] == 2)
    require(not second["green"], "第二轮首屏有旧绿格")
    require(any(r["number"]==1 and r["green"] for r in rendered), "未观察到首轮绿格，无法验证清零")
    gap_count=0
    for v in ("side","top"):
        with (source/(v+"_clock.csv")).open(encoding="utf-8-sig") as f:
            clocks=[float(r["source_ms"]) for r in csv.DictReader(f)]
        require(logs("eof")[0]["frames"][v]==len(clocks), "原片与采集时钟帧数不符")
        gap_count+=sum(b-a>75 for a,b in zip(clocks,clocks[1:]))
    require(gap_count==len(logs("gap")), "缺帧未完整记录")
    results=[]
    for n in (1,2):
        d=out/f"piece-{n:04d}"
        summary=json.loads((d/"summary.json").read_text(encoding="utf8"))
        actions=[r for r in logs("action") if r["number"]==n]
        require(len(actions)==len(summary["events"])>0, "动作记录缺失")
        require(summary["checked"]==logs("close")[n-1]["checked"], "归档结果被改写")
        require(summary["needs_review"] and summary["incomplete"], "未完成轮次未标记")
        page=(d/"review.html").read_text(encoding="utf8")
        for stem in (["start","end"] if n==1 else ["start"]):
            for v in ("side","top"):
                require(cv.imread(str(d/f"{stem}-{v}.jpg")) is not None, "轮次边界截图损坏")
        paired=0
        for r,a in zip(summary["events"],actions):
            require(a["state"]==r["state"] and a["point"]==r["joint"],"明细与日志不一致")
            require(r["clip"] in page, "页面缺少片段")
            vid=cv.VideoCapture(str(d/r["clip"]),cv.CAP_FFMPEG,[cv.CAP_PROP_N_THREADS,1])
            try:
                require(vid.isOpened() and all(vid.grab() for _ in range(45)), "片段解码不完整")
            finally:
                vid.release()
            for v in ("side","top"):
                name=r.get(v+"File")
                if name:
                    require(name in page and cv.imread(str(d/name)) is not None, "截图不可读")
                else:
                    require(r["state"]=="unknown","缺少视角时出现确认")
            paired+=int(bool(r.get("sideFile") and r.get("topFile")))
        results.append(dict(number=n,events=len(actions),paired=paired,checked=summary["checked"],
                            begin=summary["begin"],end=summary["end"],status=summary["status"],
                            sha256=hashlib.sha256((d/"summary.json").read_bytes()).hexdigest()))
    return dict(source=source.name,frames=logs("eof")[0]["frames"],gaps=gap_count,
                rounds=results,second_initial_green=second["green"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    out=parser.parse_args().out
    audit=json.dumps(verify(out),ensure_ascii=False,indent=2)
    (out/"acceptance.json").write_text(audit,encoding="utf8")
    print(audit)
