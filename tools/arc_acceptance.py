"""BR-SOP local CPU / Intel GPU comparison. Only aggregate data leaves runs/."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import openvino as ov

ROOT=Path(__file__).resolve().parents[1]
HOME=ROOT/'runs'/'field'
SOURCE=HOME/'20261216-103822-190468-production'


def preflight():
    import tkinter
    import imageio_ffmpeg
    from field_vision import COUNT
    if COUNT!=11: raise ValueError('需要本机 11 点标定')
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-version'],stdout=subprocess.DEVNULL,check=True)
    manifest=json.loads((HOME/'transfer-hashes.json').read_text())
    for name,digest in manifest.items():
        path=(ROOT/name).resolve()
        if not path.is_relative_to(ROOT):raise ValueError('非法清单路径')
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('文件核对失败 '+name)
    if shutil.disk_usage(ROOT).free<5*1024**3:raise ValueError('请预留 5 GB 空间')
    core=ov.Core()
    return {d:core.get_property(d,'FULL_DEVICE_NAME') for d in core.available_devices}


def collect(folder):
    metrics=json.loads((folder/'benchmark.json').read_text())
    summaries=[json.loads(p.read_text(encoding='utf8')) for p in sorted(folder.glob('piece-*/summary.json'))]
    events=[(s['number'],r['side'],r['state'],r['joint']) for s in summaries for r in s['events']]
    if metrics['frames']!=13010 or not summaries or metrics['actions']!=len(events):
        raise ValueError('回放不完整，禁止作为结果发布')
    def dist(k):
        a=sorted(metrics[k])
        if not a:return None
        return dict(median=round(statistics.median(a),2),p95=round(a[int((len(a)-1)*.95)],2))
    return dict(elapsed_s=round(metrics['elapsed_s'],2),frames=metrics['frames'],
                write_call_ms=round(metrics['write_call_ms'],4),
                judge_to_tile_ms=dist('judge_to_tile_ms'),frame_to_tile_ms=dist('frame_to_tile_ms'),
                confirmed=[len(s['checked']) for s in summaries],
                actions={state:sum(r[2]==state for r in events) for state in ('hit','repeat','unknown','other')},
                archive_issues=sum(len(s['issues']) for s in summaries),
                event_digest=hashlib.sha256(json.dumps(events).encode()).hexdigest())


def main():
    os.chdir(ROOT)
    parser=argparse.ArgumentParser()
    parser.add_argument('--gpu',help='OpenVINO GPU ID, e.g. GPU.0. Omit for preflight only.')
    args=parser.parse_args()
    devices=preflight()
    print(devices,flush=True)
    if not args.gpu:return
    if args.gpu not in devices or not args.gpu.startswith('GPU'):raise ValueError('请指定实际列出的 Intel GPU')
    if subprocess.check_output(['git','status','--porcelain','--','tools','yolox_rtsp.py','yolox_bench.py']).strip():
        raise ValueError('请在干净的代码版本上验收')
    now=datetime.now()
    result=dict(date=now.date().isoformat(),commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                python=platform.python_version(),openvino=ov.__version__,devices=devices,results={})
    subprocess.run([sys.executable,'-m','unittest','discover','-s','tools','-p','test_field*.py'],check=True)
    for device in ('CPU',args.gpu):
        print('Running',device,flush=True)
        proc=subprocess.run([sys.executable,'tools/benchmark_station.py',str(SOURCE)],
                            env=dict(os.environ,BRSOP_DEVICE=device,PYTHONUTF8='1'),
                            stdout=subprocess.PIPE,encoding='utf8',check=True)
        folder=Path(proc.stdout.strip().splitlines()[-1])
        result['results'][device]=collect(folder)
        print(device,result['results'][device],flush=True)
    cpu,gpu=result['results'].values()
    result['same_events']=cpu['event_digest']==gpu['event_digest'] and cpu['confirmed']==gpu['confirmed']
    out=ROOT/'docs'/'benchmarks'/now.strftime('station-%Y%m%d-%H%M%S.json')
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(out.relative_to(ROOT))


if __name__=='__main__':main()
