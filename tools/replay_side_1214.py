"""Check exported model through the same detector as the web UI and replay V14 or V16."""
import argparse
import csv
import json
from pathlib import Path
import subprocess as sp
import sys
import cv2
import numpy as np
import openvino as ov

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from yolox_rtsp import detect


def infer(net, frame):
    boxes, scores, _, ms = detect(net,net.output(0),frame,640,CONF,.45)
    return boxes, scores, ms

def iou(a,b):
    x,y,r,s = a
    u,v,p,q = b
    area = max(0,min(r,p)-max(x,u))*max(0,min(s,q)-max(y,v))
    return area / ((r-x)*(s-y)+(p-u)*(q-v)-area+1e-9)

def check(net, device):
    with (DATA/'manifest.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    misses = []
    results = {}
    for split in ['val','test']:
        tp = fp = fn = 0
        latencies = []
        for row in rows:
            if row['split'] != split:
                continue
            img = cv2.imread(str(DATA/row["file"]))
            gt = json.loads(row["box"])
            boxes, scores, ms = infer(net,img)
            latencies.append(ms)
            ok = int(any(iou(b,gt)>=.5 for b in boxes))
            tp += ok
            fn += 1-ok
            fp += len(boxes)-ok
            if not ok or len(boxes)>1:
                cv2.rectangle(img,tuple(gt[:2]),tuple(gt[2:]),(240,160,20),4)
                for b in boxes.astype(int):
                    cv2.rectangle(img,tuple(b[:2]),tuple(b[2:]),(60,245,80),4)
                tile = cv2.resize(img, (480,270),interpolation=cv2.INTER_AREA)
                cv2.putText(tile,Path(row['file']).stem+"  "+str(len(boxes))+" pred",(7,256),
                            cv2.FONT_HERSHEY_SIMPLEX,.51,(255,255,255),1,cv2.LINE_AA)
                misses.append(tile)
        results[split] = dict(tp=tp,fp=fp,fn=fn,median_infer_ms=round(float(np.median(latencies)),2))
        print(device,split,results[split],flush=True)
    (RUN/f'openvino_{device}.json').write_text(json.dumps(results,indent=2))
    if misses:
        while len(misses)%4:
            misses.append(np.zeros_like(misses[0]))
        cv2.imwrite(str(RUN/f'errors_{device}.jpg'),np.vstack([np.hstack(misses[i:i+4])
                    for i in range(0,len(misses),4)]))

def render(net, source):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    w,h = 1280,720
    common = [ff, '-hide_banner','-loglevel','error','-threads','4']
    decoder = common+['-i',str(source),'-an','-vf',f'scale={w}:{h}:flags=bilinear',
                      '-pix_fmt','bgr24','-fps_mode','passthrough','-f','rawvideo','pipe:1']
    encoder = common+['-y','-f','rawvideo','-s',f'{w}x{h}','-pix_fmt','bgr24','-r','25','-i','pipe:0',
                      '-an','-vcodec','libx264','-threads','4','-preset','veryfast','-crf','19',
                      '-pix_fmt','yuv420p','-movflags','+faststart',str(RUN/f'{VID}_{VIEW}_v1.mp4')]
    count = 0
    with (RUN/f"{VID}_frames.csv").open('w',newline='') as f, sp.Popen(decoder,stdout=sp.PIPE) as reader, \
            sp.Popen(encoder,stdin=sp.PIPE) as writer:
        log = csv.writer(f)
        log.writerow(['frame','seconds','boxes','max_score','xyxy_1280x720'])
        while True:
            raw = reader.stdout.read(w*h*3)
            if not raw:
                break
            img = np.frombuffer(raw,np.uint8).reshape(h,w,3).copy()
            boxes,scores,_ = infer(net,img)
            log.writerow([count,count/25,len(boxes),round(float(max(scores,default=0)),4),
                          json.dumps(boxes.round().astype(int).tolist())])
            for b,score in zip(boxes.round().astype(int),scores):
                x,y,r,s = b
                color = (100,246,65)
                cv2.rectangle(img,(x,y),(r,s),color,2,cv2.LINE_AA)
                tx,ty = min(w-123,max(x,0)),max(26,y-5)
                cv2.rectangle(img,(tx,ty-23),(tx+120,ty+2),color,-1)
                cv2.putText(img,f'tool {score:.2f}',(tx+5,ty-4),cv2.FONT_HERSHEY_SIMPLEX,
                            .61,(25,35,28),2,cv2.LINE_AA)
            cv2.rectangle(img,(0,h-34),(490,h),(27,30,36),-1)
            cv2.putText(img,f'{VIEW.upper()} v1   |   {count/25:05.2f} s   |   conf > {CONF:.2f}   |   {len(boxes)} box',
                        (12,h-10),cv2.FONT_HERSHEY_SIMPLEX,.57,(246,246,246),1,cv2.LINE_AA)
            if count in (50,400,1200,1660,2100):
                cv2.imwrite(str(RUN/f'{VID}_{count}.jpg'),img)
            writer.stdin.write(img.tobytes())
            count += 1
            if count%500==0:
                print("replay",count,flush=True)
        writer.stdin.close()
        if writer.wait() or reader.wait() or count==0:
            raise RuntimeError("video processing failed")
    print("decoded",count,flush=True)

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument("--view",choices=("side","top"),default="side")
    p.add_argument("--device",default="CPU")
    p.add_argument("--video",type=Path)
    args = p.parse_args()
    VIEW = args.view
    VID = "V14" if VIEW == "side" else "V16"
    DATA = ROOT/f"datasets/sop_tool_{VIEW}_1214"
    RUN = ROOT/f"runs/{VIEW}1214_v1"
    MODEL = ROOT/f"tool_{VIEW}_1214_v1.onnx"
    CONF = json.loads((RUN/"summary.json").read_text())["conf"]
    cv2.setNumThreads(2)
    net = ov.Core().compile_model(str(MODEL),args.device)
    assert "images_bgr_topleft" in net.input(0).get_names()
    check(net,args.device)
    if args.video:
        render(net,args.video)
