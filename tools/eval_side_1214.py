"""From the GPU project root, validate snapshots, freeze settings, test, and export."""
import csv
import argparse
import sys
import json
import contextlib
import io
from pathlib import Path
import shutil
import cv2
import numpy as np
import torch
import onnx
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
sys.path.insert(0, str(Path('third_party/YOLOX').resolve()))
from yolox.exp import Exp
from yolox.data.data_augment import preproc
from yolox.utils import postprocess

DATA = Path("datasets/sop_tool_side_1214")
BASE = Path("runs/sop_tool_side_tiny640_e300_all241/latest_ckpt.pth")
RUN = Path("runs/side1214_v1")
SIZE = 640
cv2.setNumThreads(0)

def read(split):
    gt = COCO(str(DATA / "annotations" / (split+".json")))
    items = []
    for image_id, im in gt.imgs.items():
        ann, = gt.imgToAnns[image_id]
        img = cv2.imread(str(DATA / "images" / split / im["file_name"]))
        arr, scale = preproc(img, (SIZE, SIZE))
        items.append((im, ann, arr, scale))
    return gt, items

def overlap(a, b):
    x, y, w, h = a
    u, v, s, t = b
    inter = max(0, min(x+w, u+s)-max(x,u))*max(0, min(y+h, v+t)-max(y,v))
    return inter/(w*h+s*t-inter+1e-9)

@torch.no_grad()
def evaluate(net, pth, dataset):
    gt, items = dataset
    net.load_state_dict(torch.load(pth, map_location="cpu", weights_only=False)["model"])
    net.eval()
    result, samples = [], []
    for i in range(0, len(items), 8):
        batch = items[i:i+8]
        data = torch.from_numpy(np.stack([r[2] for r in batch])).cuda()
        pred = postprocess(net(data), 1, 0.001, 0.45, class_agnostic=True)
        for (im, ann, _, scale), det in zip(batch, pred):
            row = []
            if det is not None:
                for x1, y1, x2, y2, obj, cls, _ in det.cpu().tolist()[:100]:
                    box = [x1/scale,y1/scale,(x2-x1)/scale,(y2-y1)/scale]
                    result.append(dict(image_id=im['id'], category_id=ann['category_id'],
                                       bbox=box, score=obj*cls))
                    row.append((obj*cls, overlap(ann["bbox"], box), box))
            samples.append((im["file_name"],row))
    ap = [0.0]*3
    if result:
        with contextlib.redirect_stdout(io.StringIO()):
            ev = COCOeval(gt, gt.loadRes(result), "bbox")
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
            ap = ev.stats[:3].tolist()
    return dict(ap=ap[0], ap50=ap[1], ap75=ap[2]), samples

def score(samples, threshold, output=None):
    tp = fp = 0
    rows = []
    for name, det in samples:
        keep = [d for d in det if d[0]>threshold]
        hit = int(any(d[1]>=0.5 for d in keep))
        tp += hit
        fp += len(keep)-hit
        top = det[0] if det else (0.,0.,[])
        rows.append([name,hit,len(keep)-hit,1-hit,round(top[0],5),round(top[1],5),
                     json.dumps([round(c,1) for c in top[2]])])
    if output:
        with output.open("w",newline="") as f:
            w = csv.writer(f)
            w.writerow(["file","tp","fp","fn","best_conf","best_iou","best_xywh"])
            w.writerows(rows)
    return dict(conf=threshold, tp=tp, fp=fp, fn=len(samples)-tp, precision=tp/max(1,tp+fp),
                recall=tp/len(samples), f1=2*tp/(tp+fp+len(samples)))

def main():
    exp = Exp()
    exp.depth, exp.width, exp.num_classes = .33, .375, 1
    net = exp.get_model().eval().cuda()
    val = read('val')
    logs = {}
    for path in sorted(RUN.glob("e???.pth")):
        ap, samples = evaluate(net, path, val)
        logs[path.name] = ap
        print(path.name, ap, flush=True)
    best = max(logs, key=lambda k: logs[k]['ap'])
    path = RUN/best
    _, samples = evaluate(net, path, val)
    grid = [score(samples, t/100) for t in range(10,71,5)]
    conf = max(grid, key=lambda r: (r['f1'], -abs(r['conf']-.30)))['conf']
    print('chosen',best,conf,flush=True)
    stats = dict(selected=best, conf=conf, val_epochs=logs, val_thresholds=grid,
                 val={**logs[best],**score(samples,conf,RUN/"val_new.csv")})
    test = read("test")
    for tag, ckpt in [("old",BASE),("new",path)]:
        ap, samples = evaluate(net, ckpt, test)
        stats["test_"+tag] = {**ap,**score(samples,conf,RUN/("test_"+tag+".csv"))}
        print(tag,stats["test_"+tag],flush=True)
    (RUN/"summary.json").write_text(json.dumps(stats,indent=2))
    shutil.copyfile(path, RUN/f"tool_{args.view}_1214_v1.pth")
    net.cpu().eval()
    net.head.decode_in_inference = False
    out = RUN/f"tool_{args.view}_1214_v1.onnx"
    torch.onnx.export(net,torch.zeros(1,3,SIZE,SIZE),str(out),opset_version=13,
                      input_names=["images_bgr_topleft"],output_names=["output"],dynamo=False)
    onnx.checker.check_model(str(out))
    print("exported",out,flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--view", choices=("side", "top"), default="side")
    args = p.parse_args()
    if args.view == 'top':
        RUN = Path("runs/top1214_v1")
        DATA = Path("datasets/sop_tool_top_1214")
        BASE = Path("runs/side1214_v1/tool_side_1214_v1.pth")
    main()
