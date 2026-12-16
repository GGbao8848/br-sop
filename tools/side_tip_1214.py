"""Prototype: localize an upright probe within a side-view tool box at 1920x1080."""
from local_1214 import load_local
from pathlib import Path
import csv
import sys
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/sop_tool_side_1214"
RUN = ROOT / "runs/side1214_v1"
CAL = ROOT / "datasets/sop_1214/calibration"
# Manually located endpoints in V15 TRAIN frames at 1920x1080. No test templates.
TRAIN_TIPS = load_local("TRAIN_TIPS")

def edges(image):
    g = cv.GaussianBlur(image,(3,3),0)
    return cv.convertScaleAbs(cv.magnitude(cv.Sobel(g,cv.CV_32F,1,0),cv.Sobel(g,cv.CV_32F,0,1)))

def templates():
    bank = []
    for f,x,y in TRAIN_TIPS:
        path = DATA/"images/train"/f"d1214_v15_f{f:05d}.jpg"
        gray = cv.imread(str(path),cv.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(path)
        patch = gray[y-38:y+4,x-17:x+17]
        for deg in (-10,0,10):
            rot = cv.getRotationMatrix2D((17,38),deg,1)
            tile = cv.warpAffine(patch,rot,(34,42),borderMode=cv.BORDER_REPLICATE)
            bank.append((f,edges(tile)[3:41,5:-5].copy()))
    return bank

def locate(gray, box, bank):
    """Accepts grayscale 1080p and xyxy. Returns a candidate only, never a contact event."""
    if gray.shape != (1080,1920):
        raise ValueError("Expected full 1920x1080")
    x,y,u,v = box
    if v-y < 2*(u-x) or v-y < 115:
        return None
    cx,cy = round((x+u)/2),round(v)
    left,top = max(0,cx-60),max(0,cy-88)
    roi = gray[top:cy+54,left:cx+60]
    if roi.shape[0]<42 or roi.shape[1]<34:
        return None
    roi = edges(roi)
    candidates = []
    for frame,template in bank:
        _,score,_,(dx,dy) = cv.minMaxLoc(cv.matchTemplate(roi,template,cv.TM_CCOEFF_NORMED))
        candidates.append((score,left+dx+12,top+dy+35,frame))
    score,x,y,f = max(candidates)
    return dict(x=x,y=y,ncc=round(score,3),template=f) if score>=.58 else None

def main():
    sys.path.insert(0,str(ROOT))
    import openvino as ov
    from yolox_rtsp import detect
    bank = templates()
    net = ov.Core().compile_model(str(ROOT/"tool_side_1214_v1.onnx"),"CPU")
    # Reference clicks on the saved 640x480 close-ups. Used only to measure errors.
    clicks = load_local("clicks")
    rows,panels = [],[]
    with (CAL/"cases.csv").open(encoding="utf-8-sig") as stream:
        cases = list(csv.DictReader(stream))
    for c in cases:
        point = c["point"]
        frame = int(c["side_frame0"])
        path = CAL.parent/"_candidates/side/images/test"/f"d1214_v14_f{frame:05d}.jpg"
        img = cv.imread(str(path))
        boxes, scores, _, _ = detect(net,net.output(0),img,640,.50,.45)
        box = boxes[scores.argmax()]
        tip = locate(cv.cvtColor(img,cv.COLOR_BGR2GRAY),box,bank)
        ref = (np.array([int(c["side_led_x"])-320,int(c["side_led_y"])-180])+clicks[point])/2
        bottom = np.array([(box[0]+box[2])/2,box[3]])
        row = dict(case=point,frame=frame,ref_x=ref[0],ref_y=ref[1],
                   bottom_error_px=round(float(np.linalg.norm(bottom-ref)),2),
                   x="",y="",ncc="",template="",tip_error_px="")
        crop = cv.imread(str(CAL/"cases"/f"{point}_side.jpg"))
        if tip:
            diff = np.array([tip["x"],tip["y"]])-ref
            row.update(**tip,tip_error_px=round(float(np.linalg.norm(diff)),2))
            xy = tuple(np.int32(np.rint(np.array(clicks[point])+diff*2)))
            cv.circle(crop,xy,12,(40,255,90),2,cv.LINE_AA)
        cv.drawMarker(crop,tuple(np.int32(np.rint(np.array(clicks[point])+(bottom-ref)*2))),
                      (0,158,255),cv.MARKER_CROSS,15,2,cv.LINE_AA)
        cv.drawMarker(crop,clicks[point],(255,255,255),cv.MARKER_CROSS,7,1,cv.LINE_AA)
        cv.rectangle(crop,(0,0),(100,39),(27,30,36),-1)
        cv.putText(crop,point,(13,29),cv.FONT_HERSHEY_SIMPLEX,.84,(255,255,255),2,cv.LINE_AA)
        top = cv.imread(str(CAL/"cases"/f"{point}_top.jpg"))
        panels.append(np.hstack((crop,top)))
        rows.append(row)
        print(row)
    with (RUN/"tip_cases.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    cv.imwrite(str(RUN/"tip_cases.jpg"),np.vstack(panels))
    cv.imwrite(str(RUN/"tip_N08.jpg"),panels[1])
    cv.imwrite(str(RUN/"tip_P07.jpg"),panels[0])

if __name__ == "__main__":
    main()
