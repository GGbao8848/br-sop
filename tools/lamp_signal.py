"""Secondary evidence for a small, bright red LED in an already stable tool box."""
import cv2 as cv
import numpy as np


def demo_light(image, box):
    """Demo only: a compact red highlight, even when clipped by compression."""
    x,y,u,v=np.rint(box).astype(int)
    h,w=v-y,u-x
    if h<100 or w<12 or w>h:return False
    roi=image[max(0,y+int(.32*h)):y+int(.78*h),max(0,x+int(.22*w)):x+int(.78*w)]
    if not roi.size:return False
    b,g,r=cv.split(roi)
    red=cv.subtract(r,cv.max(b,g))
    n,labels,stats,_=cv.connectedComponentsWithStats(((red>38)&(r>135)).astype(np.uint8))
    for k in range(1,n):
        _,_,dx,dy,area=stats[k]
        if 3<=area<=max(40,.002*h*h) and max(dx,dy)<=.11*h:
            if np.any((labels==k)&(r>=204)&(red>=50)):return True
    return False


def _spots(image, box):
    x, y, u, v = np.rint(box).astype(int)
    w, h = u-x, v-y
    if h < 100 or w < 12 or w > h or x < 0 or y < 0 or u > image.shape[1] or v > image.shape[0]:
        return []
    # Use a fixed box across the pulse. Following a moving red object would
    # make it look stationary. Exclude the sides of the grip and the display.
    roi = image[y+int(.36*h):y+int(.80*h), x:u]
    b, g, r = cv.split(roi)
    contrast = cv.subtract(r, cv.max(b, g))
    mask = ((contrast > 50) & (r > 140)).astype(np.uint8)
    n, labels, stats, centers = cv.connectedComponentsWithStats(mask)
    minimum = max(5, round(.00015*h*h))
    spots = []
    for k in range(1, n):
        left, top, width, height, area = stats[k]
        cx, cy = centers[k]
        if not (.29*w <= cx <= .71*w and .02*h <= cy <= .37*h):
            continue
        if not minimum <= area <= 10*minimum or max(width, height) > .09*h:
            continue
        if min(width, height) < 2 or area < .32*width*height:
            continue
        pixels = labels == k
        if r[pixels].max() >= 225 and contrast[pixels].max() >= 65:
            spots.append((cx, cy, int(area)))
    return spots


def pulse(rows, center, box):
    """Require a unique stationary cluster and dark samples on both sides."""
    seq = [row for row in rows if abs(row[0]-center) <= .81]
    if not seq or seq[0][0] > center-.68 or seq[-1][0] < center+.68:
        return None
    for a, b in zip(seq, seq[1:]):
        if not 0 < b[0]-a[0] <= .075 or not 0 < b[1]-a[1] <= 75 or a[1] <= 0:
            return None
    spots = [_spots(row[2], box) for row in seq]
    middle = min(range(len(seq)), key=lambda i: abs(seq[i][0]-center))
    central = spots[middle-4:middle+5]
    if len(central) != 9 or any(len(s) > 1 for s in central):
        return None
    samples = [s[0] for s in central if s]
    if len(samples) < 5:
        return None
    xy = np.asarray(samples)[:, :2]
    anchor = np.median(xy, axis=0)
    radius = max(3., (box[3]-box[1])*.02)
    if np.linalg.norm(xy-anchor, axis=1).max() > radius:
        return None
    # A missing spot in one frame can be a compression artifact.
    on = [any(np.linalg.norm(anchor-s[:2]) <= radius*2 for s in ss) for ss in spots]
    def dark_run(values):
        return any(not any(values[i:i+3]) for i in range(len(values)-2))
    if not dark_run(on[:middle-4]) or not dark_run(on[middle+5:]):
        return None
    if not any(all(on[i:i+3]) for i in range(middle-4,middle+3)):
        return None
    return {"stable_frames": len(samples), "median_area": float(np.median([s[2] for s in samples]))}
