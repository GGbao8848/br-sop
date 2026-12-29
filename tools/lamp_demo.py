"""Demo only. Side is a pulse sensor. Only top frames determine the part and stud."""
from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import cv2 as cv

from station_runtime import Lifecycle
from lamp_spot import lamp, DEFAULT
from field_vision import COUNT, LABELS, ROOT, ov
from field_review import Model, register
from live_sop import Changeover, ClipWindow, FRAME_PERIOD, Live, evidence, table_visible, window


class TopChange(Lifecycle, Changeover):
    def __init__(self, scene=None):
        super().__init__()
        self.scene=scene
        self.reset_proof()

    def is_empty(self,img):
        if self.scene is None:
            return table_visible("top",img)
        return self.scene.empty(img)

    def table(self,v,at,img):
        if v!="top" or self.waiting or at-self.last_sample.get(v,-1e9)<.09:return
        self.last_sample[v]=at
        if not self.is_empty(img):
            self.removing(False)
            previous=self.empty.pop(v,None)
            if previous and previous[1]-previous[0]>=.24 and not self.hold:
                return "uncertain"
            return
        self.removing(True)
        self.ready.clear()
        start,last=self.empty.get(v,(at,at))
        if not 0<=at-last<.24:start=at
        self.empty[v]=(start,at)
        if at-start>=.9:
            self.images[v]=img
            self.removed()
            return "removed"

    def pose(self,v,at,img,xy):
        if v!="top" or not self.waiting or self.hold:return
        if xy is None or self.is_empty(img):
            self.loading(False)
            self.ready.clear()
            return
        pts=np.asarray(xy).reshape(-1,2)[:COUNT]
        if not COUNT or len(pts)!=COUNT or not np.isfinite(pts).all():return
        start,last,anchor=self.ready.get(v,(at,at,pts))
        if not 0<=at-last<1.6 or np.max(np.linalg.norm(pts-anchor,axis=1))>12:
            start,anchor=at,pts
        self.loading(True)
        self.ready[v]=(start,at,anchor)
        if at-start>=.4:
            self.images[v]=img
            self.loaded()
            return "loaded"


TOOL_DIR = ROOT / "models" / "tool_detection"


def detector_file(directory):
    """Do not guess from dates, mtimes, nested backups or legacy files."""
    try:
        files = sorted(p for p in directory.iterdir()
                       if p.is_file() and p.suffix.lower() == ".onnx")
    except FileNotFoundError:
        files = []
    except OSError as exc:
        raise ValueError(f"无法读取工具模型目录：{directory}") from exc
    if not files:
        raise ValueError(f"请在 {directory} 放入一个俯视工具检测模型（.onnx）")
    if len(files) > 1:
        names = "、".join(p.name for p in files)
        raise ValueError(f"{directory} 只能保留一个 .onnx，目前有：{names}")
    return files[0]


def read_detector(path):
    try:
        graph = ov.Core().read_model(str(path))
    except RuntimeError as exc:
        raise ValueError(f"无法读取 {path.name}，请检查 ONNX 是否完整") from exc
    if (len(graph.inputs) != 1 or len(graph.outputs) != 1
            or graph.input(0).partial_shape != ov.PartialShape([1, 3, 640, 640])
            or graph.output(0).partial_shape != ov.PartialShape([1, 8400, 6])
            or "images_bgr_topleft" not in graph.input(0).get_names()):
        raise ValueError(f"{path.name} 不是本站单类 YOLOX 640 俯视模型，请按仓库导出格式检查输入和输出")
    return graph


def target_order(value=None):
    """Use calibrated target IDs only, never distractors or position estimates."""
    targets = tuple(LABELS[:COUNT])
    if value is None:
        return targets
    order = tuple(code.strip().upper() for code in value.split(","))
    if len(order) != len(targets) or set(order) != set(targets):
        raise ValueError("--point-order 须且只能包含全部目标编号各一次：" + ",".join(targets))
    return order


def contact(box):
    # In the overhead perspective the working end faces the image centre.
    x,y,u,v=box
    # Perspective makes the tip of a diagonal tool sit farther inside the
    # bounding box on both axes. Blend continuously for intermediate angles.
    diagonal=np.clip(((u-x)/max(1.,v-y)-.75)/.35,0.,1.)
    inset=min(22.+8.*diagonal,.31*(u-x))
    if abs((x+u)/2-960)<70:
        px=(x+u)/2
    else:
        px=u-inset if x+u<1920 else x+inset
    return np.array([px,v-15.-13.*diagonal])


def pick(points,boxes):
    return vote(points,np.array([contact(b) for b in boxes]))


def vote(points,ends):
    if np.max(np.linalg.norm(ends-ends.mean(axis=0),axis=1))>12:return None
    # Include all exclusion points in the same vote.
    distances=np.linalg.norm(ends[:,None,:]-points[None,:,:],axis=2)
    nearest=np.argsort(distances,axis=1)
    i=int(nearest[0,0])
    if not np.all(nearest[:,0]==i) or distances[:,i].max()>38:return None
    if len(points)>1 and (np.sort(distances,axis=1)[:,1]-distances[:,i]).min()<8:return None
    return i


def resolve_vertical_pair(points, boxes, frames, index):
    """Disambiguate a truncated tool box using shaft edges and the tip rim."""
    upper, lower = LABELS.index("P08"), LABELS.index("P09")
    if index not in (None, upper) or len(points) <= max(upper, lower):
        return index
    dx, dy = np.subtract(points[lower], points[upper])
    if abs(dx) > 20 or not 52 <= dy <= 82:
        return index
    x, y = np.rint(points[lower]).astype(int)
    boxes = np.asarray(boxes, dtype=float)
    centres = (boxes[:,0] + boxes[:,2]) / 2
    bottom = boxes[:,3] - y
    widths = boxes[:,2] - boxes[:,0]
    if (np.any(abs(centres-x) > 25) or np.any(bottom < -42)
            or np.any(bottom > 15) or np.any(widths < 40)
            or np.any(widths > 95) or np.any(boxes[:,3]-boxes[:,1] < 115)):
        return index
    # In this overlap band the box alone cannot justify an upper hit.
    if np.ptp(centres) > 9 or np.ptp(bottom) > 18:
        return None
    ends = []
    for j in (1,4,7):
        frame = frames[j]
        if (frame is None or x < 21 or y < 47 or x+21 > frame.shape[1]
                or y+9 > frame.shape[0]):
            return None
        patch = cv.cvtColor(frame[y-47:y+9,x-21:x+21], cv.COLOR_BGR2GRAY)
        # The exposed stud alone also has a bright rim, but lacks the shaft.
        gx = cv.Sobel(patch, cv.CV_32F, 1, 0)[1:29,1:-1]
        cols = np.nonzero(np.abs(gx) > 85)[1]
        if len(cols) < 65:
            return None
        rim = cv.Sobel(patch, cv.CV_32F, 0, 1)[36:-1,13:29].mean(axis=1)
        if rim.max() < 100:
            return None
        ends.append([x + np.median(cols)-20, y + np.argmax(rim)-11])
    return lower if vote(points, np.asarray(ends)) == lower else None


def upright_lower_point(points, boxes):
    """A tall upright box can stop just before the lower stud of a close pair."""
    boxes = np.asarray(boxes, dtype=float)
    widths, heights = (boxes[:,2:] - boxes[:,:2]).T
    if (np.any(heights < 205) or np.any(widths < 45)
            or np.any(widths > heights*.37) or np.ptp(boxes,axis=0).max() > 10):
        return None
    # Only recover P09 below P08. Both the centre and perspective-adjusted
    # bottom edge must agree against all studs and exclusions in all frames.
    ends = np.array([contact(b) for b in boxes])
    ends[:,1] = boxes[:,3] - 4
    centre = ends.copy()
    centre[:,0] = (boxes[:,0]+boxes[:,2])/2
    lower = LABELS.index("P09")
    upper = LABELS.index("P08")
    if len(points) <= max(lower,upper) or points[lower][1] <= points[upper][1]:
        return None
    if np.max(np.linalg.norm(ends-points[lower], axis=1)) > 28:
        return None
    if vote(points,ends) == lower and vote(points,centre) == lower:
        return lower
    return None


def display_axis_point(points, boxes, frames):
    """Use the screen's long axis when the metal tip extends past the box."""
    boxes = np.asarray(boxes, dtype=float)
    x,y,u,v = map(int, boxes[1])
    if not (0 <= x < u < 260 and 0 <= y < v <= 1080
            and 105 <= u-x <= 210 and 60 <= v-y <= 145):
        return None
    # The LED can be shorter than the 7-frame pose window. Check tool
    # stability across that full interval, then measure the three lit frames.
    if np.ptp(boxes[:,2:], axis=0).max() > 18:
        return None
    # Compression and independent device clocks can shift the pulse one
    # frame. Require a consecutive triple including its centre.
    for start in (3,2,4):
        index = display_vote(points, frames[start:start+3], (x,y,u,v))
        if index is not None:return index
    return None


def display_vote(points, frames, rect):
    x,y,u,v=rect
    ends=[]
    for frame in frames:
        if frame is None:return None
        b,g,r=frame[y:v,x:u].astype(np.int16).transpose(2,0,1)
        yy,xx=np.indices(r.shape)
        red=(r>125)&(r-np.maximum(b,g)>45)&(g-b<40)&(xx>u-x-86)
        sy,sx=np.where(red)
        if not 5<=len(sx)<=90:return None
        dx,dy=xx-np.median(sx),yy-np.median(sy)
        lcd=(b>155)&(g>105)&(b-r>16)&(dx>3)&(dx*dx+dy*dy<45**2)
        contours=cv.findContours(lcd.astype(np.uint8),cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]
        if not contours:return None
        shape=max(contours,key=cv.contourArea)
        mask=cv.drawContours(np.zeros_like(b,dtype=np.uint8),[shape],0,1,-1)
        pixels=np.column_stack(np.where(mask)[::-1])
        if not 140<=len(pixels)<=850:return None
        vals,axes=np.linalg.eigh(np.cov(pixels.T))
        if vals[0]<2 or not 1.7<=vals[1]/vals[0]<=12:return None
        direction=axes[:,-1]*np.sign(axes[0,-1])
        if direction[0]<.55 or direction[1]<0:return None
        tip=pixels.mean(axis=0)+[x,y]+61*direction
        if not (u-8<=tip[0]<=u+55 and y<tip[1]<=v+30):return None
        ends.append(tip)
    ends=np.asarray(ends)
    i=vote(points,ends)
    if i is None or np.linalg.norm(ends-points[i],axis=1).max()>20:return None
    return i


def short_diagonal_point(points,boxes,frames):
    # A short, left-edge diagonal tool box can stop at the handle.
    # Require the overhead LED on all three frames and a unique endpoint.
    ends=[]
    for box,index in zip(boxes,(1,4,7)):
        x,y,u,v=map(int,box)
        if not (0<=x<u<260 and 0<=y<v<=1080 and 55<=u-x<=210 and 60<=v-y<=145):
            return None
        patch=frames[index][y:v,x:u].astype(np.int16)
        b,g,r=patch.transpose(2,0,1)
        ys,xs=np.where((r>155)&(r-np.maximum(b,g)>65))
        if not 5<=len(xs)<=90:return None
        lx,ly=np.median(xs)+x,np.median(ys)+y
        if u-x<=100 and v-y<=100:
            if not (x<lx<u and y<ly<(v+y)/2):return None
            ends.append([u+24,v])
            continue
        # A horizontal grip includes the handle but cuts off the shaft.
        # Measure direction from the red LED to the blue-white LCD. The
        # LED sits off-axis by ~10 degrees on this calibrated tool.
        yy,xx=np.indices(b.shape)
        dx,dy=xx+x-lx,yy+y-ly
        lcd=(b>175)&(g>135)&(b-r>15)&(dx>2)&(dx*dx+dy*dy<45**2)
        if not 50<=np.count_nonzero(lcd)<=1300:return None
        vx,vy=np.median(dx[lcd]),np.median(dy[lcd])
        length=np.hypot(vx,vy)
        if not (12<=length<=40 and vx>0 and 0<vy<2*vx):return None
        direction=np.array([.985*vx+.174*vy,.985*vy-.174*vx])/length
        tip=np.array([lx,ly])+89*direction
        if not (u-8<=tip[0]<=u+55 and y<tip[1]<=v+30):return None
        ends.append(tip)
    i=vote(points,np.array(ends))
    if i is None or np.max(np.linalg.norm(np.array(ends)-points[i],axis=1))>20:return None
    return i


_pose_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="top-pose")


def explain_unresolved(points, boxes):
    """Explain the failed geometric vote without relaxing its thresholds."""
    ends=np.array([contact(b) for b in boxes])
    spread=np.max(np.linalg.norm(ends-ends.mean(axis=0),axis=1))
    if spread>12:
        return f"俯视尖端估计不稳，最大偏移 {spread:.1f} px"
    distances=np.linalg.norm(ends[:,None,:]-points[None,:,:],axis=2)
    nearest=np.argmin(distances,axis=1)
    if not np.all(nearest==nearest[0]):
        return "俯视三帧最近点不一致"
    farthest=distances[:,nearest[0]].max()
    if farthest>38:
        return f"俯视尖端离最近点过远，最大距离 {farthest:.1f} px"
    return "俯视相邻点难区分，接触位置待确认"


def decide(model,frames,event,scene=None):
    # Only the centre image of this pulse can supply its geometry.
    pose = _pose_worker.submit(register, model.loc, "top", frames[4])
    boxes=[]
    try:
        for index in (1,4,7):
            b,_,_=model.predict(frames[index])
            if len(b)!=1:
                return "俯视未找到工具框" if len(b)==0 else f"俯视发现 {len(b)} 个工具框"
            boxes.append(b[0]*1.5)
    finally:
        points,n=pose.result()
    x,y,u,v=map(float,boxes[1])
    event["toprect"]=[x,y,u-x,v-y]
    if points is None:return "俯视配准不足"
    event["top_inliers"]=int(n)
    i=pick(points,boxes)
    if i is None and getattr(model.loc,"short_diagonal",False) is True:
        i=short_diagonal_point(points,boxes,frames)
        if i is not None:event["tip_source"]="overhead_led_diagonal"
        else:
            i=display_axis_point(points,boxes,frames)
            if i is not None:event["tip_source"]="overhead_display_axis"
        if i is None:
            i=upright_lower_point(points,boxes)
            if i is not None:event["tip_source"]="upright_lower_edge"
    if getattr(model.loc,"short_diagonal",False) is True and i in (None, LABELS.index("P08")):
        i=resolve_vertical_pair(points,boxes,frames,i)
        if i == LABELS.index("P09"):event["tip_source"]="overhead_shaft_rim"
    if i is None:return explain_unresolved(points,boxes)
    key=LABELS[i]
    if i<COUNT and scene is not None and scene.protected(points[i]):
        event.update(state="unknown", geometry="unknown", joint="", blocked_point=key,
                     topmarks=[[key,*map(float,points[i]),False]])
        return f"{key} 靠近固定遮挡，待复核，未计入"
    event.update(joint=key,votes=3,topmarks=[[key,*map(float,points[i]),True]])
    if i>=COUNT:
        event.update(state="other",geometry="other")
        return "非目标点，未计入"
    event.update(state="hit",geometry=key)
    return ""


class LampLive(Live):
    scene=None

    def change_type(self):
        return TopChange(self.scene)

    def configure_scene(self,scene):
        # Caller owns the ingest lock. No profile changes within a piece.
        if self.session is not None and self.piece is not None:
            raise ValueError("请先移走工件，等待本轮归档")
        self.scene=self.change.scene=scene
        self.change.reset_proof()
        for model in (getattr(self,"preview_model",None), (self.models or {}).get("top")):
            if model is not None:
                for loc in (model.loc.fast,model.loc.full):
                    loc.session_ref=None
                    loc.feature_mask=scene.masks.get(loc.width) if scene else None

    lamp_only=True

    settings=DEFAULT
    debug=False
    diagnostic=None

    def __init__(self, point_order=None):
        self.point_order = target_order(point_order)
        super().__init__()

    def prepare_models(self):
        # Snapshot one graph at startup. Preview and judge have independent
        # inference requests and private locator state, never two file choices.
        path = detector_file(TOOL_DIR)
        graph = read_detector(path)
        try:
            preview = Model("top", graph)
            self.models = {"top": Model("top", graph)}
        except RuntimeError as exc:
            raise ValueError(f"无法编译 {path.name}，请检查推理设备及模型兼容性") from exc
        self.detector_name = path.name
        self.preview_model=preview
        return preview

    def clear(self,at):
        super().clear(at)
        self.tails=[]
        self.debug_frame=None
        self.diagnostic=None
        self.last_result=""
        self.lamp_preview=None
        self.last_light=-1e9
        self.last_pos=None
        self.triggered=False

    def streams_ready(self,at):
        return all(v in self.last_packet and abs(at-self.last_packet[v][0])<.32
                   for v in ("side","top"))

    def observe(self,v,at,img,boxes,pose,registered_now):
        if v!="top" or not registered_now:return
        with self.lock:
            if not self.streams_ready(self.last_at) or self.last_at-at>1.5:return
        super().observe(v,at,img,boxes,pose,True)

    def read_lamp(self,img,at,arrival):
        if getattr(self,"arrival_only",False):return
        cfg=self.settings
        info={} if self.debug else None
        background=getattr(self.scene,"lamp_background",None)
        pos=lamp(img,cfg,info) if background is None else lamp(img,cfg,info,background)
        self.lamp_preview=(arrival,pos)
        if self.triggered:
            if pos is not None:
                self.last_light=at
            elif at-self.last_light >= cfg.gap/1000:
                self.triggered=False
            if self.triggered:
                if info is not None:
                    info.update(reason="已触发，等待熄灭", frames=cfg.frames,
                                result=self.last_result, arrival=arrival)
                    self.diagnostic=info
                    self.debug_frame=(time.monotonic(),img)
                self.dispatch(flush=False,clock=at)
                return
        if cfg.frames==2 and self.hits and not 0 < at-self.hits[-1][0] <= .06:
            # Two-frame mode must not bridge missing frames or a clock jump.
            self.hits.clear()
        if self.hits and at-self.hits[-1][0]>cfg.gap/1000:
            # Two compression dropouts at 25 fps can break one stationary
            # flash. Bridge them only for the calibrated 102 profile.
            from camera_profile import current
            profile=current()
            dt=at-self.hits[-1][0]
            if not (profile and profile.short_diagonal and cfg.gap==100 and dt<=.13
                    and pos is not None and np.linalg.norm(np.subtract(pos,self.hits[-1][1]))<cfg.jitter):
                self.queue_light()
        if pos is not None:
            # A distant reflection must not merge with the next real pulse.
            if self.last_pos is not None and np.linalg.norm(np.subtract(pos,self.last_pos))>max(32,3*cfg.jitter):
                if self.hits:self.queue_light()
                self.blocked=False
            self.last_pos=pos
            if not self.blocked:self.hits.append((at,pos))
            self.last_light=at
            if len(self.hits)==cfg.frames:self.pulse_until=time.monotonic()+1.8
        elif at-self.last_light>max(.24,cfg.gap/1000):
            self.blocked=False
        if self.hits and self.last_light-self.hits[0][0]>cfg.duration/1000:
            self.blocked=True
            self.last_result="长亮已排除"
            self.hits.clear()
        if cfg.frames==2 and len(self.hits)==2:
            if np.linalg.norm(np.subtract(self.hits[0][1],self.hits[1][1])) >= cfg.jitter:
                self.hits.pop(0)
        if cfg.rapid and len(self.hits)>=cfg.frames:
            recent=self.hits[-cfg.frames:]
            pts=np.array([p for _,p in recent])
            if (recent[-1][0]-recent[0][0] <= (cfg.frames-1)*.06
                    and np.max(np.linalg.norm(pts-np.median(pts,axis=0),axis=1)) < cfg.jitter):
                self.hits[:]=recent
                self.queue_light(early=True)
                self.triggered=True
        if info is not None:
            if self.triggered:info["reason"]="已触发，等待熄灭"
            elif self.blocked:info["reason"]="长亮已排除，等待熄灭"
            elif pos:info["reason"]="候选稳定性待判定" if len(self.hits)>=cfg.frames else "采集亮灯帧"
            info.update(frames=len(self.hits),result=self.last_result,arrival=arrival)
            self.diagnostic=info
            self.debug_frame=(time.monotonic(),img)
        self.dispatch(flush=False,clock=at)

    def queue_light(self,early=False):
        cfg=self.settings
        if self.hits:self.last_result=f"仅 {len(self.hits)} 帧，未触发"
        if len(self.hits)>=cfg.frames:
            pts=np.array([p for _,p in self.hits])
            xy=np.median(pts,axis=0)
            ix=np.flatnonzero(np.linalg.norm(pts-xy,axis=1)<cfg.jitter)
            self.last_result="位置不稳，未触发"
            if len(ix)>=max(cfg.frames,.65*len(pts)):
                self.last_result=f"已触发 {len(ix)} 帧，交俯视确认"
                t=self.hits[ix[-1] if early else ix[len(ix)//2]][0]
                self.pending.append((t,(xy.tolist(),len(ix)),self.change.hold))
        self.hits.clear()

    def _suspend(self,at):
        if self.piece:
            self.piece.interrupt()
        self.hits.clear()
        self.pending.clear()
        self.debug_frame=None
        self.diagnostic=None
        self.last_result=""
        self.lamp_preview=None
        super()._suspend(at)

    def collect_tails(self, flush=False):
        if self.tails:
            self.tails=[clip for clip in self.tails if not clip.collect(self.buffers,flush)]

    def dispatch(self,flush=True,clock=None):
        # Rapid mode can submit a stable pulse while the lamp is still on.
        if flush:self.queue_light()
        while self.pending and self.piece:
            at,strong,suspended=self.pending[0]
            buf=self.buffers
            # Independent device clocks: freeze the median arrival offset once
            # for both the decision and the later clip, never re-align on playback.
            offsets={v:float(np.median([r[3]-r[0] for r in seq]))
                     for v,seq in buf.items() if seq}
            shift=offsets["side"]-offsets["top"] if len(offsets)==2 else None
            clip=ClipWindow(at,shift)
            # Wait for the four following frames used by the continuity gate,
            # not for the 22 following frames used in the review video.
            if not flush and any(not buf[v] or buf[v][-1][0] < target+4*FRAME_PERIOD-1e-6
                                 for v,target in clip.targets.items()):
                if not buf["side"] or buf["side"][-1][0]-at < 1.:break
            self.pending.popleft()
            if not self.slots.acquire(blocking=False):
                self.problem("分析积压，缺少动作证据，请复核原片")
                continue
            if not clip.collect(buf,flush):
                self.tails.append(clip)
            # A valid 9-frame window spans at most 4 x 80 ms + 50 ms rounding per side.
            snapshot={v:[row for row in seq if abs(row[0]-clip.targets[v])<.38]
                      for v,seq in buf.items()}
            self.enqueue_event(at,strong,suspended,snapshot,clip)
        if flush:self.collect_tails(True)

    def evaluate(self,piece,at,strong,suspended,buf,clip):
        shift=clip.shift
        event,images,pairs,targets=evidence(piece.session.start,at,buf,None,(shift,None),clip)
        pos,count=strong
        event.update(lamp_pulse={"demo_only":True,"lit_frames":count},
                     sidemarks=[["LED",*pos,True]],mode="lamp-demo")
        side=window(buf["side"],at)
        top=window(buf["top"],targets["top"])
        if suspended or side is None or top is None or shift is None:
            event["reason"]="时钟或双路画面不连续"
        elif abs(event["side_ms"]-event["top_ms"])>125:
            event["reason"]="两路到帧时间差过大"
        else:
            if self.models is None:self.prepare_models()
            event["reason"]=decide(self.models["top"],top,event,self.scene)
        return event,images,pairs
