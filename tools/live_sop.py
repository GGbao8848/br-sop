"""Local streaming gate. Keep raw video writers independent of review load."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
import threading
from station_runtime import Action, Health, Lane
import queue
import time
from field_review import Model, register, cv, np, VIEWS
from field_vision import associate, LABELS, COUNT, redness, movement
from field_events import Piece, write_clip, atomic
from lamp_signal import pulse, demo_light

DEMO=False

def reset_side_reference(loc, image):
    """Only seed tracking from this round's stable load, never a prior piece."""
    loc.prior=loc.keyframe=loc.round_anchor=None
    if image is None or not hasattr(loc,"wide_fit"):return
    gray=cv.cvtColor(image,cv.COLOR_BGR2GRAY)
    result=loc.wide_fit(gray)
    if result is None:return
    # wide_fit has already validated inlier count, coverage and reprojection.
    # At load we also have independent two-view stability over several frames.
    if loc.keyframe is None and loc.local_support>=10:
        mask=cv.warpPerspective(loc.mask,loc.prior,(1920,1080),flags=cv.INTER_NEAREST)
        pts=cv.goodFeaturesToTrack(gray,500,.01,10,mask=mask)
        if pts is not None and len(pts)>=60:
            loc.keyframe=(gray,pts,loc.prior.copy())
    loc.round_anchor=loc.keyframe

def align(side,top,at):
    match=_align(side,top,at,10)
    if match is None and DEMO:
        return _align(side,top,at,18)
    return match

def _align(side,top,at,limit):
    # Compare changes in the two images over the same few seconds, allowing
    # for independent decode delays. No reliable peak means no green.
    s=np.asarray(side);t=np.asarray(top)
    if min(len(s),len(t))<36:return None
    margin=.42 if limit==10 else .74
    stop=min(at+.65,t[-1,0]-margin,s[-1,0])
    start=max(stop-6,s[0,0],t[0,0]+margin)
    if stop-start<1.2 or stop<at-.7:return None
    times=np.arange(start,stop,.04)
    a=np.interp(times,s[:,0],s[:,1])
    shifts=np.arange(-limit,limit+1)*.04
    b=np.interp(times[None,:]+shifts[:,None],t[:,0],t[:,1])
    a-=a.mean();b-=b.mean(1,keepdims=True)
    if a.std()<.12:return None
    score=b@a/np.maximum(np.linalg.norm(b,axis=1)*np.linalg.norm(a),1e-6)
    k=int(score.argmax())
    if k in (0,len(score)-1) or score[k]<.40 or score[k]-score[abs(shifts-shifts[k])>.19].max()<.035:return None
    return float(shifts[k]),round(float(score[k]),3)

def window(buf,t):
    if not buf:return None
    i=min(range(len(buf)),key=lambda j:abs(buf[j][0]-t))
    if i<4 or i+4>=len(buf) or abs(buf[i][0]-t)>.05:return None
    part=buf[i-4:i+5]
    if any(b[0]-a[0]>.08 or (a[1]>0 and b[1]>0 and not 0<b[1]-a[1]<=75)
           for a,b in zip(part,part[1:])):return None
    return [row[2] for row in part]


def nearest(seq, at, tolerance=.05):
    row = min(seq, key=lambda r:abs(r[0]-at), default=None)
    return row if row is not None and abs(row[0]-at)<=tolerance else None


def table_visible(view, img):
    # Central regions of the green workbench in both fixed camera views.
    # Neither lost registration nor a moving hand alone qualifies as removal.
    # Stay inside the bench at the narrow end of the perspective view.
    # The left edge includes the floor and a mouse in the current setup.
    x,y,u,v = (750,240,1170,690) if view=="side" else (390,276,1500,678)
    small=cv.resize(img[y:v,x:u],(90,48),interpolation=cv.INTER_AREA)
    b,g,r=cv.split(small.astype(np.int16))
    green=(g>24)&(g<155)&(g-r>7)&(g-b>2)
    metal=(b>90)&(np.abs(g-r)<9)&(np.abs(g-b)<10)
    thirds=[q.mean() for q in np.hsplit(green,3)]
    if min(thirds)>.84 and metal.mean()<.035:return True
    # Side-view edge glare can wash out the right third. Only tolerate it
    # when the rest of the bench is uniformly green with no visible part.
    return bool(view=="side" and min(thirds[:2])>.94 and thirds[2]>.71
                and metal.mean()<.008 and g.std()<15 and (g-r).mean()>12)


class Changeover:
    """Only verified empty table can end a round. Loss of vision suspends voting."""
    def __init__(self):
        self.waiting=True
        self.hold=False
        self.reset_proof()

    def reset_proof(self):
        self.empty={}
        self.ready={}
        self.images={}
        self.last_sample={}

    def fault(self):
        self.reset_proof()
        self.hold=not self.waiting

    def table(self,v,at,img):
        if self.waiting or at-self.last_sample.get(v,-1e9)<.09:return
        self.last_sample[v]=at
        if not table_visible(v,img):
            self.empty.pop(v,None)
            return
        self.images[v]=img
        start,last=self.empty.get(v,(at,at))
        self.empty[v]=(start if 0<=at-last<.24 else at,at)
        if len(self.empty)!=2:return
        overlap=min(x[1] for x in self.empty.values())-max(x[0] for x in self.empty.values())
        if overlap>=.90 and abs(self.empty["side"][1]-self.empty["top"][1])<.24:
            self.waiting=True
            self.hold=False
            return "removed"

    def pose(self,v,at,img,xy):
        if not self.waiting and not self.hold:return
        if xy is None or table_visible(v,img):
            self.ready.pop(v,None)
            return
        pts=np.asarray(xy).reshape(-1,2)[:COUNT]
        if not len(pts) or not np.isfinite(pts).all():return
        start,last,anchor=self.ready.get(v,(at,at,pts))
        if at-last>2.5 or at<last or np.max(np.linalg.norm(pts-anchor,axis=1))>12:
            start,anchor=at,pts
        self.ready[v]=(start,at,anchor)
        self.images[v]=img
        if len(self.ready)==2 and all(x[1]-x[0]>=.4 for x in self.ready.values()) and abs(
                self.ready["side"][1]-self.ready["top"][1])<1.5:
            result="loaded" if self.waiting else "resumed"
            self.waiting=self.hold=False
            return result


_views=ThreadPoolExecutor(max_workers=2,thread_name_prefix="judge")

def inspect_view(model,seq):
    detections=[]
    lights=0
    for img in seq:
        b,red,_=model.predict(img)
        if len(b)!=1:return None
        if red>=10:lights+=1
        detections.append(b[0]*1.5)
    return detections,lights

def judge(models,frames,event,extra,context=(),center=0.):
    boxes={}
    points={}
    lights=0
    results={v:_views.submit(inspect_view,models[v],frames[v]) for v in VIEWS}
    for v in VIEWS:
        seq=frames[v]
        m=models[v]
        result=results[v].result()
        if result is None:
            for f in results.values():f.result()
            return "工具框不唯一或缺失"
        detections,count=result
        if v=="side":lights=count
        boxes[v]=detections
        x,y,u,w=map(float,detections[4])
        event[v+"rect"]=[x,y,u-x,w-y]
        xy,n=register(m.loc,v,seq[4])
        if xy is None:return "该动作配准不足"
        event[v+"_inliers"]=int(n)
        points[v]=xy
    key,hits,votes=associate(points["side"],points["top"],boxes["side"],boxes["top"])
    event["joint"]="|".join(LABELS[i] for i in hits)
    event["votes"]=int(max(votes))
    for v,xy in (("side",points["side"].mean(0)),("top",points["top"])):
        event[v+"marks"]=[[LABELS[i],float(xy[i,0]),float(xy[i,1]),True] for i in hits]
    if 0<lights<3:
        for img in extra:
            b,red,_=models["side"].predict(img)
            if len(b)==1 and red>=10 and np.linalg.norm(b[0]*1.5-boxes["side"][4])<30:
                lights+=1
                if lights>=3:break
    event["strong_frames"]=lights
    if lights<3:
        # Only supplement a weak lamp. Never resolve ambiguous geometry,
        # time sync, missing detections, motion or an interrupted session here.
        proof=None
        if key in LABELS[:COUNT] and event["votes"]==9:
            proof=pulse(context,center,boxes["side"][4])
        if not proof and DEMO and key in LABELS[:COUNT]:
            lit=[demo_light(img,box) for img,box in zip(frames["side"],boxes["side"])]
            if sum(lit)>=3 and any(a and b for a,b in zip(lit,lit[1:])):
                proof={"demo_only":True,"lit_frames":sum(lit)}
        if not proof:
            return "工具灯信号偏弱，需人工核对"
        event["lamp_pulse"]=proof
    if key=="other":
        event.update(geometry=key,state="other")
        return "非目标点，未计入"
    if key not in LABELS[:COUNT]:
        return "工具移动中" if max(map(movement,boxes.values()))>12 else "位置不唯一或支持不足"
    event.update(geometry=key,state="hit")
    return ""


CLIP_RADIUS = 22
FRAME_PERIOD = .04
PAIR_TOLERANCE = .031


def clip_pairs(buf, targets):
    return [[row[2] if row else None for row in
             (nearest(buf[v], targets[v]+i*FRAME_PERIOD, PAIR_TOLERANCE) for v in VIEWS)]
            for i in range(-CLIP_RADIUS, CLIP_RADIUS+1)]


class ClipWindow:
    """One immutable alignment per action. Only ingest can seal the frame set."""
    def __init__(self, center, shift):
        self.shift = shift
        self.targets = {"side": center, "top": center+(shift or 0.)}
        self.ready = threading.Event()
        self.frames = None

    def collect(self, buffers, flush=False):
        if self.ready.is_set():
            return True
        end = CLIP_RADIUS*FRAME_PERIOD + PAIR_TOLERANCE
        if not flush and any(not buffers[v] or buffers[v][-1][0] < self.targets[v]+end
                             for v in VIEWS):
            return False
        # Snapshot references only; frame selection and encoding run off the ingest thread.
        self.frames = {v: [row for row in buffers[v] if abs(row[0]-self.targets[v]) <= end+1e-6]
                       for v in VIEWS}
        self.ready.set()
        return True

    def encode(self, path):
        if not self.ready.wait(4):
            raise TimeoutError("clip tail not received")
        pairs = clip_pairs(self.frames, self.targets)
        self.frames = None
        missing = {v: sum(pair[k] is None for pair in pairs) for k,v in enumerate(VIEWS)}
        write_clip(path, pairs)
        return missing


def evidence(start, center, buf, motion, timing=None, clip=None):
    dt,cc=timing if timing is not None else align(motion["side"],motion["top"],center) or (None,None)
    targets={"side":center,"top":center+(dt or 0.)}
    rows={v:nearest(buf[v],targets[v]) for v in VIEWS}
    images={v:row[2] if row else None for v,row in rows.items()}
    event=dict(state="unknown",geometry="unknown",joint="",votes=0,
               offset_ms=None if dt is None else round(dt*1000),correlation=cc)
    for v,row in rows.items():
        event[v]=row[4] if row else None
        event[v+"_ms"]=round((row[3]-start)*1000) if row else None
    pairs=clip if clip is not None else clip_pairs(buf,targets)
    return event,images,pairs,targets


def evaluate_event(models,event,targets,buf,strong):
    center=targets["side"]
    frames={v:window(buf[v],targets[v]) for v in VIEWS}
    if event["offset_ms"] is None:
        event["reason"]="对时不足，待确认"
    elif any(x is None for x in frames.values()):
        event["reason"]="画面不连续或在录制边界，待确认"
    else:
        extra=[r[2] for r in buf["side"] if r[0] in strong and abs(r[0]-center)<.29
               and all(r[2] is not img for img in frames["side"])]
        try:event["reason"]=judge(models,frames,event,extra,buf["side"],center)
        except Exception as exc:event["reason"]="判定异常 "+type(exc).__name__


class Live:
    change_type=Changeover
    lamp_only=False
    point_order=None

    def __init__(self):
        self.lock=threading.Lock()
        self.inputs=Lane(20)
        self.tasks=Lane(48)
        self.offline_replay = False
        self.archives=Lane(12)
        self.feedback=Lane(32)
        self.health=Health()
        self.slots=threading.BoundedSemaphore(3)
        # Do not let stalled JPEG or filesystem writes take all inference permits.
        self.media=threading.BoundedSemaphore(3)
        self.encoder=ThreadPoolExecutor(max_workers=1,thread_name_prefix="clip")
        self.models=None
        self.session=self.piece=None
        self.number=0
        self.last_at=0
        self.last_packet={}
        self.wait_gaps=[]
        self.wait_issues=set()
        self.warning=""
        self.gap_count=0
        self.change=self.change_type()
        self.clear(time.monotonic())
        threading.Thread(target=self.ingest,daemon=True).start()
        threading.Thread(target=self.archive_worker,daemon=True).start()
        threading.Thread(target=self.worker,daemon=True).start()

    @property
    def checked(self):
        return self.piece.checked if self.piece else frozenset()

    def metrics(self):
        return self.health.snapshot({k:getattr(self,k) for k in ("inputs","tasks","archives","feedback")})

    def enqueue_event(self,*args):
        if self.tasks.qsize()>=40:
            self.slots.release()
            self.problem("判定积压，动作无法计入，请复核原片")
            return
        self.tasks.put_nowait(("event",self.piece,*args,Action.new(self.piece)))

    def clear(self,at):
        self.origin=at
        self.gap_count=0
        self.note="等待双路确认"
        self.last_state=None
        self.buffers={v:deque(maxlen=68) for v in VIEWS}
        self.motion={v:deque(maxlen=180) for v in VIEWS}
        self.previous={v:deque(maxlen=4) for v in VIEWS}
        self.hint=None
        self.hits=[]
        self.pulse_until=0
        self.pending=deque()
        self.blocked=False

    def start(self,session):
        with self.lock:
            if self.session:raise RuntimeError("已有任务正在运行")
            session.ledger.begin_shift()
            self.health=Health()
            for lane in (self.inputs,self.tasks,self.archives,self.feedback):
                lane.peak=lane.qsize()
            self.clear(session.start)
            self.change=self.change_type()
            self.warning=""
            self.session=session
            self.piece=None
            self.number=0
            self.last_at=session.start
            self.last_packet={}
            self.offsets={}
            self.wait_gaps=[]
            self.wait_issues=set()
            self.note="等待工件放稳，俯视定位后自动开轮" if self.lamp_only else "等待工件放稳，双路配准后自动开轮"

    def finish_piece(self,reason,at,images=None):
        if self.session and self.piece:
            self.dispatch()
            self.tasks.put(("close",self.piece,reason,at,images))

    def stop(self,incomplete=False,reason="停止归档"):
        done=threading.Event()
        self.inputs.put((done,incomplete,reason))
        return done

    def observe(self,v,at,img,boxes,pose,registered_now):
        with self.lock:
            if not self.session or at<self.origin:return
            if registered_now:
                # Never block while holding the ingest lock. Keep capacity for
                # in-flight events, close and stop, even if disk writes stall.
                if self.change.waiting and self.tasks.qsize()>=36:
                    self.change.reset_proof()
                    self.warning="归档积压，暂停开轮"
                    self.health.add("admission_paused")
                    return
                action=self.change.pose(v,at,img,pose)
                if action:
                    stamp=max(at,self.last_at)
                    if action=="loaded":
                        self.number+=1
                        self.clear(stamp)
                        self.warning=""
                        try:
                            self.piece=Piece(self.session,self.number,stamp,self.point_order)
                        except Exception:
                            self.session.failed=True
                            self.warning="无法建立轮次，停止计点，请检查存储后重新开班"
                            self.health.add("storage_errors")
                            self.change.fault()
                            return
                        self.piece.gaps.extend(self.wait_gaps)
                        self.piece.issues.update(self.wait_issues)
                        self.gap_count=len(self.wait_gaps)
                        self.wait_gaps.clear()
                        self.wait_issues.clear()
                        self.tasks.put(("open",self.piece,stamp,self.change.images.copy()))
                    else:self.note="双路恢复，延续本轮"
                    self.change.reset_proof()
            # Registration runs independently. A pose-only update must not
            # overwrite a newer detector hint with an older frame.
            if v=="side" and boxes is not None and self.piece:
                self.hint=(at,boxes[0]*1.5) if len(boxes) else None

    def fault(self,v,at,text):
        with self.lock:
            if not self.session:return
            self._suspend(at)
            self.problem(text)
            self.offsets.clear()
            self.last_packet.clear()
            self.session.log("interruption",at,view=v,reason=text,number=self.number)

    def _suspend(self,at):
        self.change.fault()
        self.origin=max(self.origin,at)
        if self.piece:self.dispatch()
        self.hint=None
        self.blocked=False
        for buf in (self.motion,self.previous,self.buffers):
            for seq in buf.values():seq.clear()

    def submit(self,v,img,at,pts,index=None):
        try:self.inputs.put_nowait((v,img,at,pts,index))
        except queue.Full:self.fault(v,at,"采集队列满，需复核原片")

    def problem(self,text):
        self.warning=text
        if self.piece:
            self.health.add("warning")
            if self.tasks.qsize()<32:
                self.tasks.put_nowait(("issue",self.piece,text))
            else:
                self.piece.overloaded=True
                self.health.add("coalesced")
        else:self.wait_issues.add(text)

    def ingest(self):
        while True:
            packet=self.inputs.get()
            try:
                if len(packet)==3:
                    done,incomplete,reason=packet
                    with self.lock:
                        if incomplete:self.problem("录制中断")
                        self.finish_piece("中断归档" if incomplete else reason,self.last_at)
                        session,self.session=self.session,None
                        self.buffers={v:deque() for v in VIEWS}
                    self.tasks.put(("done",done,session))
                else:self.feed(*packet)
            except Exception:self.problem("实时分析异常，需复核原片")
            finally:self.inputs.task_done()

    def feed(self,v,img,arrival,pts,index):
        if not self.session:return
        if not self.lamp_only:
            small=cv.cvtColor(cv.resize(img,(224,126)),cv.COLOR_BGR2GRAY)
            small=small[3:100,48:146] if v=="side" else small[15:105,4:217]
        with self.lock:
            if not self.session or arrival<self.origin:return
            self.last_at=max(self.last_at,arrival)
            at=arrival
            if pts>0:
                at=pts/1000+self.offsets.setdefault(v,arrival-pts/1000)
            if v in self.last_packet:
                last,last_pts,last_at=self.last_packet[v]
                gap=pts-last_pts if pts>0 and last_pts>0 else (arrival-last)*1000
                if not 0<gap<=75 or arrival-last>.65 or at<=last_at:
                    self._suspend(arrival)
                    self.gap_count+=1
                    bounds=[v,round((last_at-self.session.start)*1000),round((at-self.session.start)*1000)]
                    issue=("侧视" if v=="side" else "俯视")+f"源时间跳变 {round(gap)} ms"
                    self.session.log("gap",arrival,view=v,number=self.piece.number if self.piece else None,bounds=bounds)
                    if self.piece:
                        if self.tasks.qsize()<32:self.tasks.put_nowait(("gap",self.piece,bounds,issue))
                        else:self.problem(issue)
                    else:
                        self.wait_gaps.append(bounds)
                        self.wait_issues.add("上件期间"+issue)
                    if gap<=0 or at<=last_at:
                        self.offsets.pop(v,None)
                        at=arrival
            self.last_packet[v]=(arrival,pts,at)
            if self.lamp_only and not self.streams_ready(arrival):
                if self.piece and len(self.last_packet)==2 and not self.change.hold:
                    self._suspend(arrival)
                    self.problem("双路失联，轮次存疑，请清空台面后重测")
                self.collect_tails(flush=True)
                self.change.reset_proof()
                self.hits.clear()
                self.pending.clear()
                return
            if self.lamp_only and v=="side":self.change.images[v]=img
            transition=self.change.table(v,at,img)
            if transition=="uncertain":
                self._suspend(arrival)
                self.problem("短暂空台，轮次存疑，请移走工件后重测")
                return
            if transition=="removed":
                self.finish_piece("离台归档",arrival,self.change.images.copy())
                self.piece=None
                self.change.reset_proof()
                self.clear(arrival)
                self.note="上一轮已离台，等待下件放稳"
                return
            if not self.piece or (self.lamp_only and self.change.hold):return
            buf=self.buffers[v]
            buf.append((at,pts,img,arrival,index))
            if self.lamp_only:
                self.collect_tails()
                if v=="side":self.read_lamp(img,at,arrival)
                elif self.pending:self.dispatch(flush=False)
                return
            prev=self.previous[v]
            if prev:self.motion[v].append((at,float(np.minimum(cv.absdiff(small,prev[0]),65).mean())))
            prev.append(small)
            if v!="side":
                # Different decoder backlogs can put top PTS well ahead of
                # side even while both cameras are delivering frames normally.
                if self.side_stalled(arrival):
                    if self.hits and at-self.hits[-1][0]>.5:self.queue_light()
                    if self.pending:self.dispatch(flush=False,clock=at)
                return
            hint=self.hint
            red=redness(img,hint[1]) if hint and -.1<=arrival-hint[0]<.65 else 0
            if DEMO and red<3 and hint and -.1<=arrival-hint[0]<.35 and demo_light(img,hint[1]):
                red=3
            if self.hits and at-self.hits[-1][0]>.28:
                self.queue_light()
            if red>=3:
                if not self.blocked:self.hits.append((at,red))
                self.last_light=at
                if len(self.hits)==3:self.pulse_until=time.monotonic()+2.5
            elif at-getattr(self,"last_light",0)>.28:
                self.blocked=False
            if self.hits and self.hits[-1][0]-self.hits[0][0]>=1.1:
                self.blocked=True
                self.queue_light()
            self.dispatch(flush=False,clock=at)

    def side_stalled(self,arrival):
        side=self.last_packet.get("side")
        return side is not None and arrival-side[0]>.35

    def center(self):
        bright=[t for t,r in self.hits if r>=10]
        times=bright if len(bright)>=3 else [t for t,r in self.hits]
        return times[len(times)//2],set(bright)

    def queue_light(self):
        if len(self.hits)>=3:self.pending.append((*self.center(),self.change.hold))
        self.hits.clear()

    def dispatch(self,flush=True,clock=None):
        if flush:self.queue_light()
        while self.pending and self.piece:
            if not flush and clock-self.pending[0][0]<1.0:break
            center,strong,suspended=self.pending.popleft()
            if self.slots.acquire(blocking=False):
                self.enqueue_event(center,strong,suspended,
                                   {k:list(a) for k,a in self.buffers.items()},
                                   {k:list(a) for k,a in self.motion.items()})
            else:self.problem("分析积压，缺少动作证据，请复核原片")

    def worker(self):
        while True:
            job=self.tasks.get()
            kind,piece,*args=job
            try:
                if kind=="event":
                    self.process(piece,*args)
                else:
                    self.archives.put(job)
                    if kind=="open" and not self.lamp_only:
                        if self.models is None:self.models={v:Model(v) for v in VIEWS}
                        loc=self.models["side"].loc
                        reset_side_reference(loc,args[-1].get("side"))
                        # Immutable frame, features and transform only. Preview
                        # and event workers never share a mutable locator.
                        piece.side_anchor=loc.keyframe
            except Exception as exc:
                if kind=="event":
                    self.slots.release()
                    self.health.add("decision_errors")
                    self.warning="判定或事务失败，未计入，请复核 · "+type(exc).__name__
                    piece.session.failed=True
                    piece.interrupt()
                    with self.lock:
                        if self.piece is piece:self.change.fault()
                    self.archives.put(("issue",piece,self.warning))
                else:self.problem("判定异常，请复核 · "+type(exc).__name__)
            finally:
                job=args=None
                self.tasks.task_done()

    def archive_worker(self):
        # Only this worker mutates the reports, even when a clip finishes after removal.
        clips=deque()
        def finish_clips(drain=False, need_slot=False):
            while clips and (drain or (need_slot and len(clips)>=3) or clips[0][-1].done()):
                owner,event,path,future=clips.popleft()
                try:
                    owner.complete_clip(event,path,future)
                    if "片段写入失败" in owner.issues:
                        self.warning="片段写入失败，请检查记录目录"
                except Exception as exc:
                    owner.session.failed=True
                    self.health.add("archive_errors")
                    self.warning="复核更新失败 · "+type(exc).__name__
        while True:
            finish_clips()
            try:job=self.archives.get(timeout=.05 if clips else None)
            except queue.Empty:continue
            try:
                kind,piece,*args=job
                if kind=="done":
                    finish_clips(drain=True)
                    session=args[0]
                    try:
                        if session:
                            atomic(session.out/"health.json",json.dumps(self.metrics(),indent=2))
                            session.finish()
                    except Exception as exc:
                        self.warning="班次写入失败，需恢复 · "+type(exc).__name__
                    finally:
                        try:
                            if session:session.ledger.end_shift()
                        finally:
                            piece.set()
                    continue
                if kind in ("open","close"):
                    at,images=args[-2:]
                    if kind=="close":
                        if getattr(piece,"overloaded",False):
                            piece.issues.add("队列积压，部分异常已合并，请复核原片")
                        piece.status=args[0]
                        piece.end=piece.session.stamp(at)
                    if images:
                        piece.out.mkdir(exist_ok=True)
                        stem="start" if kind=="open" else "end"
                        for view,img in images.items():
                            atomic(piece.out/(stem+"-"+view+".jpg"),cv.imencode(".jpg",img)[1].tobytes())
                    piece.session.log(kind,at,number=piece.number,round_id=piece.round_id,checked=sorted(piece.checked),status=piece.status)
                    piece.publish()
                elif kind=="issue":
                    piece.session.ledger.record("issue",args[0],piece.round_id)
                    piece.issues.add(args[0])
                    piece.publish()
                elif kind=="gap":
                    piece.gaps.append(args[0])
                    piece.issues.add(args[1])
                    if len(piece.gaps)<=5:piece.publish()
                elif kind=="event":
                    event,images,pairs=args
                    if isinstance(pairs,ClipWindow):
                        path=piece.screenshots(event,images)
                        piece.save(event)
                        # Only file replay can wait for a clip slot without losing camera frames.
                        finish_clips(need_slot=self.offline_replay)
                        if len(clips)>=3:
                            event["clipNote"]="编码积压，请复核原片"
                            piece.issues.add(event["clipNote"])
                            self.warning=event["clipNote"]
                            self.health.add("clip_overload")
                            piece.session.ledger.assets(event,"failed")
                            piece.publish()
                        else:
                            clips.append((piece,event,path,self.encoder.submit(pairs.encode,path)))
                    else:
                        self.persist(piece,*args)
                    images=pairs=None
            except Exception as exc:
                self.health.add("archive_errors")
                self.warning="证据处理异常，请检查记录目录 · "+type(exc).__name__
                piece.session.failed=True
                piece.issues.add(self.warning)
                try:
                    if kind=="event":
                        piece.verify_event(args[0])
                        piece.session.ledger.assets(args[0],"failed")
                    piece.publish()
                except Exception:
                    self.health.add("export_errors")
            finally:
                if job[0]=="event":self.media.release()
                job=args=None
                self.archives.task_done()

    def evaluate(self,piece,at,strong,suspended,buf,motion):
        event,images,pairs,targets=evidence(piece.session.start,at,buf,motion)
        if suspended:event["reason"]="信号恢复后未完成稳定配准，待复核"
        else:evaluate_event(self.models,event,targets,buf,strong)
        return event,images,pairs

    def process(self,piece,at,strong,suspended,buf,context,action=None):
        action=action or Action.new(piece)
        if action.round_id!=piece.round_id:
            raise ValueError("动作与轮次不匹配")
        self.health.add("queue",action.submitted)
        began=time.perf_counter()
        event,images,pairs=self.evaluate(piece,at,strong,suspended,buf,context)
        self.health.add("vision",began)
        event["time"]=piece.session.stamp(at)
        began=time.perf_counter()
        good,order_info=piece.commit(event,action.event_id)
        self.health.add("commit",began)
        key=event["geometry"]
        piece.session.log("action",at,number=piece.number,checked=sorted(good),
                          round_id=piece.round_id,event_id=action.event_id,
                          state=event["state"],point=event["joint"],reason=event["reason"],
                          strong_frames=event.get("strong_frames"),lamp_pulse=event.get("lamp_pulse"),
                          **order_info)
        with self.lock:
            if self.piece is piece and not piece.interrupted:
                if self.lamp_only and len(good)==COUNT:
                    self.change.complete()
                if piece.session.log_error:
                    self.warning="时间线写入失败，点位以数据库为准"
                self.last_state=event["state"]
                self.pulse_until=0
                self.note=("待复核 · "+event["reason"] if event["state"]=="unknown" else
                           event["reason"] or key+(" 已确认过，不重复计数" if event["state"]=="repeat" else " 红灯与俯视确认" if self.lamp_only else " 双路确认"))
                try:self.feedback.put_nowait((piece,event["state"]))
                except queue.Full:self.health.add("suppressed_feedback")
        # File input can wait without losing live frames. Reserve the slot
        # here, not only in the producer which races queued decisions.
        if self.media.acquire(blocking=self.offline_replay):
            try:
                self.archives.put(("event",piece,event,images,pairs),block=self.offline_replay)
            except queue.Full:
                self.media.release()
            else:
                self.slots.release()
                return
        # No unbounded retention of raw frames. Preserve the committed decision
        # and explicitly invalidate evidence rather than silently dropping it.
        self.health.add("media_overload")
        self.warning="留证积压，动作已记录，请复核原片"
        event["clipNote"]=self.warning
        piece.overloaded=True
        piece.session.ledger.assets(event,"failed")
        self.slots.release()

    def persist(self,piece,event,images,pairs):
        path=piece.screenshots(event,images)
        clip=self.encoder.submit(write_clip,path,pairs)
        piece.save(event)
        piece.complete_clip(event,path,clip)
        if "片段写入失败" in piece.issues:self.warning="片段写入失败，请检查记录目录"
