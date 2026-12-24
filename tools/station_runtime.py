"""Bounded station lanes, immutable action identities and lifecycle transitions."""
from collections import Counter, deque
from dataclasses import dataclass
from enum import Enum
import queue
import statistics
import threading
import time
from uuid import uuid4


class Phase(Enum):
    WAITING = "等待上件"
    LOADING = "到位确认"
    ACTIVE = "检测中"
    COMPLETE = "点位已齐"
    REMOVING = "离台确认"
    FROZEN = "轮次存疑"


class Lifecycle:
    """Sensor-side identity gate. Old evidence drains independently of this phase."""
    def __init__(self):
        self.phase = Phase.WAITING

    @property
    def waiting(self):
        return self.phase in (Phase.WAITING, Phase.LOADING)

    @property
    def hold(self):
        return self.phase == Phase.FROZEN

    def loading(self, stable):
        if self.waiting:
            self.phase = Phase.LOADING if stable else Phase.WAITING

    def loaded(self):
        if self.phase != Phase.LOADING:
            raise ValueError("工件未验证到位")
        self.phase = Phase.ACTIVE
        self.present_phase = Phase.ACTIVE

    def complete(self):
        if self.phase in (Phase.ACTIVE,Phase.REMOVING):
            self.present_phase = Phase.COMPLETE
            if self.phase == Phase.ACTIVE:
                self.phase = Phase.COMPLETE

    def removing(self, empty):
        if not self.waiting and not self.hold:
            self.phase = Phase.REMOVING if empty else self.present_phase

    def removed(self):
        if self.phase not in (Phase.REMOVING, Phase.FROZEN):
            raise ValueError("未验证离台")
        self.phase = Phase.WAITING

    def fault(self):
        self.phase = Phase.WAITING if self.waiting else Phase.FROZEN
        self.reset_proof()


@dataclass(frozen=True)
class Action:
    round_id: str
    event_id: str
    submitted: float

    @classmethod
    def new(cls, piece):
        return cls(piece.round_id, uuid4().hex, time.perf_counter())


class Lane(queue.Queue):
    def __init__(self, capacity):
        super().__init__(capacity)
        self.peak = 0

    def _put(self, item):
        super()._put(item)
        self.peak = max(self.peak, self._qsize())

    def stats(self):
        return dict(depth=self.qsize(), limit=self.maxsize, peak=self.peak)


class Health:
    def __init__(self):
        self.lock = threading.Lock()
        self.counts = Counter()
        self.samples = {}

    def add(self, name, start=None):
        with self.lock:
            self.counts[name] += 1
            if start is not None:
                self.samples.setdefault(name, deque(maxlen=256)).append(1000*(time.perf_counter()-start))

    def snapshot(self, lanes):
        with self.lock:
            timings = {}
            for name, values in self.samples.items():
                v = sorted(values)
                timings[name] = dict(median=round(statistics.median(v),2),
                                     p95=round(v[(95*len(v)-1)//100],2))
            return dict(counts=dict(self.counts), latency_ms=timings,
                        queues={k:q.stats() for k,q in lanes.items()})
