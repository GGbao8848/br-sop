"""Windows process-only resource sampler for local regression runs."""
import ctypes as ct
import json
import os
from pathlib import Path
import runpy
import statistics
import sys
import threading
import time


class Counters(ct.Structure):
    _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32)] + [
        (name, ct.c_size_t) for name in
        ("peak", "rss", "a", "b", "c", "d", "page", "page_peak", "private")]


def memory_counters():
    info = Counters()
    info.size = ct.sizeof(info)
    handle = ct.c_void_p(-1)
    if not ct.windll.psapi.GetProcessMemoryInfo(handle, ct.byref(info), info.size):
        raise ct.WinError()
    return info


def monitor(out, script):
    rss, private = [], []
    stop = threading.Event()

    def sample():
        info = memory_counters()
        rss.append(info.rss / 2**20)
        private.append(info.private / 2**20)

    def poll():
        while not stop.wait(.25):
            sample()

    start, cpu = time.perf_counter(), time.process_time()
    sample()
    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        stop.set()
        thread.join()
        sample()
        elapsed = time.perf_counter() - start
        seconds = time.process_time() - cpu
        metrics = dict(elapsed_s=elapsed, cpu_s=seconds, cpu_pct=100*seconds/elapsed/os.cpu_count(),
                       cores=os.cpu_count(), rss_peak_mib=memory_counters().peak/2**20,
                       rss_median_mib=statistics.median(rss), private_peak_mib=max(private),
                       samples=len(rss))
        print(metrics, flush=True)
        out.write_text(json.dumps(metrics, indent=2), encoding="utf8")


if __name__ == "__main__":
    output = Path(sys.argv[1])
    sys.argv = sys.argv[2:]
    monitor(output, Path(sys.argv[0]))
