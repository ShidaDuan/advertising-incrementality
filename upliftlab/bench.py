"""Wall time and peak memory of a code block.

Memory is the peak resident set size (RSS) of this Python process plus its child
processes (the Spark JVM runs as a child), sampled every 0.2 s. Sampling can miss very
short spikes, so peaks are approximate.
"""

import threading
import time
from contextlib import contextmanager

import psutil


@contextmanager
def track(interval: float = 0.2):
    proc = psutil.Process()
    result = {"seconds": None, "peak_rss_gb": 0.0, "start_rss_gb": 0.0}
    stop = threading.Event()

    def rss() -> float:
        total = proc.memory_info().rss
        for child in proc.children(recursive=True):
            try:
                total += child.memory_info().rss
            except psutil.Error:
                pass
        return total / 1e9

    def sample():
        while not stop.is_set():
            result["peak_rss_gb"] = max(result["peak_rss_gb"], rss())
            stop.wait(interval)

    result["start_rss_gb"] = rss()
    thread = threading.Thread(target=sample, daemon=True)
    start = time.perf_counter()
    thread.start()
    try:
        yield result
    finally:
        stop.set()
        thread.join()
        result["seconds"] = time.perf_counter() - start
        result["peak_rss_gb"] = max(result["peak_rss_gb"], rss())
