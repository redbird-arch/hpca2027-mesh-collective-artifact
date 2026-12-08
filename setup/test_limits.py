#!/usr/bin/env python3
"""Check that the experiment driver keeps within the limits of setup/limits.env.

Three checks, each through the same admission and supervision code the figures use:
  1. 3 x AE_CORES busy processes are submitted: never more than AE_CORES run at once, and only
     on the AE_CORES cores the driver is pinned to;
  2. jobs that each reserve 40 % of AE_MEM_GB are submitted: never more than two run at once;
  3. a job that allocates 2 GB under a 1 GB limit is stopped and reported as memory_limit.
Takes about one minute.
"""
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fig_experiments/common"))
import ae

BUSY = [sys.executable, "-c", "import time\nt=time.time()\nwhile time.time()-t<4: pass"]
SLEEP = [sys.executable, "-c", "import time; time.sleep(3)"]
HOG = [sys.executable, "-c", "import time\nb=bytearray(2*1024**3)\nfor i in range(0,len(b),4096): b[i]=1\ntime.sleep(20)"]
out = ae.RESULTS / "limits_test"


def submit(commands, mem_gb, admit):
    """Run the commands like ae.run does; return (statuses, peak concurrency, cpus used)."""
    live, statuses, peak, cpus = set(), [], [0], set()
    lock = threading.Lock()

    def work(index, cmd):
        with admit(mem_gb):
            with lock:
                live.add(index); peak[0] = max(peak[0], len(live))
            result = ae.supervise(cmd, out / f"job_{index}.log", mem_gb=mem_gb, timeout_s=120)
            with lock:
                live.discard(index); statuses.append(result["status"])

    def sample():
        me = os.getpid()
        while any(t.is_alive() for t in threads):
            for entry in os.listdir("/proc"):
                if entry.isdigit():
                    try:
                        fields = open(f"/proc/{entry}/stat").read().rsplit(")", 1)[1].split()
                        if int(fields[2]) != me and int(fields[3]) == int(entry) and fields[0] == "R" and open(f"/proc/{entry}/cmdline").read().startswith(sys.executable + "\0-c"):
                            cpus.add(int(fields[36]))
                    except (OSError, ValueError, IndexError):
                        pass
            time.sleep(0.1)

    threads = [threading.Thread(target=work, args=(i, c)) for i, c in enumerate(commands)]
    for t in threads:
        t.start()
    sampler = threading.Thread(target=sample); sampler.start()
    for t in threads:
        t.join()
    sampler.join()
    return statuses, peak[0], cpus


ae._pin()
ok = True
statuses, peak, cpus = submit([BUSY] * (3 * ae.CORES), 0.5, ae.Admission())
good = peak <= ae.CORES and cpus <= set(ae.CPUS) and set(statuses) == {"completed"}
ok &= good
print(f"1. cores : {3 * ae.CORES} busy jobs, at most {peak} at once (limit {ae.CORES}), ran on {len(cpus)} cores "
      f"all inside the {len(ae.CPUS)} allowed: {'ok' if good else 'FAILED'}")
share = 0.4 * ae.MEM_GB
statuses, peak, _ = submit([SLEEP] * 6, share, ae.Admission())
good = peak == 2 and set(statuses) == {"completed"}
ok &= good
print(f"2. memory: 6 jobs reserving {share:g} GB each, at most {peak} at once (limit {ae.MEM_GB:g} GB allows 2): {'ok' if good else 'FAILED'}")
result = ae.supervise(HOG, out / "hog.log", mem_gb=1.0, timeout_s=120)
good = result["status"] == "memory_limit"
ok &= good
print(f"3. memory: job allocating 2 GB under a 1 GB limit -> {result['status']} at {result['peak_rss_mib']:.0f} MiB after {result['elapsed_s']:.1f} s: {'ok' if good else 'FAILED'}")
sys.exit(0 if ok else 1)
