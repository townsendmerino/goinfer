#!/usr/bin/env python3
"""PT19 memory hog (Linux): hog.py PIDFILE SECONDS BASE_MIB [EXTRA_MIB FILL_MIB_S TOUCH_MIB_S] [--slice MIB] [--readers N FILE].
Fills BASE_MIB of anonymous memory with random bytes at once, so that neither zram nor zswap can shrink it, then EXTRA_MIB
more at FILL_MIB_S, then writes to its pages in address order at TOUCH_MIB_S, so that under a limit each page comes back
from swap as another goes out. With --slice it instead rewrites a random slice of MIB once a second. With
--readers, N child processes also read random pages of FILE's first 2 GiB through a mapping, so that they wait for pages
that were just reclaimed; they die with the hog. The memory is mmap'd, not a bytearray, which would write zeros to every
page first: zero pages take swap space without any swap I/O. It asks the kernel
to kill it first (oom_score_adj 1000) and turns huge pages off for itself, so that swap moves in 4 KiB pages."""
import ctypes, mmap, os, random, signal, sys, time, zlib
PAGE, M = 4096, 1 << 20
a = sys.argv[1:]
sl = int(a[a.index("--slice") + 1]) if "--slice" in a else 0
if sl: del a[a.index("--slice"):a.index("--slice") + 2]
pidfile, secs, base = a[0], float(a[1]), int(a[2])
rd, rf = 0, ""
if "--readers" in a: i = a.index("--readers"); rd, rf = int(a[i + 1]), a[i + 2]; del a[i:i + 3]
extra, fill, touch = (int(a[3]), float(a[4]), float(a[5])) if len(a) > 3 else (0, 0.0, 0.0)
open("/proc/self/oom_score_adj", "w").write("1000")
ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)       # PR_SET_THP_DISABLE
open(pidfile, "w").write(str(os.getpid()))
t0 = time.time()
n = (base + extra) * M
b = mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)      # not backed until written
block = os.urandom(64 * M)
def write(off, end):
    while off < end:
        e = min(off + len(block), end); b[off:e] = block[:e - off]; off = e
write(0, base * M)
print(f"HOG pid={os.getpid()} filled {base} MiB in {time.time()-t0:.1f}s; a page compresses to {100*len(zlib.compress(block[:PAGE]))/PAGE:.0f}% (zlib)", flush=True)
TICK = 0.25
def paced(rate, total):                       # yields (offset, bytes) chunks at rate MiB/s until total bytes
    done, s = 0, time.time()
    while done < total and time.time() - t0 < secs:
        want = min(total, int((time.time() - s) * rate * M) // PAGE * PAGE)
        if want > done: yield done, want - done; done = want
        time.sleep(TICK)
for off, k in paced(fill, extra * M) if extra else (): write(base * M + off, base * M + off + k)
print(f"HOG at {base+extra} MiB after {time.time()-t0:.1f}s", flush=True)
def reader():
    ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)      # PR_SET_PDEATHSIG
    f = open(rf, "rb"); size = min(os.fstat(f.fileno()).st_size, 2048 * M)
    m = mmap.mmap(f.fileno(), size, prot=mmap.PROT_READ); m.madvise(mmap.MADV_RANDOM)
    while time.time() - t0 < secs:
        for _ in range(256): m[random.randrange(size)]
    os._exit(0)
for _ in range(rd):
    if os.fork() == 0: reader()
if rd: print(f"HOG started {rd} readers at {time.time()-t0:.1f}s", flush=True)
k = 0
if sl:
    while time.time() - t0 < secs:
        s = time.time(); off = random.randrange(0, max(1, n - sl * M)) // PAGE * PAGE; end = min(off + sl * M, n)
        k = (k + 1) % 251; b[off:end:PAGE] = bytes([k + 2]) * len(range(off, end, PAGE))
        time.sleep(max(0.0, 1.0 - (time.time() - s)))
elif touch:
    for off, c in paced(touch, 1 << 62):
        for p in range(off, off + c, PAGE): b[p % n] = (b[p % n] + 1) % 256
while time.time() - t0 < secs: time.sleep(TICK)
print(f"HOG exit after {time.time()-t0:.0f}s", flush=True)
