#!/usr/bin/env python3
"""PT19 memory hog: hog.py GIB SECONDS PIDFILE.
Allocates GIB GiB of anonymous memory and fills it with random bytes, so that the compressor cannot shrink it, then writes
to every page of a random 1 GiB slice once a second, so its pages keep coming back from the compressor and from disk. Exits
by itself after SECONDS (the run script and the watchdog also kill it). Prints one line when filled and one at exit."""
import os, random, sys, time, zlib
gib, secs, pidfile = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
PAGE, G = 16384, 1 << 30
open(pidfile, "w").write(str(os.getpid()))
t0 = time.time()
n = int(gib * G) // PAGE * PAGE
b = bytearray(n)
k = 0
block = os.urandom(64 << 20)          # each page is compressed on its own, so repeating the block does not help the compressor
for off in range(0, n, len(block)):  # a block at a time, so a kill lands between chunks
    end = min(off + len(block), n)
    b[off:end] = block[:end - off]
m = n // 2 // PAGE * PAGE; p = bytes(b[m:m + PAGE])
print(f"HOG filled {gib:g} GiB in {time.time()-t0:.1f}s pid={os.getpid()}; a page compresses to {100*len(zlib.compress(p))/PAGE:.0f}% (zlib)", flush=True)
rounds = 0
while time.time() - t0 < secs:
    s = time.time()
    off = random.randrange(0, max(1, n - G)) // PAGE * PAGE
    end = min(off + G, n)
    k = (k + 1) % 251
    b[off:end:PAGE] = bytes([k + 2]) * len(range(off, end, PAGE))
    rounds += 1
    time.sleep(max(0.0, 1.0 - (time.time() - s)))
print(f"HOG exit after {time.time()-t0:.0f}s rounds={rounds}", flush=True)
