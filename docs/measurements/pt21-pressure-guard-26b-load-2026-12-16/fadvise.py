#!/usr/bin/env python3
"""posix_fadvise(DONTNEED) or read through each file: 'cold' drops its clean pages from the page cache, 'warm' reads it in."""
import os, sys
mode = sys.argv[1]
for path in sys.argv[2:]:
    fd = os.open(path, os.O_RDONLY)
    if mode == "cold":
        os.fsync(fd) if False else None
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    else:
        while os.read(fd, 16 << 20):
            pass
    os.close(fd)
