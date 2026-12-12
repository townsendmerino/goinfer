#!/bin/bash
# Night form of the same six cells: the fit check first (exit 75 = refused, the runner retries), then the same window.sh.
export R=/Users/francistownsend-merino/goinfer-work/release-v0.27.0/pretag/phi3-mac-decode-after-long-prompt TMPDIR=/Users/francistownsend-merino/goinfer-work/release-v0.27.0/tmp-mac PATH=/usr/local/go/bin:$HOME/go/bin:/usr/local/bin:$PATH GOTOOLCHAIN=go1.27.5
rec=$($R/harness/hostmem -reclaimable -mb)
[ "$rec" -ge 10150 ] || { echo "fit: reclaimable $rec MiB is under 10150 (the load's fit need 7.91 GiB + 2 GiB)"; exit 75; }
mkdir -p $R/logs; exec bash $R/harness/window.sh 2>&1 | tee $R/logs/window-night.log
