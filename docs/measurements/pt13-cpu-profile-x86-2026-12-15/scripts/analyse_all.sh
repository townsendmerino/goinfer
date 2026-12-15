#!/bin/bash
# analyse_all.sh OUTDIR: every traced cell's phase windows. At 128, the 1.5B's generations 0-2 and 3, and the 7B's generation 0 and 1-3,
# are read apart (before and after the package's thermal limit); the 0.5B never reached it.
O=$1; A=$(dirname "$0")/analyse.py
for t in 1.5B-128-trace1 1.5B-128-trace2; do for ph in prefill decode; do python3 $A $O $t $ph 0,1,2; python3 $A $O $t $ph 3; done; done
for t in 7B-128-trace1 7B-128-trace2; do for ph in prefill decode; do python3 $A $O $t $ph 0; python3 $A $O $t $ph 1,2,3; done; done
for t in 0.5B-128-trace1 0.5B-128-trace2; do for ph in prefill decode; do python3 $A $O $t $ph all; done; done
for t in 1.5B-3900-trace1 1.5B-3900-trace2 0.5B-3900-trace1 0.5B-3900-trace2; do python3 $A $O $t decode all; done
