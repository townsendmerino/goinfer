#!/bin/bash
# PF10 in-process runs; under the exclusive timing lock.
cd ~/goinfer-work/pf10-wt/backend/metal || exit 1
export TMPDIR=~/goinfer-work/tmp GOINFER_TEST_MEMLIMIT=off
B=~/goinfer-work/pf10/metal-pf10.test; R=~/goinfer-work/pf10/raw; M=~/models
go() { n=$1; shift; echo "== $n start $(date)"; env "$@" $B -test.run '^TestPF10$' -test.v -test.timeout 20m 2>&1 | tee $R/$n.log; echo "== $n end $(date)"; }
go phi3 PF10_GGUF=$M/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf PF10_QUANT=q4k PF10_ARMS=base,steel96,both,skip PF10_K=512,1024,2048,3900 PF10_PAIRS=2
go qwen05 PF10_GGUF=$M/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf PF10_QUANT=int4 PF10_ARMS=base,old,skip PF10_K=512,1024,2048,3900 PF10_PAIRS=2
go qwen15 PF10_GGUF=$M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf PF10_QUANT=int4 PF10_ARMS=base,old,skip PF10_K=512,1024,2048,3900 PF10_PAIRS=2
