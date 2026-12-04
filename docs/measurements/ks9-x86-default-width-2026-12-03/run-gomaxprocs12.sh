#!/bin/bash
# KS9 amendment 12 (amendment 10's design at the 4.0 GHz cap; settings are only read): what users get at the default width, and the width default (KS5(b)'s arms) on the new build. One process a cell.
# Arms: O goinfer 0e8305140 + aikit v1.85.0 at the default; N goinfer 9443f652d + aikit v1.86.0 at the default; W = N with linalg width 12;
# G = N with GOMAXPROCS 16. The caller holds the exclusive timing lock. $1: short | deep | phi3 | all   $2 (optional): output folder name
set -u
source $HOME/goinfer-bench/ks/ks9/run-sweep-probe.sh none   # quiet() and cell() only
source $HOME/goinfer-bench/ks/ks9/cell-noperf.sh
D=$K/ks9/${2:-users}; mkdir -p $D
export GOINFER_MEASURE_TESTS=1 GOINFER_DECODE_TIMING=1
Q='$HOME/models/qwen2.5-coder'
spec() { case $1 in 0.5B) echo "0.5B=$Q-0.5b-instruct-q4_k_m.gguf=int4";; 1.5B) echo "1.5B=$Q-1.5b-instruct-q4_k_m.gguf=int4";; phi3) echo 'phi3=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf=q4k';; esac; }
one() { # kind model arm block position depths reps
  local b=u-new e=(); case $3 in O) b=u-old;; W) e=(KS0_WIDTH=12);; G) e=(GOMAXPROCS=16);; P) e=(GOMAXPROCS=12);; esac
  cd $K/$b/decoder
  cell $1-$2-b$4p$5-$3 env "${e[@]}" KS0_MODELS="$(spec $2)" KS0_DEPTHS=$6 KS0_REPS=$7 KS0_DECODE=32 python3 $K/ks9/hwm.py $K/ks9/$b.test -test.run '^TestKS0_attribution$' -test.v -test.timeout 30m
  echo "LIMIT $1-$2-b$4p$5-$3 boost=$(cat /sys/devices/system/cpu/cpufreq/boost) max=$(sort -u /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq | tr '\n' ' ')"
  grep -E 'ttft|MEM|linalg width|--- FAIL|checkpoint' $D/$1-$2-b$4p$5-$3.out | cut -c1-150; }
block() { local kind=$1 m=$2 b=$3 d=$4 r=$5 p=0; shift 5; for a in "$@"; do p=$((p+1)); one $kind $m $a $b $p $d $r; done; }
echo "USERS $1 start $(date -Iseconds) boost=$(cat /sys/devices/system/cpu/cpufreq/boost) profile=$(powerprofilesctl get)"
case $1 in knob) for b in 1 2; do for m in 0.5B 1.5B; do block short $m $b 128,512 3 N P P N; done; done;; esac
echo "USERS $1 END $(date -Iseconds) boost=$(cat /sys/devices/system/cpu/cpufreq/boost)"
