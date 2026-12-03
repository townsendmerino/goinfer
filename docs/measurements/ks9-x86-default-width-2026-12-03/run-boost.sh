#!/bin/bash
# KS9 amendment 9, one half ($1 = off | on). Francis sets the boost switch by hand; this script only READS it and refuses if it is not what $1 says.
# Caller holds the exclusive lock.
set -u
K=$HOME/goinfer-bench/ks
eval "$(awk '/^quiet\(\)/,/^}/' $K/ks9/run-sweep-probe.sh)"; eval "$(awk '/^cell\(\)/,/^}/' $K/ks9/run-sweep-probe.sh)"
D=$K/ks9/boost-$1; mkdir -p $D
state() { echo "STATE $(date -Iseconds) boost=$(cat /sys/devices/system/cpu/cpufreq/boost) profile=$(powerprofilesctl get) governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) min=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq) max=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq) epp=$(sort /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference | uniq -c | tr -s ' ')"; }
want=1; [ "$1" = off ] && want=0
state; [ "$(cat /sys/devices/system/cpu/cpufreq/boost)" = $want ] || { echo "REFUSED: boost is not $want"; exit 3; }
for i in 01 02 03 04 05 06 07 08 09 10; do cd $K/aikit-ks9-probe/linalg
  cell b$i-small32 timeout 12 env GOMAXPROCS=32 taskset -c 0-31 $K/ks9/probe.test -test.run '^$' -test.bench 'BenchmarkKS9SharedTile/^small$/^W32$' -test.benchtime 2s; done
for i in 11 12; do cd $K/ks5b-wt/decoder
  cell b$i-prefill32 env GOINFER_HEAVY_TESTS=1 GOINFER_DECODE_TIMING=1 KS0_MODELS=1.5B KS0_K=512 KS0_WIDTH=32 $K/ks5b/decoder.test -test.v -test.run 'TestKS0_prefill$' -test.timeout 10m; done
state; echo "BOOST-$1 END"
