#!/usr/bin/env bash
# The whole CPU profile under one lock hold: goinfer (in process, phase clock) and the peers, 15 clips at each engine's default threads, 3 clips at 1, 4, 8, 16.
set -uo pipefail
W=$HOME/goinfer-work/is-p51; WT=$HOME/mycode/goinfer/.claude/worktrees/is-p51-wt; out=${1:-$W/prof}; mkdir -p "$out"
C=$HOME/goinfer-bench/librispeech-dummy
c15=$(ls $C/*.wav | head -15 | tr '\n' ' '); c3="$C/1272-128104-0000.wav $C/1272-128104-0002.wav $C/1272-128104-0003.wav"
if pgrep -x immich-go >/dev/null; then echo "immich import running"; exit 75; fi
trap '"$HOME/bin/immich-resume"' EXIT
"$HOME/bin/immich-pause"
export CUDA_VISIBLE_DEVICES=
quiet() { for _ in $(seq 60); do l=$(cut -d' ' -f1 /proc/loadavg); awk "BEGIN{exit !($l<=8)}" && break; sleep 5; done; }
state() { quiet; echo "cell $1 $(date '+%F %T %Z') load $(cut -d' ' -f1-3 /proc/loadavg) $(grep MemAvailable /proc/meminfo)"; }
goi() { # name bin test model clips procs
  state "$1"; local ev=(P51_DIR=$HOME/models/$4 "P51_CLIPS=$5" P51_OUT=$out/$1.jsonl P51_DETECT=1)
  [ "$6" != def ] && ev+=(GOMAXPROCS=$6) || ev+=(P51_PROF=$out/$1.pprof)
  (cd "$WT/$7" && env "${ev[@]}" "$W/$2" -test.run "^$3\$" -test.v -test.timeout 20m) >"$out/$1.log" 2>&1; echo "  exit $?"; }
wpeer() { state "$1"; "$W/whisper-cli-cpu" -m "$HOME/models/is-b6-peers/$2-ggml/ggml-model.bin" -t $4 -l en -nt -bs 1 -bo 2 -f $3 >"$out/$1.txt" 2>"$out/$1.log"; echo "  exit $?"; }
lpeer() { state "$1"; python3 "$W/llama.py" $3 "$out/$1.jsonl" $2; echo "  exit $?"; }
wh() { goi "$1" whisper-prof.test TestP51Profile "$2" "$3" $4 internal/runtime/whisper; }
qw() { goi "$1" decoder-prof.test TestP51Qwen qwen3-asr-0.6b "$2" $3 decoder; }
wh small-gdef whisper-small "$c15" def; wpeer small-p4 whisper-small "$c15" 4
qw qwen-gdef "$c15" def; lpeer qwen-p16 "$c15" 16
wh turbo-gdef whisper-large-v3-turbo "$c3" def; wpeer turbo-p4 whisper-large-v3-turbo "$c3" 4
for n in 16 8 4 1; do
  wh small-g$n whisper-small "$c3" $n; wpeer small3-p$n whisper-small "$c3" $n
  qw qwen-g$n "$c3" $n; lpeer qwen3-p$n "$c3" $n
done
state end; echo ALLDONE
