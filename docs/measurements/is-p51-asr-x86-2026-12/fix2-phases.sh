# The light encoder steps on 1 (before), 4, 8 and all cores; small at 32 and 12 threads, turbo at 32; 3 clips a cell, palindromes; about 13 min
W=$HOME/goinfer-work/is-p51; out=$W/cap; mkdir -p $out; C=$HOME/goinfer-bench/librispeech-dummy
trap '"$HOME/bin/immich-resume"' EXIT; pgrep -x immich-go && exit 75
"$HOME/bin/immich-pause"; export CUDA_VISIBLE_DEVICES=
cd $HOME/mycode/goinfer/.claude/worktrees/is-p51-wt/internal/runtime/whisper
cell() { for _ in $(seq 60); do l=$(cut -d' ' -f1 /proc/loadavg); awk "BEGIN{exit !($l<=8)}" && break; sleep 5; done
  i=$((i+1)); b=why-cap; [ $3 = before ] && b=why-before
  echo "cell $1 P$2 $i $3 $(date +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  env GOMAXPROCS=$2 P51_CAP=${3#cap} P51_DIR=$HOME/models/$1 "P51_CLIPS=$C/1272-128104-0000.wav $C/1272-128104-0002.wav $C/1272-128104-0003.wav" P51_OUT=$out/$1-$2-$i-$3.jsonl $W/$b.test -test.run '^TestP51Profile$' -test.timeout 5m > $out/$1-$2-$i-$3.log 2>&1 || echo "  FAILED"; }
i=0; for a in before cap4 cap8 cap0 cap0 cap8 cap4 before before cap4 cap8 cap0 cap0 cap8 cap4 before; do cell whisper-small 32 $a; done
i=0; for a in before cap8 cap0 cap0 cap8 before; do cell whisper-small 12 $a; done
i=0; for a in cap4 cap8 cap0 cap0 cap8 cap4; do cell whisper-large-v3-turbo 32 $a; done
echo ALLDONE
