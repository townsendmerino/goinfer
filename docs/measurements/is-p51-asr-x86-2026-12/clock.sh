# 15 s a cell: where the slow norm's time goes, at 4, 32, 16 and 32 threads
W=$HOME/goinfer-work/is-p51; out=$W/freq2; mkdir -p $out; C=$HOME/goinfer-bench/librispeech-dummy
trap '"$HOME/bin/immich-resume"' EXIT; pgrep -x immich-go && exit 75
"$HOME/bin/immich-pause"
cd $HOME/mycode/goinfer/.claude/worktrees/is-p51-wt/internal/runtime/whisper
for p in 4 32 16 32; do
  for _ in $(seq 60); do l=$(cut -d' ' -f1 /proc/loadavg); awk "BEGIN{exit !($l<=8)}" && break; sleep 5; done
  i=$((i+1)); echo "cell P$p $(date '+%T') load $(cat /proc/loadavg)"
  env CUDA_VISIBLE_DEVICES= GOMAXPROCS=$p P51_DIR=$HOME/models/whisper-small "P51_CLIPS=$C/1272-128104-0000.wav $C/1272-128104-0002.wav $C/1272-128104-0003.wav" P51_OUT=$out/w$i-$p.jsonl $W/whisper-ru.test -test.run '^TestP51Profile$' > $out/w$i-$p.log 2>&1
done; echo ALLDONE
