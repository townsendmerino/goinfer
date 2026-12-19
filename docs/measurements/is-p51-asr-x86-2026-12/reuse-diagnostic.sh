W=$HOME/goinfer-work/is-p51; trap '"$HOME/bin/immich-resume"' EXIT; pgrep -x immich-go && exit 75; "$HOME/bin/immich-pause"
for P in 32 12; do for a in main heads reuse reuse heads main; do echo "== small P$P $a load $(cut -d' ' -f1 /proc/loadavg)"
 P51_MODEL=whisper-small GOMAXPROCS=$P timeout 300 perf stat -e cycles:u,instructions:u,cache-misses:u,page-faults,context-switches,task-clock $W/time-$a.test -test.run '^TestP51Time$' 2>&1 | grep -E 'gcs|cycles|instr|misses|faults|switches|clock|FAIL'; sleep 20; done; done; echo DIAGDONE
