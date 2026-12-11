#!/bin/bash
# Idle baseline: vm_stat's paging counters every 15 s for 5 minutes, no cell running (the exclusive lock is free and nothing of this run is alive).
H=$(cd "$(dirname "$0")" && pwd); out=$H/../logs/idle-baseline.tsv
printf 'time\tloadavg1\treclaimable_mib\tswap_used_mib\tpageouts\tswapins\tswapouts\tcompressions\tdecompressions\tclaude_app_processes\n' > "$out"
for i in $(seq 0 20); do
  s=$(vm_stat | awk '/^Pageouts/{p=$2}/^Swapins/{si=$2}/^Swapouts/{so=$2}/^Compressions/{c=$2}/^Decompressions/{d=$2}END{gsub(/\./,"",p);gsub(/\./,"",si);gsub(/\./,"",so);gsub(/\./,"",c);gsub(/\./,"",d);print p"\t"si"\t"so"\t"c"\t"d}')
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date +%T)" "$(sysctl -n vm.loadavg | awk '{print $2}')" "$("$H/hostmem" -reclaimable -mb)" "$(sysctl -n vm.swapusage | sed -E 's/.*used = ([0-9.]+)M.*/\1/')" "$s" "$(ps -Ao comm | grep -c '^/Applications/Claude.app/')" >> "$out"
  [ $i -lt 20 ] && sleep 15
done
