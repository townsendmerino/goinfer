#!/usr/bin/env bash
# Rebuild this box's hand-built .giw bundles at v18 (Francis, 2026-11-28, "Rebuild, replace v17"): cmd/prequant at the release
# candidate 7bc339c77, each from the source and flags its v17 header names (streamed, int8 embedding, canonical layout), built to
# <name>.v18-new.giw, compared byte for byte with the v17 file, then renamed over it (marker too). Plus the one missing v18 sidecar the
# CUDA heavy tier names (mellum2.1-thinking.int4.e4h.cuda.v18.giw, a new file). Holds the timing lock shared (a loader, not a timed run).
set -uo pipefail
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH GOTOOLCHAIN=go1.27.4 TMPDIR=$HOME/goinfer-work/relgate-v026/tmp
D=$HOME/goinfer-logs/relgate-2026-11-28/giw-v18; WT=$HOME/goinfer-bench/relgate-v026/wt; M=$HOME/models
ts() { date '+%F %T %Z'; }
cd $WT && [ "$(git rev-parse HEAD)" = 7bc339c77a652dfc06ff2fd0283544413209f7cc ] || { echo FATAL rev; exit 2; }
GOWORK=off go build -o $D/prequant ./cmd/prequant || { echo FATAL build; exit 2; }
echo "prequant built at $(git rev-parse --short=9 HEAD) with $(go version) $(ts)"
bad=0
one() { # $1 old giw (under $M)  $2 source  $3 quant
  local old=$M/$1 src=$2 q=$3 new=${M}/${1%.giw}.v18-new.giw
  local need=$(( $(stat -c %s "$old") / 1073741824 + 6 )) free=$(df --output=avail -BG $M | tail -1 | tr -dc 0-9)
  echo "== $1 from $src quant=$q: start $(ts) (need ${need}G, free ${free}G)"
  [ "$free" -gt "$need" ] || { echo "SKIP $1: not enough disk"; bad=1; return; }
  rm -f "$new" "$new.verified"
  /usr/bin/time -v $D/prequant -o "$new" -quant "$q" -target canonical "$src" > $D/${1//\//_}.prequant.log 2>&1
  local rc=$?; tail -3 $D/${1//\//_}.prequant.log; grep -E 'Maximum resident|Elapsed' $D/${1//\//_}.prequant.log
  [ $rc = 0 ] || { echo "FAIL $1: prequant rc=$rc"; rm -f "$new" "$new.verified"; bad=1; return; }
  python3 $D/cmpgiw.py "$old" "$new" | tee $D/${1//\//_}.cmp.txt
  mv -f "$new" "$old" && { if [ -e "$new.verified" ]; then mv -f "$new.verified" "$old.verified"; else rm -f "$old.verified"; fi; }
  echo "   replaced $old $(ts); header: $(python3 $HOME/goinfer-work/relgate-v026/giwhdr.py "$old" | tail -1)"
}
one glm-air/GLM-4.5-Air-Q2_K.int4.giw $M/glm-air/GLM-4.5-Air-Q2_K.gguf int4
one qwen3.6-35b-a3b-int4.giw $M/qwen3.6-35b-a3b-Q8_0.gguf int4
one gemma4-26b-int4.giw $M/gemma-4-26b-a4b-it int4
one qwen15-w4a8-int4.giw $M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf int4
one qwen15-w4a8-int8.giw $M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf int8int8
# the missing sidecar: a new file, named as decoder.SidecarPath names it (int4, embed int4, cuda target)
S=$M/mellum2.1-thinking.int4.e4h.cuda.v18.giw
echo "== $(basename $S) from $M/mellum2.1-thinking: start $(ts)"
if [ -e $S ]; then echo "exists; left alone"; else
  /usr/bin/time -v $D/prequant -o $S -quant int4 -embed-int4 -target cuda $M/mellum2.1-thinking > $D/mellum-sidecar.prequant.log 2>&1 || { echo "FAIL mellum sidecar"; rm -f $S; bad=1; }
  tail -2 $D/mellum-sidecar.prequant.log; grep -E 'Maximum resident|Elapsed' $D/mellum-sidecar.prequant.log
  python3 $HOME/goinfer-work/relgate-v026/giwhdr.py $S | tail -1; python3 $HOME/goinfer-work/relgate-v026/giwhdr.py $M/mellum2.1-thinking.int4.e4h.cuda.v17.giw | tail -1
fi
echo "ALL DONE $(ts) bad=$bad"; exit $bad
