#!/usr/bin/env bash
# The timed parts of registration.md beside this file.
#
#   bash run.sh check                     pins and machine state; loads nothing
#   bash run.sh preflight <part>...       untimed: every model and engine of a part loads and answers one token
#   bash run.sh time <part>...            the timed cells, in the order given
#
# Parts, all on the CUDA machine: dense phi3 moe moe-fit long x86-clock x86. moe-fit and the fit arm of long run llama.cpp with
# --moe-cache-fit, kept beside its default arm.
# The caller holds the machine's exclusive timing lock (repotool timing-lock run, or a night job); the suite takes it when
# nobody does. Exit 2: a pin does not match. Exit 75: a gate refused before any cell. Exit 1: a part failed or holds a void.
set -uo pipefail
MODE=${1:?usage: run.sh check|preflight|time <part>...}; shift
HERE=$(cd "$(dirname "$0")" && pwd)
W=$HOME/goinfer-bench/lc-peer-2027-01 P=$HOME/goinfer-bench/peers M=$HOME/models
REV=e0e51e4d00949bc86ffe672f2ac261cce3e67357
H=$W/rev RT=$W/bin/repotool OUT=$W/results LOG=$W/logs STAMP=$(date +%Y%m%dT%H%M%S)
P05=$M/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf P15=$M/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
P7=$M/qwen2.5-7b-instruct-q4_k_m.gguf PPHI=$M/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf
mkdir -p "$OUT" "$LOG"
ts() { date '+%F %T %Z'; }
fatal() { echo "FATAL: $*"; exit 2; }
PINS="1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32  $P05
cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046  $P15
65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423  $P7
8a83c7fb9049a9b2e92266fa7ad04933bb53aa1e85136b7b30f1b8000ff2edef  $PPHI"
OLLAMA_STORE=$P/ollama-0.40.25-models   # 0.40.26 serves the 0.40.25 store: no second copy on a full disk
MOE_ENGINES=goinfer,ollama,llamacpp
SHA="sha256sum"
SCUDA=$W/bin/serve-cuda SCPU=$W/bin/serve-cpu
OLLAMA=$P/ollama-0.40.26/bin/ollama LLAMA=$P/llama.cpp-v1.3.0/build-cuda/bin/llama-server
P1G=$M/gemma3-1b-q4_k_m.gguf PM26=$M/gemma4-26b-int4.giw PM26PEER=$M/gemma4-26b-q4_k_m.gguf PM35=$M/qwen3.6-35b-a3b-q4_k_m.gguf
PROMPTS=$HOME/goinfer-bench/pt17-cuda-2026-12-13/prompts DRIVER=620.85.02
PINS="$PINS
05a265bb814e415e4bb23140238c0c8c49b830e3d1f4034989dbb6d914be67b6  $RT
c733b7631f84f48a354e945145da510947fa8c611f9e8939a3b3cad41a14c1df  $SCUDA
8828cc76392283dff5def8e21f79cd40886aa1fd4ad865fd2f45058cb18f8289  $SCPU
e9bad463f7d2416b99f744ed01e32062593644e643b0387077eeef7c8729cb5c  $OLLAMA
9b7cab93ca6e139012a6c2ed8a74cee8101b3ef670cca7ed30e793510621e2d0  $LLAMA
fdbc8880bc526a459c58274fefbc3395d86e57481bf84bd18e1e2b834b2f37c9  $P1G
b8ab035cc6d71cfd69aaa43446aa6686f082b93f00dcbf9d5872d4900f2ccfd1  $PM26
f55fc9ef13305ea4af7993ee4a400cab4ecc59bbc947a103a879e9292e3d0f11  $PM26PEER
189db23d9eda5b48f0e1614fb492a62b7ba453122588208a9c9d08f815125305  $PM35
4f07c0bfd05e446a60d63c1a80c70aaa8d905594bc4b3ce6c6b88f4820b54a67  $PROMPTS/prompts-m26-512.json
32c4aabc9885d815649087911943b5dd7f8062731d90ddc5bebecd046f548eae  $PROMPTS/p16384.txt
c948a0b75b62495a2835ce3683dc33c6352d1ead6b30537521b45f0297c044d7  $PROMPTS/p24576.txt
b64f73b03f5a382392488f8349a26fd1ce2baabadad9920e90fc0dd016519629  $PROMPTS/p26624.txt"
state() { echo "load $(cut -d' ' -f1-3 /proc/loadavg); MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB; swap $(awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo) MiB; VRAM $(nvidia-smi --query-gpu=memory.used --format=csv,noheader); boost $(cat /sys/devices/system/cpu/cpufreq/boost)"; }
machine() {
  echo "host      $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | xargs); $(uname -sr); $(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo) GiB at $(udevadm info -e | awk -F= '/CONFIGURED_SPEED_MTS/{print $2}' | sort -u | xargs) MT/s; booted $(uptime -s)"
  echo "gpu       $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader); others: $(nvidia-smi --query-compute-apps=process_name,used_memory --format=csv,noheader | tr '\n' ';')"
  echo "clock     boost $(cat /sys/devices/system/cpu/cpufreq/boost), read and left alone; governor $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor); max $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq) kHz"
  echo "photos    $(podman ps -a --format '{{.Names}} {{.Status}}' | tr '\n' ';')"
}
# --- pins -------------------------------------------------------------------------------------------------------------
$SHA -c --quiet <<<"$PINS" || fatal "a binary, checkpoint or prompt file above is not the registered one"
[ "$(git -C "$H" rev-parse HEAD)" = $REV ] || fatal "$H is not at $REV"
[ -z "$(git -C "$H" status --porcelain --untracked-files=no)" ] || fatal "$H has tracked changes"
while read -r _ f; do case "$(readlink -f "$f")" in /srv/models*|/Volumes/*) fatal "$f resolves to the archive";; esac; done <<<"$PINS"
[ "$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)" = $DRIVER ] || fatal "the GPU driver is not $DRIVER"
{ echo "started   $(ts) mode $MODE parts ${*:-none}"; machine
  echo "goinfer   $REV; aikit $(cd "$H" && awk '/townsendmerino\/aikit\/v2 /{print $2}' go.mod)"
  echo "ollama    $("$OLLAMA" --version 2>&1 | tail -1)"; echo "llama.cpp $("$LLAMA" --version 2>&1 | grep -m1 version)"
  echo "state     $(state)"; echo "$PINS"; } | tee "$LOG/provenance-$MODE-$STAMP.txt"
[ "$MODE" = check ] && exit 0

# --- environment ------------------------------------------------------------------------------------------------------
unset LD_LIBRARY_PATH GOMAXPROCS OMP_NUM_THREADS
while IFS= read -r v; do unset "$v"; done < <(compgen -e | grep -E '^(BENCH|GOINFER|LLAMA_ARG|OLLAMA)_' | grep -vx GOINFER_TIMING_LOCK)
export OLLAMA_BIN=$OLLAMA OLLAMA_MODELS=$OLLAMA_STORE LLAMACPP_BIN=$LLAMA
export BENCH_QUANT_OVERRIDE="0.5B=default,1.5B=default,7B=default,gemma3-1b=default,phi3-mini=default"
# --- parts ------------------------------------------------------------------------------------------------------------
rc_all=0
suite() { # suite <part> <flags...>: one bench-peer-suite run; every line of its log carries the time it was printed
  local part=$1 r d log; shift
  d=$OUT/$part log=$LOG/$part-$STAMP.log
  [ "$MODE" = preflight ] && { d=$OUT/preflight-$part log=$LOG/preflight-$part-$STAMP.log; set -- "$@" -preflight-only; }
  [ -e "$d" ] && mv "$d" "$d.before-$STAMP"
  echo "== $(ts) START $MODE $part; $(state)"
  (cd "$H" && BENCH_SERVE_LOG_DIR=$OUT/serve-logs/$MODE-$part-$STAMP "$RT" bench-peer-suite "$@" "$d") 2>&1 \
    | while IFS= read -r l; do printf '%s %s\n' "$(date +%s)" "$l"; done | tee "$log"
  r=${PIPESTATUS[0]}
  if [ "$r" != 0 ] && [ ! -s "$d/decode.json" ] && grep -qE 'REFUSED: .*(CPUs busy|load average|compute processes)' "$log"; then echo "== $part: a gate refused before any cell"; [ $rc_all = 0 ] && rc_all=75; return; fi
  if grep -qE 'void or failed' "$log"; then echo "FAILED $part: a session is void or failed:"; grep -E 'void or failed' "$log"; r=1; fi
  echo "== $(ts) END $MODE $part rc=$r; $(state)"
  [ "$r" = 0 ] || rc_all=1
}
cuda() { BENCH_REQUIRE_BACKEND=1 GOINFER_SERVE_CUDA=$SCUDA GOINFER_SERVE=$SCUDA "$@"; }

# The long conversation: lc_pass of the v0.27.0 refresh's run-cuda.sh, with -quant int4 on goinfer and a second llama.cpp arm.
LC_NEED_MB=20388
lc_pass() {
  rm -f "$OUT/$LC/$2.pid"; local eng=$1 tag=$2 d=$OUT/$LC port pid url wpid mpid up=0 r w out h
  "$RT" void-rule watch --server-pid-file "$d/$tag.pid" --ready-file "$d/$tag.ready.json" --json-out "$d/$tag.peak.json" & wpid=$!
  "$RT" void-rule wait --ready-file "$d/$tag.ready.json" --timeout-s 20 > /dev/null || { kill $wpid; echo "void the swap watcher never started"; return; }
  if ! "$RT" void-rule start --need-mb $LC_NEED_MB --load-cap 8 --need-source "fit banner" --json-out "$d/$tag.start.json" > /dev/null 2> "$d/$tag.startvoid"; then
    kill $wpid; wait $wpid 2>/dev/null; echo "void $(cat "$d/$tag.startvoid")"; return
  fi
  if [ "$eng" = goinfer ]; then port=18087
    "$SCUDA" -addr 127.0.0.1:$port -ctx 32768 -backend cuda -quant int4 -moe-cache-experts -model "m=$PM35" -log-requests > "$d/$tag-server.log" 2>&1 &
  else port=18088; set --; [ "$eng" = llamacpp_fit ] && set -- --moe-cache-fit
    "$LLAMA" --model "$PM35" --port $port --host 127.0.0.1 --ctx-size 32768 "$@" > "$d/$tag-server.log" 2>&1 &
  fi
  pid=$!; echo $pid > "$d/$tag.pid"; url=http://127.0.0.1:$port
  for _ in $(seq 900); do
    kill -0 $pid 2>/dev/null || break
    [ "$(curl -s -o /dev/null -w '%{http_code}' $url/v1/models)" = 200 ] && [ "$(curl -s -o /dev/null -w '%{http_code}' $url/health)" != 503 ] && { up=1; break; }
    sleep 1
  done
  [ $up = 1 ] || { kill $pid 2>/dev/null; kill $wpid; wait $wpid 2>/dev/null; echo "broken the server did not come up"; return; }
  tr '\0' ' ' < /proc/$pid/cmdline > "$d/$tag.cmdline"
  ( while kill -0 $pid 2>/dev/null; do
      hwm=$(awk '/VmHWM/{print $2}' /proc/$pid/status 2>/dev/null); sw=$(awk '/VmSwap/{print $2}' /proc/$pid/status 2>/dev/null)
      dev=$(timeout 5 nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null | awk -F', *' -v p=$pid '$1==p{print $2}')
      echo "$(date +%s) ${hwm:-NA} ${sw:-NA} ${dev:-NA}"; sleep 1
    done ) > "$d/$tag.mem.tsv" & mpid=$!
  echo "$(ts) $tag $eng loaded; $(state)" >> "$d/lc.log"
  for r in "r1 p16384 1" "r2 p24576 1" "r3 p26624 1" "r4 p26624 64"; do
    [ "$MODE" = preflight ] && [ "$r" != "r1 p16384 1" ] && continue
    set -- $r; out=$d/$tag-$1.json
    jq -n --rawfile p "$PROMPTS/$2.txt" --argjson n "$3" '{model:"m", prompt:$p, max_tokens:$n, temperature:0, seed:1}' > "$d/req.json"
    w=$(curl -s --max-time 1800 -o "$out" -w '%{time_total}' -X POST -H 'Content-Type: application/json' -d @"$d/req.json" $url/v1/completions)
    h=noreply; jq -e '.choices[0].text' "$out" >/dev/null 2>&1 && h=$(jq -j '.choices[0].text' "$out" | sha256sum | cut -c1-16)
    echo "$(ts) $tag $eng $1 $2 out=$3: wall ${w}s; usage $(jq -c '.usage' "$out" 2>&1 | head -c 160); text-sha $h" | tee -a "$d/lc.log" >&2
    jq -nc --arg tag "$tag" --arg eng "$eng" --arg req "$1" --argjson wall "${w:-0}" --arg sha "$h" --argjson usage "$(jq -c '.usage // null' "$out" 2>/dev/null || echo null)" \
      '{pass:$tag, engine:$eng, request:$req, wall_s:$wall, text_sha:$sha, usage:$usage}' >> "$d/lc-requests.jsonl"
    sleep 2
  done
  rm -f "$d/req.json"; kill $pid 2>/dev/null; for _ in $(seq 90); do kill -0 $pid 2>/dev/null || break; sleep 1; done; kill -9 $pid 2>/dev/null
  wait $mpid 2>/dev/null; kill $wpid; wait $wpid 2>/dev/null
  "$RT" void-rule end --start-json "$d/$tag.start.json" --peak-json "$d/$tag.peak.json" --json-out "$d/$tag.end.json" > /dev/null 2> "$d/$tag.endvoid" || { echo "void $(cat "$d/$tag.endvoid")"; return; }
  grep -q '"text_sha":"noreply"' "$d/lc-requests.jsonl" && { echo "broken a request returned no reply"; return; }
  echo ok
}
long() {   # a pass is void by void-rule: only its own server's swap, or a missing reading
  LC=long; [ "$MODE" = preflight ] && LC=preflight-long
  local d=$OUT/$LC p eng tag try res f seq="goinfer:A1 llamacpp:B1 llamacpp_fit:C1 llamacpp_fit:C2 llamacpp:B2 goinfer:A2"; [ "$MODE" = preflight ] && seq="goinfer:A1 llamacpp:B1 llamacpp_fit:C1"
  [ -e "$d" ] && mv "$d" "$d.before-$STAMP"; mkdir -p "$d"
  echo "== $(ts) START $MODE long; $(state)"
  for p in $seq; do eng=${p%%:*} tag=${p##*:}
    for try in 1 2 3; do
      [ $try = 1 ] && [ "$tag" = A1 ] || sleep 30
      res=$(lc_pass "$eng" "$tag"); echo "$(date +%s) $(ts) pass $tag ($eng) attempt $try: $res" | tee -a "$d/passes.log"
      case "$res" in
        ok) break;;
        void*) for f in "$d/$tag"[-.]*; do mv "$f" "$d/void$try-${f##*/}"; done
               [ -s "$d/lc-requests.jsonl" ] && jq -c 'select(.pass!="'"$tag"'")' "$d/lc-requests.jsonl" > "$d/x" && mv "$d/x" "$d/lc-requests.jsonl"
               [ $try = 3 ] && { echo "FAILED long: three voids in a row at pass $tag"; rc_all=1; return; };;
        *) echo "FAILED long: pass $tag: $res"; rc_all=1; return;;
      esac
    done
  done
  echo "== $(ts) END $MODE long rc=0; $(state)"
}

x86() {
  local clog=$LOG/clock-$MODE-$STAMP.tsv
  export CUDA_VISIBLE_DEVICES=-1 GGML_VK_VISIBLE_DEVICES=-1   # Ollama also finds the card through Vulkan
  GOINFER_SERVE_CPU=$SCPU GOINFER_SERVE=$SCPU suite x86 -backend cpu -load-cap 8 -models 0.5B,1.5B -engines goinfer,ollama,llamacpp
  GOINFER_SERVE_CPU=$SCPU GOINFER_SERVE=$SCPU suite x86-phi3 -backend cpu -load-cap 8 -models phi3-mini -engines goinfer,ollama,llamacpp -prefill-depths 128,512,1024 -decode-depths 128,1024
  unset CUDA_VISIBLE_DEVICES GGML_VK_VISIBLE_DEVICES
  [ "$MODE" = time ] && python3 "$HERE/clocks.py" report "$clog" "$LOG/x86-$STAMP.log" "$LOG/x86-phi3-$STAMP.log" | tee "$OUT/x86-clocks.txt"
  if grep -rhE 'msg="inference compute"' "$OUT/serve-logs/$MODE-x86-$STAMP" "$OUT/serve-logs/$MODE-x86-phi3-$STAMP" 2>/dev/null | grep -v 'library=cpu'; then echo "FAILED x86: an Ollama server saw a GPU"; rc_all=1; fi
}

# x86-clock: the untimed clock check before x86 (registration.md): llama.cpp at its default threads reads three new prompts
x86_clock() {
  local d=$LOG/x86-clock-$STAMP pid n a b
  mkdir -p "$d"; echo "== $(ts) START x86-clock; $(state)"
  CUDA_VISIBLE_DEVICES=-1 "$LLAMA" --model "$P15" --port 18090 --host 127.0.0.1 --ctx-size 4096 -ngl 0 > "$d/server.log" 2>&1 & pid=$!
  for _ in $(seq 120); do [ "$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:18090/health)" = 200 ] && break; sleep 1; done
  a=$(date +%s)
  for n in 0 1 2; do
    python3 -c 'import json,sys; t=open(sys.argv[1]).read(); k=int(sys.argv[2]); w=len(t)*3900//16375; print(json.dumps({"prompt": t[k*w:(k+1)*w], "max_tokens": 1, "temperature": 0}))' "$PROMPTS/p16384.txt" $n > "$d/req.json"
    curl -s --max-time 300 -X POST -H 'Content-Type: application/json' -d @"$d/req.json" http://127.0.0.1:18090/v1/completions | jq -c '{usage,timings}'
  done
  b=$(date +%s); kill $pid; wait $pid 2>/dev/null
  awk -v a=$a -v b=$b '$1>=a+1 && $1<=b && $3>=16 {print $4}' "$LOG/clock-$MODE-$STAMP.tsv" | sort -n | awk '{v[NR]=$1} END {if (!NR) {print "x86-clock: no sample with 16 or more CPUs busy"; exit} m=v[int((NR+1)/2)]; printf "x86-clock: median %d MHz, lowest %d, over %d samples with 16 or more CPUs busy: %s\n", m, v[1], NR, m<2000 ? "COLLAPSED, x86 is not run" : "held"}'
  echo "== $(ts) END x86-clock; $(state)"
}

# clocks.py reads the CPU clock once a second beside every part: the peers run part of the MoE models on the CPU
python3 "$HERE/clocks.py" log "$LOG/clock-$MODE-$STAMP.tsv" & clockpid=$!
trap 'kill $clockpid 2>/dev/null' EXIT
# kernel: lines of this boot's kernel log that say the hardware failed (the box stopped uncleanly on the day of the run)
kernel() { journalctl -k -b 0 --no-pager 2>/dev/null | grep -E 'NVRM: Xid|\[Hardware Error\]|mce:.*(error|Error)|thermal.*(critical|throttl)|nvme.*(timeout|reset|I/O error|controller is down)|BTRFS (error|critical)'; }

for part in "$@"; do
  case $part in
    dense) GOINFER_SERVE_CUDA_OLD=$SCUDA BENCH_GOINFER_OLD_ARGS="-quant int4" cuda suite dense -backend cuda -load-cap 8 -models 0.5B,1.5B,7B,gemma3-1b \
             -engines goinfer,goinfer_old,ollama,llamacpp -prefill-depths 128,512,3900;;
    phi3) cuda suite phi3 -backend cuda -load-cap 8 -models phi3-mini -engines goinfer,ollama,llamacpp -prefill-depths 128,512,1024 -decode-depths 128,1024;;
    moe) BENCH_PROMPTS=$PROMPTS/prompts-m26-512.json cuda suite moe -backend cuda -load-cap 8 -models M26 -engines $MOE_ENGINES -ctx 2048 \
           -prefill-depths 512 -decode-depths 128 -ollama-num-gpu 0 -sampled-models none;;
    moe-fit) LLAMA_ARG_MOE_CACHE_FIT=1 BENCH_PROMPTS=$PROMPTS/prompts-m26-512.json cuda suite moe-fit -backend cuda -load-cap 8 -models M26 \
           -engines goinfer,llamacpp -ctx 2048 -prefill-depths 512 -decode-depths 128 -sampled-models none;;
    long) long;;
    x86-clock) x86_clock;;
    x86) x86;;
    *) fatal "unknown part $part";;
  esac
  if [ -n "$(kernel)" ]; then echo "STOPPED after $part: the kernel log has a hardware error:"; kernel | tail; rc_all=1; break; fi
done
echo "finished  $(ts) rc=$rc_all; $(state)" | tee -a "$LOG/provenance-$MODE-$STAMP.txt"
exit $rc_all
