#!/usr/bin/env bash
# Host RSS of a CUDA direct q4k .gguf load, before and after the resident build drops the GGUF mapping's pages.
# usage: run.sh <base-serve-bin> <new-serve-bin> <out-dir> <model.gguf>...
# Arms: A = base binary, B = new binary; order A B B A per model, a fresh server per cell, run under the exclusive timing lock.
set -uo pipefail
BASE=${1:?}; NEW=${2:?}; OUT=${3:?}; shift 3
mkdir -p "$OUT"
TSV="$OUT/rss.tsv"
[ -f "$TSV" ] || printf 'model\tcell\tarm\tdecode_path\tresident_bytes\tvram_mib\tload_vmrss_kib\tload_rssanon_kib\tload_rssfile_kib\tload_gguf_rss_kib\treq_vmrss_kib\treq_gguf_rss_kib\tvmhwm_kib\treply_sha\tloadavg\tmemavail_mib\n' > "$TSV"
port=18400
gguf_rss() { # resident KiB of the model file's mappings in pid $1
  awk -v f="$2" '/^[0-9a-f]+-[0-9a-f]+ /{hit=($6==f)} hit&&/^Rss:/{s+=$2} END{print s+0}' "/proc/$1/smaps"
}
st() { awk -v k="$2:" '$1==k{print $2}' "/proc/$1/status"; }
for model in "$@"; do
  real=$(readlink -f "$model")
  case "$real" in /srv/models*) echo "ABORT: $model is on the archive disk" >&2; exit 1;; esac
  cell=0
  for arm in A B B A; do
    cell=$((cell+1)); port=$((port+1))
    bin=$BASE; [ "$arm" = B ] && bin=$NEW
    la=$(cut -d' ' -f1 /proc/loadavg); ma=$(awk '/MemAvailable/{printf "%d",$2/1024}' /proc/meminfo)
    log="$OUT/$(basename "$model" .gguf).$cell$arm.serve.log"
    "$bin" -model "$real" -backend cuda -ctx 4096 -direct-load -quant q4k -addr "127.0.0.1:$port" >"$log" 2>&1 &
    pid=$!
    ok=0
    for _ in $(seq 1 900); do
      kill -0 $pid 2>/dev/null || break
      if curl -sf "http://127.0.0.1:$port/v1/models" -o "$OUT/models.json"; then ok=1; break; fi
      sleep 0.2
    done
    if [ $ok != 1 ]; then echo "cell $cell$arm: server did not come up" >&2; tail -20 "$log" >&2; kill $pid 2>/dev/null; exit 1; fi
    sleep 2
    read -r mid dp rb < <(python3 -c 'import json,sys; d=json.load(open(sys.argv[1]))["data"][0]; print(d["id"], d["decode_path"].replace(" ","_"), d.get("resident_bytes",0))' "$OUT/models.json")
    lr=$(st $pid VmRSS); la_=$(st $pid RssAnon); lf=$(st $pid RssFile); lg=$(gguf_rss $pid "$real")
    reply=$(curl -s "http://127.0.0.1:$port/v1/chat/completions" -H 'content-type: application/json' \
      -d '{"model":"'"$mid"'","messages":[{"role":"user","content":"Write a haiku about rivers."}],"max_tokens":32,"temperature":0}' |
      python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])')
    sleep 1
    rr=$(st $pid VmRSS); rg=$(gguf_rss $pid "$real"); hwm=$(st $pid VmHWM)
    vram=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p=$pid '$1==p{print $2}')
    sha=$(printf '%s' "$reply" | sha256sum | cut -c1-12)
    kill $pid; wait $pid 2>/dev/null
    printf '%s\t%d\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$(basename "$model")" $cell $arm "$dp" "$rb" "$vram" "$lr" "$la_" "$lf" "$lg" "$rr" "$rg" "$hwm" "$sha" "$la" "$ma" | tee -a "$TSV"
    sleep 2
  done
done
