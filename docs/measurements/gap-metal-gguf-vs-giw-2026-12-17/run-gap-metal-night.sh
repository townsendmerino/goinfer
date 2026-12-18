#!/bin/bash
# Pre-registered Metal night job (README.md here):
#   Part A (N2): interleaved ABBA comparison of `-direct-load -quant q4k` (zero extra disk) vs. `.int4.metal.v19.giw`
#                (`-quant int4`) on Apple Silicon Metal (`qwen2.5-coder-1.5b-instruct-q4_k_m.gguf`), plus a 3.8B
#                direct-load baseline (`Phi-3-mini-4k-instruct-q4.gguf`).
#   Part B (N1): `--chat-template` (`auto` vs. `jinja`) and `constrain` schema-constrained multi-tool check across
#                locally cached 1.5B, 3.8B, and 4B Metal checkpoints.
# Exit 75 = preflight / power / memory gate refused before measurements (night runner retries);
# Exit 2  = setup error; Exit 1 = unexpected runtime error; Exit 0 = completed (see GAP_METAL_NIGHT GRADE).
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel) || exit 2
cd "$REPO" || exit 2

SMOKE=${GAP_SMOKE:-0}
PY=/usr/bin/python3
PORT=18247
export TMPDIR=$HOME/goinfer-work/tmp
mkdir -p "$TMPDIR"
unset GOINFER_SWAP_GUARD

QWEN15=$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf
QWEN15_GIW=$HOME/models/qwen2.5-coder-1.5b-instruct-q4_k_m.int4.metal.v19.giw
PHI3=$HOME/models/phi3-mini-4k-gguf/Phi-3-mini-4k-instruct-q4.gguf
GEMMA3=$HOME/models/gemma-3-4b-it-gguf/gemma-3-4b-it-Q4_K_M.gguf

refuse() { echo "GAP_METAL_NIGHT start refused $(date '+%F %T %Z'): $*; exit 75"; exit 75; }
setup_err() { echo "GAP_METAL_NIGHT setup issue: $*"; exit 2; }

for f in "$QWEN15" "$QWEN15_GIW" "$PHI3" "$GEMMA3"; do
  case "$f" in /Volumes/*|/srv/models/*) setup_err "forbidden archive path $f" ;; esac
  [ -f "$f" ] || setup_err "missing local checkpoint $f"
done

# Build repotool first from REPO so we can verify or acquire the exclusive timing lock before building latest main.
BIN=$HOME/goinfer-work/gap-metal-night/bin
mkdir -p "$BIN"
RT_BOOT=$BIN/repotool-boot
[ -x "$RT_BOOT" ] || go build -o "$RT_BOOT" ./cmd/repotool || setup_err "repotool bootstrap build did not succeed"

if ! "$RT_BOOT" timing-lock status 2>/dev/null | grep -q '^free to this run (inherited'; then
  [ -n "${GAP_LOCKED:-}" ] && setup_err "re-ran under timing-lock but lock was not inherited"
  exec "$RT_BOOT" timing-lock run --label gap-metal-night -- env GAP_LOCKED=1 bash "$0"
fi
lock_mode=$($PY -c 'import json,os; print(json.load(open(os.path.expanduser("~/.goinfer-timing.lock"))).get("mode","exclusive"))' 2>/dev/null || echo exclusive)
[ "$lock_mode" = exclusive ] || refuse "timing lock mode is $lock_mode, expected exclusive"

stamp=$(date +%Y%m%d-%H%M%S)
L=$HOME/goinfer-logs/gap-metal-night/$stamp
[ "$SMOKE" = 1 ] && L=$L-smoke
mkdir -p "$L" || exit 2
exec > >(tee -a "$L/run.log") 2>&1

echo "GAP_METAL_NIGHT start $(date '+%F %T %Z') / $(date -u '+%T UTC') smoke=$SMOKE log=$L"

# Preflight: no competing inference server or test binary, and AC power on non-smoke runs.
others=$( { ps -Ao pid=,comm= | awk '{n=split($2,a,"/"); if (a[n] ~ /^(serve.*|goinfer.*|ollama|llama-server|.*\.test)$/) print}';
            ps -Ao pid=,args= | awk '$2 ~ /[Pp]ython/ && /mlx_lm[.]server/'; } )
[ -z "$others" ] || refuse "another server or test process is active: $(echo "$others" | cut -c1-160 | tr '\n' ';')"

ac=$(pmset -g batt | grep -q "AC Power" && echo yes || echo no)
lpm=$(pmset -g | awk '/lowpowermode/{print $2}')
if [ "$SMOKE" != 1 ] && [ "${GAP_DAY:-0}" != 1 ] && [ "$ac" != yes ]; then
  refuse "Mac is not on AC power"
fi
if [ "${GAP_DAY:-0}" = 1 ] && [ "${lpm:-0}" != 0 ]; then
  refuse "Mac is in Low Power Mode ($lpm)"
fi

# Checkout latest origin/main in an isolated build worktree so tonight's merged zero-copy / chat / constrain slices are included.
BUILD_WT=$HOME/goinfer-work/gap-metal-night/build-wt-$$
SRC_TREE=$REPO
if git fetch origin main --quiet 2>/dev/null && git worktree add --detach "$BUILD_WT" origin/main >/dev/null 2>&1; then
  (cd "$BUILD_WT" && bash scripts/make_work.sh >/dev/null 2>&1) || true
  SRC_TREE=$BUILD_WT
fi

spid=""
cleanup() {
  if [ -n "$spid" ] && kill -0 "$spid" 2>/dev/null; then
    kill "$spid" 2>/dev/null || true
    wait "$spid" 2>/dev/null || true
  fi
  if [ -d "$BUILD_WT" ]; then
    git -C "$REPO" worktree remove --force "$BUILD_WT" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

HEAD_SHA=$(git -C "$SRC_TREE" rev-parse --short=12 HEAD)
HM=$BIN/hostmem-$HEAD_SHA
SMETAL=$BIN/serve-metal-$HEAD_SHA
[ -x "$HM" ] || (cd "$SRC_TREE" && go build -o "$HM" ./cmd/hostmem) || setup_err "hostmem build error at $HEAD_SHA"
[ -x "$SMETAL" ] || (cd "$SRC_TREE/backend/metal" && CGO_ENABLED=0 go build -o "$SMETAL" ./cmd/serve) || setup_err "serve-metal build error at $HEAD_SHA"

HAS_CHAT_TEMPLATE_FLAG=0
if ( "$SMETAL" --help 2>&1 || true ) | grep -q -- 'chat-template'; then
  HAS_CHAT_TEMPLATE_FLAG=1
fi

echo "build_tree=$SRC_TREE head=$HEAD_SHA serve_sha256=$(shasum -a 256 "$SMETAL" | awk '{print $1}') has_chat_template_flag=$HAS_CHAT_TEMPLATE_FLAG"
echo "host_start: ac=$ac reclaimable_mib=$("$HM" -reclaimable -mb) loadavg=$(sysctl -n vm.loadavg) swap=$(sysctl -n vm.swapusage)"

caffeinate -i -w $$ &

wait_idle_gate() {
  local need_mib=$1
  local tries=0
  while :; do
    local load1 rec
    load1=$(sysctl -n vm.loadavg | awk '{print $2}')
    rec=$("$HM" -reclaimable -mb)
    local ok
    ok=$($PY -c "print(1 if float('$load1') <= 4.0 and int('$rec') >= int('$need_mib') else 0)")
    if [ "$ok" = 1 ] || [ "$SMOKE" = 1 ]; then
      echo "$load1 $rec"
      return 0
    fi
    tries=$((tries + 1))
    if [ "$tries" -ge 20 ]; then
      return 1
    fi
    sleep 15
  done
}

stop_server() {
  if [ -n "$spid" ] && kill -0 "$spid" 2>/dev/null; then
    kill "$spid" 2>/dev/null || true
    wait "$spid" 2>/dev/null || true
  fi
  spid=""
}

ABBA_TSV=$L/abba.tsv
printf 'cell\tblock\tmodel\tarm\tloadavg1\treclaimable_mib\tsidecar_mib\tcold_start_ms\tpeak_rss_mib\tttft_512_ms\tttft_2048_ms\tdecode_128_toks\tdecode_2048_toks\tplan_note\n' > "$ABBA_TSV"

run_perf_cell() {
  local cell_id=$1
  local block_id=$2
  local model_tag=$3
  local model_path=$4
  local arm=$5
  local need_mib=$6
  local sidecar_mib=$7
  shift 7
  local extra_flags=("$@")

  local gate_out
  if ! gate_out=$(wait_idle_gate "$need_mib"); then
    refuse "heavy-load gate held 5 min before cell $cell_id ($arm): load=$(sysctl -n vm.loadavg) reclaimable=$("$HM" -reclaimable -mb) MiB (need $need_mib)"
  fi
  local load1 rec
  load1=$(echo "$gate_out" | awk '{print $1}')
  rec=$(echo "$gate_out" | awk '{print $2}')

  local slog=$L/serve-cell-${cell_id}-${arm}.log
  local t0
  t0=$($PY -c 'import time; print(f"{time.time():.6f}")')
  "$SMETAL" -model "bench=$model_path" -backend metal -require-backend -ctx 4096 -addr "127.0.0.1:$PORT" "${extra_flags[@]}" > "$slog" 2>&1 &
  spid=$!

  local ready=0
  for _ in $(seq 1 600); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || grep -q 'goinfer serving on' "$slog" 2>/dev/null; then
      ready=1
      break
    fi
    kill -0 "$spid" 2>/dev/null || break
    sleep 0.05
  done
  if [ "$ready" != 1 ]; then
    stop_server
    refuse "server did not become ready on cell $cell_id ($arm): $(tail -n 3 "$slog" | tr '\n' ' ')"
  fi
  local cold_ms
  cold_ms=$($PY -c "import time; print(f'{(time.time() - float(\"$t0\"))*1000.0:.1f}')")

  local metrics
  metrics=$($PY - "$PORT" "$SMOKE" <<'PYEOF'
import json, sys, time, urllib.request

port = int(sys.argv[1])
smoke = sys.argv[2] == "1"
url = f"http://127.0.0.1:{port}/v1/completions"

base_chunk = (
    "package cache\n"
    "// Frame header layout: magic uint32, version uint16, flags uint16, length uint64.\n"
    "func decodeHeader(buf []byte) (uint32, uint16, uint16, uint64) {\n"
    "    if len(buf) < 16 { return 0, 0, 0, 0 }\n"
    "    return uint32(buf[0])<<24 | uint32(buf[1])<<16 | uint32(buf[2])<<8 | uint32(buf[3]), 1, 0, uint64(len(buf))\n"
    "}\n"
)

def make_prompt(approx_tokens, salt):
    unit = f"// section {salt}\n" + base_chunk
    # base_chunk + header is ~115 BPE tokens in Qwen2.5-Coder / Phi-3 / Gemma-3 tokenizers; keep 2048-target well below -ctx 4096.
    reps = max(1, approx_tokens // 115)
    return (unit * reps) + "\n// Continue implementation:\n"

def call_comp(prompt, max_tok):
    body = json.dumps({
        "model": "bench",
        "prompt": prompt,
        "max_tokens": max_tok,
        "temperature": 0,
        "seed": 42,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    usage = data.get("usage", {})
    ctok = int(usage.get("completion_tokens") or max_tok)
    ptok = int(usage.get("prompt_tokens") or 0)
    return dt, ptok, ctok

# Warmup 1 short decode
call_comp("package main\nfunc main() {", 4)

gen_n = 16 if smoke else 96
dt_t512, _, _ = call_comp(make_prompt(512, "ttft512"), 1)
dt_t2048, _, _ = call_comp(make_prompt(1900, "ttft2048"), 1)

p128 = make_prompt(128, "dec128")
dt_p128_1, _, _ = call_comp(p128, 1)
dt_d128, _, c128 = call_comp(p128, gen_n)
dec128_s = max(0.001, dt_d128 - dt_p128_1)
toks_128 = max(1, c128 - 1) / dec128_s

p2048 = make_prompt(1900, "dec2048")
dt_p2048_1, _, _ = call_comp(p2048, 1)
dt_d2048, _, c2048 = call_comp(p2048, gen_n)
dec2048_s = max(0.001, dt_d2048 - dt_p2048_1)
toks_2048 = max(1, c2048 - 1) / dec2048_s

print(f"{dt_t512*1000.0:.1f}\t{dt_t2048*1000.0:.1f}\t{toks_128:.2f}\t{toks_2048:.2f}")
PYEOF
) || { stop_server; echo "GAP_METAL_NIGHT runtime error in perf probe cell $cell_id"; exit 1; }

  local rss_kib peak_rss_mib plan_note
  rss_kib=$(ps -o rss= -p "$spid" 2>/dev/null | tr -d ' ' || echo 0)
  peak_rss_mib=$($PY -c "print(f'{int(\"${rss_kib:-0}\")/1024.0:.1f}')")
  plan_note=$(grep -E 'fit:|KV plan:|decode path:' "$slog" | tr '\n' ';' | sed 's/\t/ /g' | cut -c1-220)

  stop_server

  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$cell_id" "$block_id" "$model_tag" "$arm" "$load1" "$rec" "$sidecar_mib" "$cold_ms" "$peak_rss_mib" "$metrics" "${plan_note:-ok}" \
    >> "$ABBA_TSV"
  echo "cell $cell_id (block $block_id, $model_tag, $arm): cold=${cold_ms}ms rss=${peak_rss_mib}MiB metrics=[$metrics]"
}

GIW_MIB=$($PY -c "import os; print(f'{os.path.getsize(\"$QWEN15_GIW\")/(1024*1024):.1f}')")
NBLOCKS=3
[ "$SMOKE" = 1 ] && NBLOCKS=1

cell=0
for blk in $(seq 1 "$NBLOCKS"); do
  cell=$((cell + 1)); run_perf_cell "$cell" "$blk" "qwen2.5-coder-1.5b" "$QWEN15" "direct_q4k" 4608 "0.0" -direct-load -quant q4k
  cell=$((cell + 1)); run_perf_cell "$cell" "$blk" "qwen2.5-coder-1.5b" "$QWEN15" "giw_int4"   4608 "$GIW_MIB" -quant int4
  cell=$((cell + 1)); run_perf_cell "$cell" "$blk" "qwen2.5-coder-1.5b" "$QWEN15" "giw_int4"   4608 "$GIW_MIB" -quant int4
  cell=$((cell + 1)); run_perf_cell "$cell" "$blk" "qwen2.5-coder-1.5b" "$QWEN15" "direct_q4k" 4608 "0.0" -direct-load -quant q4k
done

# Secondary 3.8B direct-load Metal baseline on Phi-3-mini-4k
cell=$((cell + 1)); run_perf_cell "$cell" "phi3-1" "phi3-mini-3.8b" "$PHI3" "direct_q4k" 7800 "0.0" -direct-load -quant q4k
if [ "$SMOKE" != 1 ]; then
  cell=$((cell + 1)); run_perf_cell "$cell" "phi3-2" "phi3-mini-3.8b" "$PHI3" "direct_q4k" 7800 "0.0" -direct-load -quant q4k
fi

# --- Part B (N1): Multi-tool & --chat-template check across 1.5B, 3.8B, 4B ----------------------------------------------
AGENT_TSV=$L/agent-check.tsv
printf 'model\ttemplate_mode\tstatus\tprompt_tokens\tcompletion_tokens\tschema_valid\tnote\n' > "$AGENT_TSV"

run_agent_check() {
  local mtag=$1
  local mpath=$2
  local tmode=$3
  local need_mib=$4
  local test_tools=$5

  if [ "$tmode" != "default" ] && [ "$HAS_CHAT_TEMPLATE_FLAG" != 1 ]; then
    printf '%s\t%s\tskipped_pre_on3\t0\t0\tn/a\tflag_not_in_build\n' "$mtag" "$tmode" >> "$AGENT_TSV"
    return 0
  fi

  local gate_out
  if ! gate_out=$(wait_idle_gate "$need_mib"); then
    printf '%s\t%s\tdeferred_load_gate\t0\t0\tn/a\theavy_load\n' "$mtag" "$tmode" >> "$AGENT_TSV"
    return 0
  fi

  local slog=$L/serve-agent-${mtag}-${tmode}.log
  local tflags=(-direct-load -quant q4k)
  # gemma-3-4b-e2b or Q4_K_M uses q4k; if a checkpoint prefers auto quant, -quant q4k works on Q4_K_M / q4_0.
  if [ "$tmode" != "default" ]; then
    tflags+=(-chat-template "$tmode")
  fi

  "$SMETAL" -model "agent=$mpath" -backend metal -require-backend -ctx 4096 -addr "127.0.0.1:$PORT" "${tflags[@]}" > "$slog" 2>&1 &
  spid=$!

  local ready=0
  for _ in $(seq 1 600); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || grep -q 'goinfer serving on' "$slog" 2>/dev/null; then
      ready=1
      break
    fi
    kill -0 "$spid" 2>/dev/null || break
    sleep 0.05
  done
  if [ "$ready" != 1 ]; then
    stop_server
    printf '%s\t%s\tserver_not_ready\t0\t0\tn/a\tcheck_serve_log\n' "$mtag" "$tmode" >> "$AGENT_TSV"
    return 0
  fi

  local row
  row=$($PY - "$PORT" "$test_tools" <<'PYEOF'
import json, re, sys, urllib.request

port = int(sys.argv[1])
test_tools = sys.argv[2] == "1"
url = f"http://127.0.0.1:{port}/v1/chat/completions"

schema = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "minLength": 3, "maxLength": 64, "pattern": "^[a-z0-9_./-]+$"},
        "start_line": {"type": "integer", "minimum": 1, "maximum": 500},
        "mode": {"type": "string", "enum": ["read", "stat"]},
    },
    "required": ["path", "start_line", "mode"],
    "additionalProperties": False,
}

if test_tools:
    payload = {
        "model": "agent",
        "temperature": 0,
        "max_tokens": 96,
        "messages": [
            {"role": "system", "content": "You are a coding agent. Always use the inspect_file tool."},
            {"role": "user", "content": "Read lines starting at line 12 of internal/chat/resolve.go in read mode."},
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "inspect_file",
                "description": "Inspect a repository file from a 1-indexed line.",
                "parameters": schema,
            },
        }],
        "tool_choice": {"type": "function", "function": {"name": "inspect_file"}},
    }
else:
    payload = {
        "model": "agent",
        "temperature": 0,
        "max_tokens": 96,
        "messages": [
            {"role": "user", "content": "Return a JSON object inspecting internal/chat/resolve.go at start_line 12 in read mode."},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "inspect_file", "strict": True, "schema": schema},
        },
    }

req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    usage = data.get("usage", {})
    ptok = int(usage.get("prompt_tokens") or 0)
    ctok = int(usage.get("completion_tokens") or 0)
    msg = data["choices"][0]["message"]
    if test_tools:
        tcs = msg.get("tool_calls") or []
        raw_args = tcs[0]["function"]["arguments"] if tcs else ""
    else:
        raw_args = msg.get("content") or ""
    obj = json.loads(raw_args)
    valid = (
        isinstance(obj.get("path"), str)
        and 3 <= len(obj["path"]) <= 64
        and bool(re.match(r"^[a-z0-9_./-]+$", obj["path"]))
        and isinstance(obj.get("start_line"), int)
        and 1 <= obj["start_line"] <= 500
        and obj.get("mode") in ("read", "stat")
    )
    note = json.dumps(obj, separators=(",", ":"))[:120]
    print(f"ok\t{ptok}\t{ctok}\t{str(valid).lower()}\t{note}")
except Exception as exc:
    print(f"err\t0\t0\tfalse\t{type(exc).__name__}:{str(exc)[:100]}")
PYEOF
)
  stop_server
  printf '%s\t%s\t%s\n' "$mtag" "$tmode" "$row" >> "$AGENT_TSV"
  echo "agent_check ($mtag, mode=$tmode, tools=$test_tools): $row"
}

if [ "$HAS_CHAT_TEMPLATE_FLAG" = 1 ]; then
  run_agent_check "qwen2.5-coder-1.5b" "$QWEN15" "auto"  4608 1
  run_agent_check "qwen2.5-coder-1.5b" "$QWEN15" "jinja" 4608 0
  run_agent_check "phi3-mini-3.8b"     "$PHI3"   "auto"  7800 0
  run_agent_check "phi3-mini-3.8b"     "$PHI3"   "jinja" 7800 0
  run_agent_check "gemma-3-4b-it"      "$GEMMA3" "auto"  8200 0
  run_agent_check "gemma-3-4b-it"      "$GEMMA3" "jinja" 8200 0
else
  run_agent_check "qwen2.5-coder-1.5b" "$QWEN15" "default" 4608 1
  run_agent_check "phi3-mini-3.8b"     "$PHI3"   "default" 7800 0
  run_agent_check "gemma-3-4b-it"      "$GEMMA3" "default" 8200 0
fi

# --- Grade & Summary ----------------------------------------------------------------------------------------------------
SUMMARY=$L/summary.md
VERDICT=$($PY - "$ABBA_TSV" "$AGENT_TSV" "$SUMMARY" "$HEAD_SHA" <<'PYEOF'
import csv, statistics, sys

abba_path, agent_path, summary_path, head_sha = sys.argv[1:5]
rows = list(csv.DictReader(open(abba_path), delimiter="\t"))
qrows = [r for r in rows if r["model"] == "qwen2.5-coder-1.5b"]

by_block = {}
for r in qrows:
    by_block.setdefault(r["block"], []).append(r)

ratios = {"cold_start_ms": [], "peak_rss_mib": [], "ttft_512_ms": [], "ttft_2048_ms": [], "decode_128_toks": [], "decode_2048_toks": []}
for blk, brows in sorted(by_block.items()):
    # ABBA block: pair 1 = (brows[0]=A, brows[1]=B), pair 2 = (brows[3]=A, brows[2]=B)
    if len(brows) == 4:
        pairs = [(brows[0], brows[1]), (brows[3], brows[2])]
        for a, b in pairs:
            for k in ratios:
                va, vb = float(a[k]), float(b[k])
                if vb > 0:
                    ratios[k].append(va / vb)

med = {k: (statistics.median(v) if v else 0.0) for k, v in ratios.items()}
dec128_r = med["decode_128_toks"]
dec2048_r = med["decode_2048_toks"]
cold_r = med["cold_start_ms"]

if dec128_r >= 0.90 and dec2048_r >= 0.90 and cold_r <= 1.10:
    band = "PASS_DEFAULT_CANDIDATE"
elif dec128_r >= 0.72 and dec2048_r >= 0.72 and cold_r <= 1.25:
    band = "CONFIRMS_TWO_TIER_POSTURE"
else:
    band = "PARKED_INVESTIGATE"

arows = list(csv.DictReader(open(agent_path), delimiter="\t"))
agent_ok = sum(1 for r in arows if r["schema_valid"] == "true")

with open(summary_path, "w") as out:
    out.write(f"# Metal Direct GGUF (`q4k`) vs. `.giw` (`int4`) & Agent Check Summary (`{head_sha}`)\n\n")
    out.write(f"- **Pre-registered band (`N2`):** `{band}` ({len(ratios['decode_128_toks'])} matched pairs)\n")
    out.write(f"- **Paired median ratios (`direct_q4k / giw_int4`):**\n")
    for k, val in med.items():
        out.write(f"  - `{k}`: `{val:.3f}x`\n")
    out.write(f"- **Agent schema-constrained checks (`N1`):** `{agent_ok}/{len(arows)}` schema-valid runs\n")

print(f"{band} (pairs={len(ratios['decode_128_toks'])} decode128={dec128_r:.3f}x decode2048={dec2048_r:.3f}x cold={cold_r:.3f}x agent_valid={agent_ok}/{len(arows)})")
PYEOF
)

echo "GAP_METAL_NIGHT summary written to $SUMMARY"
echo "GAP_METAL_NIGHT GRADE: $VERDICT"
