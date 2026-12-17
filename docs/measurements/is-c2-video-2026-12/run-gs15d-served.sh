#!/usr/bin/env bash
# G-S15d, served (docs/completed/task-multimodal-support-2026-10.md, S15): one video request through ONE CUDA serve binary
# on Qwen2.5-VL-3B, once with the vision tower on the device (-vision-device auto) and once with it on the CPU
# (-vision-device cpu, the reference), the decoder on CUDA in both. Two requests per arm: the clip as a "video" part (its
# 8 PNG frames as data URIs, fps 2) and the same frames as an animated GIF (50 hundredths a frame, so 2 fps) in an
# image_url part. The rule, G-S2d's: identical replies, or a first differing token at a near-tie (the reference's
# p(other token) >= half its own top token's p). 32 greedy tokens, top-3 log-probabilities.
#
# Usage: run-gs15d-served.sh <serve binary> <out dir> <model dir> <frames dir> <python with Pillow>
# Example (an 8 GB RTX 2070 SUPER box): run-gs15d-served.sh /tmp/serve-cuda ~/goinfer-logs/is-c2/gs15d \
#   ~/models/qwen2.5-vl-3b ~/goinfer-logs/is-c2/real/frames ~/goinfer-work/is-c2-venv/bin/python
# The frames are written by scripts/s15_video_hf_reference.py real. Checkpoints come from ~/models, never the archive.
# GS15D_ARMS replaces the two arms (default "cpu auto": the reference first); "cpu cpu" is the run-to-run control, its
# second arm's files suffixed 2.
set -euo pipefail
BIN=$1 OUT=$2 MODEL=$3 FRAMES=$4 PY=$5
case "$MODEL" in /Volumes/*|/srv/models*) echo "$MODEL is the archive (CLAUDE.md)" >&2; exit 2;; esac
[ -x "$BIN" ] || { echo "no serve binary at $BIN" >&2; exit 2; }
mkdir -p "$OUT"
PORT=${GS15D_PORT:-18455}
"$PY" -I - "$FRAMES" "$OUT/clip.gif" <<'PYEOF'
import glob, sys
from PIL import Image
fr = [Image.open(p).convert("RGB") for p in sorted(glob.glob(sys.argv[1] + "/*.png"))]
fr[0].save(sys.argv[2], save_all=True, append_images=fr[1:], duration=500, loop=0)
PYEOF
read -r -a ARMS <<<"${GS15D_ARMS:-cpu auto}"
[ "${#ARMS[@]}" -eq 2 ] || { echo "GS15D_ARMS needs two arms: ${GS15D_ARMS:-}" >&2; exit 2; }
LABELS=("${ARMS[0]}" "${ARMS[1]}")
[ "${ARMS[0]}" = "${ARMS[1]}" ] && LABELS[1]="${ARMS[1]}2"
for i in 0 1; do
  dev=${ARMS[$i]} arm=${LABELS[$i]}
  echo "[$(date '+%H:%M:%S')] arm $arm (--backend cuda -vision-device $dev)"
  "$BIN" --model "$MODEL" --backend cuda -vision-device "$dev" --addr 127.0.0.1:$PORT >"$OUT/gs15d-$arm.log" 2>&1 </dev/null &
  pid=$!
  trap 'kill $pid 2>/dev/null' ERR EXIT
  for _ in $(seq 1 600); do
    curl -s -o /dev/null -w '%{http_code}' 127.0.0.1:$PORT/v1/models 2>/dev/null | grep -q 200 && break
    kill -0 $pid 2>/dev/null || { echo "serve exited; see $OUT/gs15d-$arm.log" >&2; exit 1; }
    sleep 1
  done
  grep -E "Qwen2.5-VL vision tower|decode path|prefill path" "$OUT/gs15d-$arm.log" | cut -c1-220 || true
  python3 - "$OUT" "$arm" "$PORT" "$FRAMES" <<'PYEOF'
import base64, glob, json, sys, time, urllib.request
out, arm, port, frames = sys.argv[1:5]
uri = lambda p, t: f"data:{t};base64," + base64.b64encode(open(p, "rb").read()).decode()
parts = {
    "video": {"type": "video", "video": [uri(p, "image/png") for p in sorted(glob.glob(frames + "/*.png"))], "fps": 2},
    "gif": {"type": "image_url", "image_url": {"url": uri(out + "/clip.gif", "image/gif")}},
}
for name, part in parts.items():
    body = {"messages": [{"role": "user", "content": [part, {"type": "text", "text": "Describe what happens in this video."}]}],
            "max_tokens": 32, "temperature": 0, "logprobs": True, "top_logprobs": 3}
    t = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    c = r["choices"][0]
    open(f"{out}/gs15d-reply-{name}-{arm}.txt", "w").write(c["message"]["content"])
    json.dump((c.get("logprobs") or {}).get("content") or [], open(f"{out}/gs15d-logprobs-{name}-{arm}.json", "w"))
    print(f"  {name} {arm} ({time.time() - t:.1f}s, {r['usage']['prompt_tokens']} prompt tokens): {c['message']['content'][:160]!r}")
PYEOF
  trap - ERR EXIT
  kill $pid; wait $pid 2>/dev/null || true; sleep 5
done
python3 - "$OUT" "${LABELS[0]}" "${LABELS[1]}" <<'PYEOF'
import json, math, sys
out, ra, da = sys.argv[1:4]
fail = 0
for name in ["video", "gif"]:
    ref = json.load(open(f"{out}/gs15d-logprobs-{name}-{ra}.json"))
    dev = json.load(open(f"{out}/gs15d-logprobs-{name}-{da}.json"))
    same = open(f"{out}/gs15d-reply-{name}-{ra}.txt").read() == open(f"{out}/gs15d-reply-{name}-{da}.txt").read()
    if same:
        print(f"G-S15d {name}: identical replies ({len(ref)} tokens): PASS")
        continue
    i = next(k for k in range(min(len(ref), len(dev))) if ref[k]["token"] != dev[k]["token"])
    top = math.exp(ref[i]["logprob"])
    other = next((math.exp(a["logprob"]) for a in ref[i]["top_logprobs"] if a["token"] == dev[i]["token"]), 0.0)
    tie = other >= top / 2
    print(f"G-S15d {name}: first difference at token {i}: reference {ref[i]['token']!r} p={top:.4f}, device {dev[i]['token']!r} p(ref)={other:.4f}: {'near-tie, PASS' if tie else 'FAIL'}")
    fail |= not tie
sys.exit(1 if fail else 0)
PYEOF
