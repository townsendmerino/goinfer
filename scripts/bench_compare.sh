#!/usr/bin/env bash
# bench_compare.sh — goinfer's OWN numbers only. NOT a peer comparison.
#
# ⚠ DO NOT USE THIS FOR PEER FIGURES. It measures goinfer with IN-PROCESS Go benchmarks
# (BenchmarkDecode et al) and does not drive any peer. Pasting its output beside a peer's
# server-measured number compares a kernel throughput against an end-to-end throughput — exactly
# how the retired "0.5B 476 vs 268 / 1.78x" claim was produced (docs/benchmarks.md B2, retired
# 2026-08-09). For a defensible comparison use scripts/bench_peer.py, which drives BOTH sides over
# HTTP, interleaved, with a restart between cells and sampling recorded on each.
#
# It measures goinfer's side: steady-state decode tok/s (BenchmarkDecode), a timed
# prefill (BenchmarkPrefillLong), cold-start wall clock to first token, and resident
# memory (phys_footprint on macOS, max-RSS on Linux). Every number it prints carries
# the goinfer commit + date + machine so it can be pasted into the table with
# provenance intact.
#
# Usage:
#   GOINFER_PREQUANT_GGUF=~/models/qwen2.5-coder-1.5b-instruct-q4_k_m.gguf \
#     scripts/bench_compare.sh
#
# Env:
#   GOINFER_PREQUANT_GGUF  model checkpoint for the Go benchmarks (a .giw or .gguf).
#                         Defaults to the in-repo 0.5B testdata GGUF if present.
#   GOINFER_PREFILL_LEN    prefill length for the TTFT/prefill bench (default 1024).
#   GOINFER_GPU            set to 1 to also run the -tags gpu residency BenchmarkDecode
#                         (needs a webgpu-capable build + an int8/int4 .giw).
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# A timed run: it holds the timing lock for its whole run, so it refuses beside another timed run and a night job
# cannot start over it (TE9). Under a holder (a night job) the lock is inherited and this re-exec is a no-op wait.
if [ -z "${BENCH_COMPARE_LOCKED:-}" ]; then
  tlbin="$(mktemp "${TMPDIR:-/tmp}/goinfer-repotool.XXXXXX")"
  go build -o "$tlbin" ./cmd/repotool || { rm -f "$tlbin"; exit 1; }
  BENCH_COMPARE_LOCKED=1 "$tlbin" timing-lock run --label bench_compare.sh -- bash "$ROOT/scripts/bench_compare.sh" "$@"
  rc=$?
  rm -f "$tlbin"
  exit "$rc"
fi

COMMIT="$(git rev-parse --short HEAD 2>/dev/null || echo '?')"
DATE="$(date -u +%Y-%m-%d)"
OS="$(uname -s)"
CPU="unknown"
case "$OS" in
  Darwin) CPU="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo Apple)" ;;
  Linux)  CPU="$(grep -m1 'model name' /proc/cpuinfo 2>/dev/null | sed 's/.*: //' || echo Linux)" ;;
esac

MODEL="${GOINFER_PREQUANT_GGUF:-testdata/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf}"
PREFILL_LEN="${GOINFER_PREFILL_LEN:-1024}"

echo "═══════════════════════════════════════════════════════════════════════"
echo " goinfer bench_compare — provenance for docs/benchmarks.md"
echo "   goinfer commit : $COMMIT"
echo "   date (UTC)     : $DATE"
echo "   machine        : $OS · $CPU"
echo "   model          : $MODEL"
echo "   NOTE: plug in, run 2–3×, take the median; record thermal state."
echo "═══════════════════════════════════════════════════════════════════════"

# A timed run must read its checkpoint from the local bench set, never from the archive. Both
# roots are checked because neither catches the other: /Volumes/ does not exist on Linux, and
# /srv/models is a LOCAL mount on the box that measures every CUDA row, so "benchmark from local
# disk" reads as permission for it. Reading the 5400 rpm SMR archive does not error -- it returns
# a plausible, wrong number. realpath, so a symlink from ~/models into the archive is caught too.
# Authority: docs/benchmarks.md, "Model storage".
REAL_MODEL="$(realpath "$MODEL" 2>/dev/null || echo "$MODEL")"
case "$REAL_MODEL" in
  /srv/models/*|/Volumes/*)
    echo "!! REFUSED: $MODEL resolves to $REAL_MODEL, which is on the ARCHIVE."
    echo "!! The archive is a 5400 rpm SMR disk and is a bench surface for neither machine."
    echo "!! A run off it measures that disk, not the engine, and does NOT error."
    echo "!! Copy to the local bench set first (models-pull <name>) and re-run."
    exit 2
    ;;
esac

if [ ! -e "$MODEL" ]; then
  echo "!! model not found: $MODEL — set GOINFER_PREQUANT_GGUF. Skipping Go benches."
else
  echo
  echo "── goinfer: steady-state decode tok/s (BenchmarkDecode) ──────────────"
  GOINFER_PREQUANT_GGUF="$MODEL" go test ./decoder -run '^$' \
    -bench '^BenchmarkDecode$' -benchtime 30x 2>/dev/null | grep -E 'Benchmark|tok/s' || \
    echo "  (BenchmarkDecode unavailable — check the model loads at int8int8)"

  echo
  echo "── goinfer: prefill tok/s @ ${PREFILL_LEN} tokens (BenchmarkPrefillLong) ──"
  GOINFER_PREQUANT_GGUF="$MODEL" GOINFER_PREFILL_LEN="$PREFILL_LEN" go test ./decoder -run '^$' \
    -bench '^BenchmarkPrefillLong$' -benchtime 3x 2>/dev/null | grep -E 'Benchmark|tok/s|canBatchN' || \
    echo "  (BenchmarkPrefillLong unavailable)"

  if [ "${GOINFER_GPU:-0}" = "1" ]; then
    echo
    echo "── goinfer: GPU residency decode (-tags gpu BenchmarkDecode) ─────────"
    GOINFER_PREQUANT_GGUF="$MODEL" go test -tags gpu ./decoder -run '^$' \
      -bench '^BenchmarkDecode$' -benchtime 30x 2>/dev/null | grep -E 'Benchmark|tok/s' || \
      echo "  (GPU bench unavailable — needs a webgpu build + resident-eligible .giw)"
  fi

  echo
  echo "── goinfer: cold start → first token (wall clock) + resident memory ──"
  # Build the demo once, then time a one-token generation from cold (process start
  # to first token) and capture peak resident memory the OS-appropriate way.
  # The binary is built into a directory of this run's own: a fixed name under /tmp is one another user can put a file at.
  BIN_DIR="$(mktemp -d)"
  trap 'rm -rf "$BIN_DIR"' EXIT
  CHAT_BIN="$BIN_DIR/goinfer_chat"
  go build -o "$CHAT_BIN" ./demo/chat 2>/dev/null
  if [ -x "$CHAT_BIN" ]; then
    if [ "$OS" = "Darwin" ]; then
      # macOS: /usr/bin/time -l reports "maximum resident set size" (phys_footprint-class)
      /usr/bin/time -l "$CHAT_BIN" --model "$MODEL" --max-tokens 1 --prompt "hi" 2>&1 \
        | grep -iE 'real|maximum resident' || echo "  (timing unavailable)"
    else
      # Linux: GNU time -v reports "Maximum resident set size (kbytes)"
      /usr/bin/time -v "$CHAT_BIN" --model "$MODEL" --max-tokens 1 --prompt "hi" 2>&1 \
        | grep -iE 'Elapsed \(wall|Maximum resident' || echo "  (install GNU time, or use the demo's own timing)"
    fi
  else
    echo "  (demo/chat build failed — adjust flags for your demo entrypoint)"
  fi
fi

cat <<'PEERS'

═══════════════════════════════════════════════════════════════════════
 NO PEER COMMANDS HERE, on purpose. The figures above are in-process benchmarks of
 goinfer's own kernels. A peer's own tool (ollama run --verbose, llama-bench) measures
 something else, so a number from it set beside these is not a comparison.

 For a comparison run scripts/bench_peer.py, which drives BOTH engines over HTTP,
 interleaved, with a restart between cells and the same weights on both sides:

   GOINFER_SERVE_CPU=<serve binary> OLLAMA_BIN=<ollama> BENCH_BACKENDS=cpu \
     BENCH_DEPTHS=none BENCH_MODELS=1.5B BENCH_ENGINES=goinfer,ollama \
     python3 scripts/bench_peer.py results.json

 A number enters docs/benchmarks.md only if both engines ran the SAME checkpoint at the
 SAME quant on the SAME machine (docs/benchmarks.md, Methodology). When in doubt, re-measure.
═══════════════════════════════════════════════════════════════════════
PEERS
