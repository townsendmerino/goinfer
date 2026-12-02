#!/usr/bin/env bash
# Regenerates testdata/qwen2_real_golden.json.gz, the reference for TestQwen2Real_gate.
#
# The reference forward is refforward (github.com/townsendmerino/refforward): a pure-Go float64
# implementation that shares no code with goinfer and is checked against Hugging Face transformers
# for each architecture it supports. Its output bits are the same on every CPU architecture, and it
# runs at a pinned version, so a regeneration changes the golden only when the checkpoint or the
# pinned version changes.
#
#     bash scripts/pin_qwen2_real.sh    # needs ~/models/qwen2.5-0.5b-instruct (safetensors); ~10 s
set -euo pipefail

REFFORWARD=github.com/townsendmerino/refforward/cmd/refforward@v0.2.0
CKPT=${GOINFER_QWEN2_REAL:-$HOME/models/qwen2.5-0.5b-instruct}
OUT=testdata/qwen2_real_golden.json.gz

cd "$(dirname "$0")/.."
# Token ids of "The capital of France is" under the Qwen2.5 tokenizer.
GOWORK=off go run "$REFFORWARD" \
	-ckpt "$CKPT" -prompt-ids 785,6722,315,9625,374 -n-new 6 -gz -out "$OUT" \
	-note 'Qwen2.5-0.5B-Instruct, prompt "The capital of France is"; refforward v0.2.0 float64'
