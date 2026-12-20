#!/bin/bash
# IS-B6: llama.cpp v1.2.0's own converter, default --outtype (auto), from the HF checkpoints in ~/models.
set -uo pipefail
O=$HOME/models/is-b6-peers; C=$HOME/goinfer-work/is-b6/peers/llama.cpp/convert_hf_to_gguf.py; PY=$HOME/goinfer-work/is-b6/venv/bin/python
export TMPDIR=$HOME/goinfer-work/is-b6-tmp
for m in voxtral-mini-3b-2507 qwen3-asr-0.6b; do
  mkdir -p $O/$m-gguf
  echo "== $(date -Is) $m text"
  $PY $C $HOME/models/$m --outfile $O/$m-gguf/$m.gguf > $O/$m-gguf/convert-text.log 2>&1; echo "rc=$? $m text"
  echo "== $(date -Is) $m mmproj"
  $PY $C $HOME/models/$m --mmproj --outfile $O/$m-gguf/mmproj-$m.gguf > $O/$m-gguf/convert-mmproj.log 2>&1; echo "rc=$? $m mmproj"
done
echo "== $(date -Is) done"
