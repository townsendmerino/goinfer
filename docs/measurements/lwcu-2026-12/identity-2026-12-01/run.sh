#!/bin/bash
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH
cd ~/goinfer-bench/lwcu2-wt || exit 1
echo "start $(date '+%F %T %Z')"
python3 scripts/timing_lock.py run --shared --label lwcu2-identity-cuda -- /home/francis/goinfer-bench/lwcu2-2026-12-01/identity/gate identity -backend cuda -keep -logdir /home/francis/goinfer-bench/lwcu2-2026-12-01/identity/run -families bailing_hybrid,deepseek_v2,gpt2,granitemoehybrid,laguna,lfm2,llama4_text,mellum,phi3,qwen2_moe,qwen3_asr,qwen3_vl_moe,spark2_5,voxtral 0df3294dc 5b7596995
echo "=== EXIT $? $(date '+%F %T %Z')"
