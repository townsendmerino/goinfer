#!/usr/bin/env bash
. "$(dirname "$0")/env.sh"
exec $D/bin/repotool timing-lock run --label "v0.28.0 release rows at 2675f6b7d (quick, parity, gpu, towers, sde)" -- bash "$(dirname "$0")/chain.sh"
