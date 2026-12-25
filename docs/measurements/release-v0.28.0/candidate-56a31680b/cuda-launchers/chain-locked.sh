#!/usr/bin/env bash
. "$(dirname "$0")/env.sh"
exec $D/bin/repotool timing-lock run --label "v0.28.0 release rows at 56a31680b (quick -full only; rerun after #2106, #2107)" -- bash "$(dirname "$0")/chain.sh"
