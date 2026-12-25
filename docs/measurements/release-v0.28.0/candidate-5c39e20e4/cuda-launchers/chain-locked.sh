#!/usr/bin/env bash
. "$(dirname "$0")/env.sh"
exec $D/bin/repotool timing-lock run --label "v0.28.0 release rows at 5c39e20e4 (quick, parity; rerun after #2105)" -- bash "$(dirname "$0")/chain.sh"
