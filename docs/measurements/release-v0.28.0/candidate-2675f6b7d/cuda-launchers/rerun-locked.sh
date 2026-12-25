#!/usr/bin/env bash
. "$(dirname "$0")/env.sh"
exec $D/bin/repotool timing-lock run --wait 7200 --label "v0.28.0 release reds at 2675f6b7d, each alone (evidence)" -- bash "$(dirname "$0")/run-reruns.sh"
