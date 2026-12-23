#!/usr/bin/env bash
#
# readme_smoke.sh — run the README's install/run commands the way a stranger would.
#
# WHY THIS EXISTS. A cold-user run against v0.16.0 (docs/measurements/cold-user-2026-09-06.md)
# found the README documenting a binary the release did not ship (`goinfer-serve`, used as a
# runnable command three times) and an install line that fetches a module but cannot build
# against it (`go get github.com/townsendmerino/goinfer` → four `missing go.sum entry` errors).
# Both are the kind of defect that is invisible from inside a clone: the repo is on disk, the
# workspace resolves everything, and every command in the README "works" for the person who
# wrote it.
#
# So this runs them the way the reader does: in an EMPTY directory, OUTSIDE the repo, with
# GOWORK=off so no workspace can paper over a missing module, resolving from the module proxy.
#
# WHAT IT RUNS. Every fenced bash block line marked `<!-- smoke -->` in the README. The marker is
# opt-in rather than "every code block" on purpose — the README also shows commands that need a
# multi-gigabyte model, a GPU, or a running server, and a gate that cannot run offline in CI is a
# gate that gets disabled. `<!-- smoke-help -->` marks a line whose FLAGS are checked against
# `--help` without executing it (for commands that need a real model).
set -uo pipefail

README="${1:-README.md}"
[ -f "$README" ] || { echo "readme-smoke: no $README"; exit 2; }
ROOT="$(cd "$(dirname "$README")" && pwd)"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
export GOWORK=off GOBIN="$WORK/bin" GOFLAGS=
mkdir -p "$GOBIN"

# A throwaway module, because that is the situation a reader is in: `go get` refuses to run
# outside one ("go get is no longer supported outside a module"), and a README line that only
# works in a directory the reader does not have is the same defect class as the missing binary.
( cd "$WORK" && go mod init readmesmoke >/dev/null 2>&1 ) || true

# run_with_timeout SECS CMD...: CMD's exit status, or 124 when it is killed after SECS (timeout(1)'s
# convention). Uses timeout or gtimeout when present; a stock macOS has neither.
run_with_timeout() {
	local secs="$1"; shift
	if command -v timeout >/dev/null 2>&1; then timeout "$secs" "$@"; return; fi
	if command -v gtimeout >/dev/null 2>&1; then gtimeout "$secs" "$@"; return; fi
	local mark="$WORK/timed-out.$$.$RANDOM" pid dog rc
	"$@" &
	pid=$!
	( sleep "$secs" && { pkill -TERM -P "$pid"; kill -TERM "$pid" && : >"$mark"; } ) </dev/null >/dev/null 2>&1 &
	dog=$!
	wait "$pid"; rc=$?
	kill "$dog" 2>/dev/null; wait "$dog" 2>/dev/null
	if [ -e "$mark" ]; then rm -f "$mark"; return 124; fi
	return "$rc"
}

fail=0
ran=0
# Pull the line AFTER each marker out of the fenced blocks.
CMDS=(); while IFS= read -r l; do CMDS+=("$l"); done < <(grep -A 1 -- '<!-- smoke -->' "$README" | grep -vE '^(--|.*<!-- smoke)' | sed '/^$/d')
HELPCMDS=(); while IFS= read -r l; do HELPCMDS+=("$l"); done < <(grep -A 1 -- '<!-- smoke-help -->' "$README" | grep -vE '^(--|.*<!-- smoke)' | sed '/^$/d')

if [ "${#CMDS[@]}" -eq 0 ]; then
	echo "readme-smoke: NO <!-- smoke --> commands found — this gate would pass having checked"
	echo "              nothing, which is the failure mode it exists to prevent. Mark at least one."
	exit 1
fi

head_replace=0
strip_goinfer_latest() {
	sed -E 's#(github\.com/townsendmerino/goinfer(/[^[:space:]]*)?)@latest#\1#g' <<<"$1"
}

for c in "${CMDS[@]}"; do
	echo "==> $c"
	run_c="$c"
	if [ "$head_replace" = 1 ] && [[ "$run_c" == "go get "* ]]; then
		run_c="$(strip_goinfer_latest "$run_c")"
	fi
	if ! out=$( cd "$WORK" && eval "$run_c" 2>&1 ); then
		# Between releases, README may name a subpackage added at HEAD after the last published tag
		# (e.g. infer before the next release cut). Fall back to replacing the root module with $ROOT
		# ONLY when every missing package actually exists in $ROOT; go build below still fails on a
		# bare-module go get that omits package-level go.sum resolution.
		missing_pkgs=$(echo "$out" | sed -nE 's#.*does not contain package github\.com/townsendmerino/goinfer/([^[:space:]]+).*#\1#p')
		all_in_head=0
		if [ -n "$missing_pkgs" ] && [[ "$c" == "go get "* ]]; then
			all_in_head=1
			for mp in $missing_pkgs; do
				if ! compgen -G "$ROOT/$mp/*.go" >/dev/null; then
					all_in_head=0
				fi
			done
		fi
		if [ "$all_in_head" = 1 ]; then
			echo "    (package added after @latest tag; verifying go.sum resolution against HEAD)"
			head_replace=1
			run_c="$(strip_goinfer_latest "$c")"
			( cd "$WORK" && go mod edit -replace "github.com/townsendmerino/goinfer=$ROOT" && eval "$run_c" ) \
				|| { echo "    FAILED (exit $?)"; fail=1; }
		else
			echo "$out" | sed 's/^/    /'
			echo "    FAILED"
			fail=1
		fi
	else
		[ -n "$out" ] && echo "$out" | sed 's/^/    /'
	fi
	ran=$((ran + 1))
done

# M-45 (docs/audit-2026-09-10.md): the smoke-help flag-parity check below used to test whichever
# `serve` binary the <!-- smoke --> commands happened to install into $GOBIN — which is always the
# PUBLISHED @latest module (README.md's own `go install .../cmd/serve@latest` line), never this
# checkout. That means a README line documenting a flag added at HEAD read red until the next tag
# landed (a gate "red by design" is one people learn to ignore), and a flag REMOVED at HEAD read
# green right up until publish, then failed only after the fact. Build from the actual checkout
# ($ROOT, not $WORK — $WORK is deliberately an empty dir simulating a stranger with no checkout,
# the scenario every OTHER check in this script still needs; only this one flag-parity check wants
# HEAD) and overwrite whatever $GOBIN/serve the @latest install above produced, so the flag check
# always tests what is actually being committed, not what was last published. Native
# linux/amd64 only — matching this repo's own root `go build ./...` CI job, not a
# cross-compile matrix: a platform-specific compile break belongs to a different gate's job, not
# README-flag-accuracy testing.
if [ "${#HELPCMDS[@]}" -gt 0 ]; then
	echo "==> building serve from this checkout (HEAD, not @latest) for the flag-parity check"
	if ! ( cd "$ROOT" && GOWORK=off go build -o "$GOBIN/serve" ./cmd/serve 2>&1 | sed 's/^/    /'; exit "${PIPESTATUS[0]}" ); then
		echo "    FAILED to build serve from HEAD — cannot check flag parity against it"; fail=1
	fi
	if [ -x "$GOBIN/serve" ]; then
		# Captured ONCE to a file, not re-piped into grep -q per flag inside the loop below.
		# Found while verifying M-45: with pipefail set (line 21), grep -q exits the instant it
		# finds a match, and if that happens EARLY in a long --help dump, the still-writing
		# `serve --help` producer can get SIGPIPE'd — whose non-zero exit status then becomes
		# the PIPELINE's status under pipefail, even though grep itself matched. Reproduced with
		# -backend (early alphabetically, so grep -q returns almost immediately): it reported
		# "FLAG NOT IN --help" on every run despite genuinely being in the output — flags later in
		# the alphabet (-model, -stream-weights) never hit it, because by the time grep found
		# them the producer had already finished writing. Grepping a FILE has no producer process
		# to SIGPIPE, so the race cannot happen.
		HELPTEXT="$WORK/serve-help.txt"
		"$GOBIN/serve" --help >"$HELPTEXT" 2>&1
		for c in "${HELPCMDS[@]}"; do
			echo "==> (flags only) $c"
			for f in $(echo "$c" | grep -oE '(^| )-[a-zA-Z][-a-zA-Z0-9]*' | tr -d ' '); do
				if ! grep -qE -- "  $f([^[:alnum:]_]|\$)|^ *$f " "$HELPTEXT"; then
					echo "    FLAG NOT IN --help: $f"; fail=1
				fi
			done
			# ... and every VALUE it gives must parse (audit-2026-09-10 G-13(f)). A flag that exists with
			# a value the binary rejects is the same dead end for the reader: M-47's -weight-cache 6GiB
			# died with "invalid value" and a 39-flag usage dump. Only serve lines, whose arguments are
			# all flags, are parsed this way; -h ends the parse, and the timeout keeps a line that
			# somehow runs anyway from hanging the gate.
			read -r -a tok <<<"$c"
			if [[ "${tok[0]}" == *serve ]]; then
				out=$(run_with_timeout 20 "$GOBIN/serve" "${tok[@]:1}" -h 2>&1)
				if echo "$out" | grep -q "invalid value"; then
					echo "    VALUE DOES NOT PARSE: $(echo "$out" | grep -m1 'invalid value')"; fail=1
				fi
			fi
			ran=$((ran + 1))
		done
	else
		echo "readme-smoke: INCONCLUSIVE — smoke-help lines present but no serve binary from HEAD"
		echo "              exists (the build above failed), so their flags could not be checked."
		fail=1
	fi
fi

# RESOLVE EVERY MODEL REFERENCE THE README NAMES, against the registry or HF — metadata only, no
# download. R7 (docs/measurements/cold-user-2026-09-06-nobara-pc.md): the README named
# "qwen3.5-35b-a3b" as its size-class example with no owner/repo behind it anywhere, and
# `goinfer-chat models`'s curated list did not go anywhere near that size — a cold user could not
# find ANY checkpoint actually big enough to need `-stream-weights`/`-moe-cache-experts`. A gate
# that only ran `<!-- smoke -->` commands would not have caught this: `pull demo:35b` failing is
# not something any smoke-marked line does, because the README never told anyone to run it — the
# defect was the ABSENCE of a working example, which only a check that tries to RESOLVE what the
# prose names would catch.
MODELCMDS=(); while IFS= read -r l; do MODELCMDS+=("$l"); done < <(grep -A 1 -- '<!-- smoke-model -->' "$README" | grep -vE '^(--|.*<!-- smoke)' | sed '/^$/d')
if [ "${#MODELCMDS[@]}" -gt 0 ]; then
	echo "==> installing goinfer-chat, for registry short-name resolution"
	( cd "$WORK" && GOFLAGS= go install github.com/townsendmerino/goinfer/demo/chat@latest ) \
		|| { echo "    could not install demo/chat — registry short-name checks below will fail closed"; }
	registry=""
	if [ -x "$GOBIN/chat" ]; then
		registry="$("$GOBIN/chat" models 2>&1)"
		# G1 (docs/completed/task-gpu-paths-2026-09.md): the pure-Go `go install .../demo/chat@latest` path
		# from the README must at least answer --version — the release-workflow assertions cover
		# the shipped binaries, this covers the path a reader actually runs.
		echo "==> goinfer-chat --version (go install .../demo/chat@latest)"
		if ! ver="$("$GOBIN/chat" --version 2>&1)"; then
			echo "    FAILED: $ver"; fail=1
		else
			echo "$ver" | sed 's/^/    /'
		fi
	fi

	for c in "${MODELCMDS[@]}"; do
		echo "==> (resolve only) $c"
		# Pull the reference argument off a `pull <ref>` or `--model <ref>` invocation — the token
		# after either, stripped of any trailing shell comment.
		ref=$(echo "$c" | sed -E 's/^(.*[^[:alnum:]_])?(pull|--model)[[:space:]]+//' | sed -E 's/[[:space:]]+#.*$//' | awk '{print $1}')
		if [ -z "$ref" ]; then
			echo "    could not extract a model reference from this line"; fail=1
			ran=$((ran + 1)); continue
		fi
		case "$ref" in
		demo:*)
			tier="${ref#demo:}"
			if ! python3 -c "import json,sys; d=json.load(open('pull/curated.json')); sys.exit(0 if '$tier' in d['tiers'] else 1)" 2>/dev/null; then
				echo "    demo tier \"$tier\" not in pull/curated.json"; fail=1
			fi
			;;
		*/*)
			# owner/repo[:quant] or owner/repo:file.gguf — an explicit HF reference. Metadata only:
			# the models API, not resolve/ (which would start a download).
			repo="${ref%%:*}"
			code=$(curl -s -o /dev/null -w '%{http_code}' "https://huggingface.co/api/models/$repo")
			if [ "$code" != "200" ]; then
				echo "    https://huggingface.co/api/models/$repo -> HTTP $code (not found)"; fail=1
			fi
			;;
		*)
			# A bare registry short name — must appear in `goinfer-chat models`'s own output, so
			# this check reads the exact list `pull <name>` resolves against, not a second one
			# that could drift from it.
			if [ -z "$registry" ]; then
				echo "    no goinfer-chat binary to check the registry against"; fail=1
			elif ! echo "$registry" | grep -qE "^  $ref([[:space:]]|\$)"; then
				echo "    \"$ref\" is not in \`goinfer-chat models\`'s registry"; fail=1
			fi
			;;
		esac
		ran=$((ran + 1))
	done
fi

# EVERY FILE THE README CITES MUST EXIST. R12 (docs/measurements/cold-user-2026-09-06-nobara-pc.md):
# the front page makes numeric claims ("25 s vs 33 s", "192.8 tok/s") each pinned to a
# measurement file by a markdown link — the citation IS the claim's evidence, and a renamed or
# deleted file turns a measured number back into an assertion with nothing behind it. Extracts
# every `[...](path)` link whose path starts with `docs/` (repo-relative; http(s) links are a
# different, external claim and out of scope here) and asserts the target exists in the checkout
# this script itself was invoked from — not the empty $WORK dir, since these are repo docs, not
# something a `go get` installs.
echo "==> every docs/ link the README cites exists"
CITED=(); while IFS= read -r l; do CITED+=("$l"); done < <(grep -oE '\]\(docs/[^)]+\)' "$README" | sed -E 's/^\]\(//; s/\)$//; s/#.*$//' | sort -u)
if [ "${#CITED[@]}" -eq 0 ]; then
	echo "    no docs/ citations found — this check would pass having verified nothing"; fail=1
else
	for f in "${CITED[@]}"; do
		if [ ! -e "$ROOT/$f" ]; then
			echo "    README cites $f, which does not exist"; fail=1
		fi
	done
	echo "    checked ${#CITED[@]} citation(s)"
fi
ran=$((ran + 1))

# BUILD AGAINST WHAT THE INSTALL LINES INSTALLED. This is the check that actually catches the
# v0.16.0 defect, and the first version of this script did NOT have it — it ran each command and
# checked the exit code, which passes, because `go get github.com/townsendmerino/goinfer`
# SUCCEEDS. The failure the cold-user run hit was at BUILD time:
#
#   missing go.sum entry for module providing package github.com/townsendmerino/aikit/embed
#   (imported by github.com/townsendmerino/goinfer/decoder)
#
# A gate that runs the documented command and stops there cannot see that, and this one was
# proven unable to: with the old install line restored, it still went green. Building a trivial
# importer is what makes "the README's install line works" a claim about the reader's outcome
# rather than about the command's exit status.
if [ -f "$WORK/go.mod" ]; then
	echo "==> build a trivial importer against the installed packages"
	cat > "$WORK/smoke_import.go" <<'GO'
package main

import (
	"fmt"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/infer"
	"github.com/townsendmerino/goinfer/server"
)

func main() { fmt.Println(decoder.Options{}, infer.Options{}, server.Transport(nil)) }
GO
	if ! ( cd "$WORK" && go build -o /dev/null . 2>&1 | sed 's/^/    /' ; exit "${PIPESTATUS[0]}" ); then
		echo "    FAILED — the README's install line fetches a module you cannot build against"
		fail=1
	fi
	ran=$((ran + 1))

	echo "==> build the README's opening Go example"
	mkdir -p "$WORK/hero"
	python3 - "$README" "$WORK/hero/main.go" <<'PYHERO'
import re, sys
txt = open(sys.argv[1]).read()
m = re.search(r"```go\n(.*?)\n```", txt, re.S)
if not m:
    sys.exit(1)
open(sys.argv[2], "w").write(m.group(1) + "\n")
PYHERO
	if ! ( cd "$WORK" && go build -o /dev/null ./hero 2>&1 | sed 's/^/    /' ; exit "${PIPESTATUS[0]}" ); then
		echo "    FAILED — the README's opening Go block does not compile"
		fail=1
	fi
	ran=$((ran + 1))
fi

# The example the README links must compile. It is the stopgap for scenario C's "no library
# example exists", and an example that does not build is worse than none.
echo "==> go vet ./apps/examples/..."
( cd "$ROOT" && GOWORK=off go vet ./apps/examples/... ) || { echo "    FAILED"; fail=1; }
ran=$((ran + 1))

if [ "$fail" != 0 ]; then
	echo "VERDICT: FAIL — readme-smoke ran $ran check(s), at least one failed"
	exit 1
fi
echo "VERDICT: PASS — readme-smoke ran $ran check(s) from an empty dir with GOWORK=off"
