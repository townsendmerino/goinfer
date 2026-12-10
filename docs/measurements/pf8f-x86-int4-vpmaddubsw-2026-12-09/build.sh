#!/bin/bash
# build.sh B: the window's binaries, cross-built for linux/amd64 into B/bin (the timing machine has no Go; copy B/bin there).
# Untimed. B holds three trees, each unpacked from `git archive` of one commit:
#   B/goinfer     goinfer main
#   B/aikit-base  aikit at the commit the kernel branch starts from
#   B/aikit       the kernel branch
# goinfer's code is the same in every arm. Only the aikit it links moves, through a workspace file that adds one `use`
# line to go.work.example:
#   dec-base.test   no line: the aikit goinfer's go.mod pins          (the hash check's old build)
#   dec-main.test   use B/aikit-base                                  (arm A of the timed cells)
#   dec-final.test  use B/aikit                                       (arm K, and the hash check's new build)
# base.test and new.test are aikit's linalg test binary from the two aikit trees with the hash instrument added
# (aikit_hash_test.go.txt); *-noavx2.test the same built with -tags aikit_noavx2. One toolchain builds all of them
# (PF_TOOLCHAIN, default aikit's own toolchain line).
set -eu
B=$(cd "$1" && pwd)
D=$(cd "$(dirname "$0")" && pwd)
export GOTOOLCHAIN=${PF_TOOLCHAIN:-$(awk '$1 == "toolchain" {print $2}' "$B/aikit/go.mod")}
export GOFLAGS=-buildvcs=false GOOS=linux GOARCH=amd64
mkdir -p "$B/bin" "$B/tmp"; export TMPDIR=$B/tmp
echo "BUILD start $(date '+%Y-%m-%d %H:%M:%S %Z') $(cd "$B/aikit" && GOWORK=off go version)"

for t in aikit-base aikit; do
  o=$([ $t = aikit ] && echo new || echo base)
  cp "$D/aikit_hash_test.go.txt" "$B/$t/linalg/pfint4_hash_test.go"
  (cd "$B/$t/linalg" && GOWORK=off go test -c -o "$B/bin/$o.test" . && GOWORK=off go test -tags aikit_noavx2 -c -o "$B/bin/$o-noavx2.test" .)
done

cd "$B/goinfer"
cp "$D/pfaudit_test.go.txt" decoder/pfaudit_test.go
cp "$D/pfaudit_hash_test.go.txt" decoder/pfaudit_hash_test.go
cp go.work.example go.pin.work
{ cat go.work.example; echo; echo "use $B/aikit-base"; } > go.main.work
{ cat go.work.example; echo; echo "use $B/aikit"; } > go.final.work
for arm in pin:base main:main final:final; do
  w=${arm%%:*}; o=${arm##*:}
  export GOWORK=$B/goinfer/go.$w.work
  echo "dec-$o.test: aikit $(go list -m -f '{{.Version}} {{.Dir}}' github.com/townsendmerino/aikit/v2)"
  go test -c -tags goinfer_testhooks -o "$B/bin/dec-$o.test" ./decoder/
done
GOOS=linux GOARCH=amd64 GOWORK=$B/goinfer/go.pin.work go build -o "$B/bin/repotool" ./cmd/repotool
(command -v sha256sum >/dev/null && sha256sum "$B"/bin/* || shasum -a 256 "$B"/bin/*) | sed 's/^\(.\{16\}\)[0-9a-f]*/\1/'
echo "BUILD end $(date '+%H:%M:%S %Z')"
