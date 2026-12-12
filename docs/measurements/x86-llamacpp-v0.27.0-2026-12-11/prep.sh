#!/bin/bash
# Prep, under the shared timing lock: build the candidate's server, record llama.cpp's identity, load each model once.
set -u
R=~/goinfer-bench/rel27-x86-peers; W=~/goinfer-bench/rel27-x86-peers-wt; L=~/mycode/peers/llama.cpp
export PATH=/usr/local/go/bin:$HOME/go/bin:$PATH TMPDIR=$HOME/goinfer-work/tmp
echo "prep start $(date -Iseconds)"
cd $W || exit 1
# The branch carries only the record directory; build from the candidate commit itself so the binary is stamped a932c0499, unmodified.
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "worktree has uncommitted tracked changes"; exit 1; }
[ -z "$(git diff --name-only a932c0499 HEAD -- . ':!docs/measurements/x86-llamacpp-v0.27.0-2026-12-11')" ] || { echo "branch differs from a932c0499 outside the record"; exit 1; }
git switch -q --detach a932c0499 || exit 1
go build -o $R/serve-a932c0499 ./cmd/serve; b=$?
git switch -q rel27-x86-peers || { echo "could not switch back to the branch"; exit 1; }
(( b == 0 )) || exit 1
go version -m $R/serve-a932c0499 > $R/serve-a932c0499.buildinfo; grep -E 'vcs.revision|vcs.modified|aikit' $R/serve-a932c0499.buildinfo
{
  echo "source tree: $(git -C $L log -1 --format='%H %cd')"
  echo "source tree status (tracked files): $(git -C $L status --porcelain --untracked-files=no | wc -l) changed"
  echo "--version:"; CUDA_VISIBLE_DEVICES=-1 $L/build/bin/llama-server --version 2>&1
  echo "files loaded (resolved), sha256, mtime:"
  for f in $L/build/bin/llama-server $(ldd $L/build/bin/llama-server | awk '/peers\/llama.cpp/{print $3}'); do
    g=$(readlink -f $f); echo "$(sha256sum $g | cut -c1-64) $(stat -c '%y' $g | cut -c1-19) $g"
  done
} > $R/llamacpp-identity.txt 2>&1
cat $R/llamacpp-identity.txt
python3 -u $R/banner.py $R/banners || exit 1
echo "prep end $(date -Iseconds)"
