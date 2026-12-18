#!/bin/bash
# each plant: file|python-replace-old|new ; run the matchesCPU test, expect FAIL
cd ~/mycode/goinfer/.claude/worktrees/is-p52-wt
F=backend/cuda/internal/towers/qwenasr_encoder.go; cp $F $HOME/goinfer-work/is-p52/enc.go.keep
t() { (cd backend/cuda && go test -tags "cuda goinfer_testhooks" -v -count=1 -timeout 3m -run "$1" ./internal/towers 2>&1 | grep -v 'stay on the CPU'); }
plant() { python3 - "$F" "$2" "$3" <<'P'
import sys
p,a,b=sys.argv[1:]; s=open(p).read(); assert s.count(a)==1,(a,s.count(a)); open(p,'w').write(s.replace(a,b))
P
echo "== plant: $1"; t "TestQwenASRTower_matchesCPU" | grep -E 'cosine|^(---|#)|\.go' | grep -E 'under|---|undefined|declared' ; cp $HOME/goinfer-work/is-p52/enc.go.keep $F; }
echo "== clean"; t "QwenASR" | grep -E '^(---|ok|FAIL)|_test.go.*(failed|not|still)'
plant "no positions" 'o.addVec(out, f.pos, rows*D)' 'o.addVec(out, f.pos, 1)'
plant "every batch reads the first chunks" 'src.At(4*lo*chunk)' 'src.At(0*lo)'
plant "no GELU after the convolutions" 't.gelu(f.img[i], rows*C)' 't.gelu(f.img[i], 1)'
plant "no GELU in the projector" 't.gelu(tmp, n*c.DModel)' 't.gelu(tmp, 1)'
plant "flatten with H and W swapped" 'Arg(in), Arg(f.flat), i32(int32(H)), i32(int32(W))' 'Arg(in), Arg(f.flat), i32(int32(W)), i32(int32(H))'
plant "im2col H stride off by a row" 'H*W*C, W*C, C' 'H*W*C, C, W*C'
echo "== restored"; t "QwenASR" | grep -E '^(---|ok|FAIL)'
