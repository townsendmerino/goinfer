//go:build realckpt

package decoder

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

// TestInkling2Real_dump runs the real Inkling-2-Mini GGUF (GOINFER_INKLING2_GGUF) over a prompt of token ids
// (GOINFER_INKLING2_IDS, comma-separated) at int8, token by token, and writes every visit's output at every position to
// GOINFER_INKLING2_OUT/visits.bin ([position][visit][hidden] float32, after a little-endian int64 header of the three
// sizes) and the greedy continuation (GOINFER_INKLING2_GREEDY tokens) to greedy.txt. scripts/inkling2/compare_real.py
// differences it against llama.cpp's per-slot dump of the same prompt. Skips without the checkpoint.
func TestInkling2Real_dump(t *testing.T) {
	path, out := os.Getenv("GOINFER_INKLING2_GGUF"), os.Getenv("GOINFER_INKLING2_OUT")
	if path == "" || out == "" {
		t.Skip("GOINFER_INKLING2_GGUF and GOINFER_INKLING2_OUT unset")
	}
	var ids []int
	for _, s := range strings.Split(os.Getenv("GOINFER_INKLING2_IDS"), ",") {
		id, err := strconv.Atoi(strings.TrimSpace(s))
		if err != nil {
			t.Fatalf("GOINFER_INKLING2_IDS: %v", err)
		}
		ids = append(ids, id)
	}
	nGreedy, _ := strconv.Atoi(os.Getenv("GOINFER_INKLING2_GREEDY"))
	quant := os.Getenv("GOINFER_INKLING2_QUANT")
	if quant == "" {
		quant = "int8"
	}
	t0 := time.Now()
	m, err := Load(path, Options{Quant: quant, DirectLoad: true})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	fmt.Fprintf(os.Stderr, "inkling2 real: loaded %s at %s in %v\n", filepath.Base(path), quant, time.Since(t0).Round(time.Second))
	a := m.w.Arch
	visits := make([]int, a.NumLayers)
	for i := range visits {
		visits[i] = i
	}
	f, err := os.Create(filepath.Join(out, "visits.bin"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	binary.Write(f, binary.LittleEndian, [3]int64{int64(len(ids)), int64(a.NumLayers), int64(a.HiddenDim)})
	cache := m.NewCache(len(ids) + nGreedy + 1)
	var logits []float32
	for p, id := range ids {
		tp := time.Now()
		var hidden [][]float32
		logits, hidden, err = m.ForwardCapture(id, cache, visits)
		if err != nil {
			t.Fatalf("position %d: %v", p, err)
		}
		for _, h := range hidden {
			binary.Write(f, binary.LittleEndian, h)
		}
		fmt.Fprintf(os.Stderr, "inkling2 real: prompt position %d/%d in %v (elapsed %v)\n", p+1, len(ids), time.Since(tp).Round(time.Millisecond), time.Since(t0).Round(time.Second))
	}
	lf, err := os.Create(filepath.Join(out, "logits_last.bin"))
	if err != nil {
		t.Fatal(err)
	}
	binary.Write(lf, binary.LittleEndian, logits)
	lf.Close()
	var greedy []string
	for s := range nGreedy {
		next := sampling.Argmax(logits)
		greedy = append(greedy, strconv.Itoa(next))
		if logits, err = m.forward(next, cache); err != nil {
			t.Fatalf("greedy step %d: %v", s, err)
		}
		if math.IsNaN(float64(logits[0])) {
			t.Fatalf("greedy step %d: NaN logits", s)
		}
	}
	if err := os.WriteFile(filepath.Join(out, "greedy.txt"), []byte(strings.Join(greedy, " ")+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	fmt.Fprintf(os.Stderr, "inkling2 real: GREEDY %s (total %v)\n", strings.Join(greedy, " "), time.Since(t0).Round(time.Second))
}

// TestInkling2Real_nativeRowsMatchTheFile takes, from the real UD-Q2_K_XL GGUF (GOINFER_INKLING2_GGUF), the first expert
// tensor of each native kind the file stores and holds three rows of it, wrapped as Options.NativeExperts wraps them, to the
// reference: every value equals embed's dequantization of the same row, and the matmul output equals the f32 dot of that
// row in the fixed lane order (element k into lane k mod 8, lanes summed as ((0+4)+(2+6))+((1+5)+(3+7))) times the output
// scale. Skips without the checkpoint; fails on a file that lacks one of the seven kinds.
func TestInkling2Real_nativeRowsMatchTheFile(t *testing.T) {
	path := os.Getenv("GOINFER_INKLING2_GGUF")
	if path == "" {
		t.Skip("GOINFER_INKLING2_GGUF not set")
	}
	g, err := gguf.OpenGGUFMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	seen := map[string]string{}
	names := g.Names()
	slices.Sort(names)
	for _, name := range names {
		if !strings.Contains(name, "_exps.weight") {
			continue
		}
		if _, typ, _, ok, err := g.LowBitRaw(name); err != nil {
			t.Fatal(err)
		} else if ok && seen[typ] == "" {
			seen[typ] = name
		}
	}
	for _, typ := range []string{"Q2_0", "MXFP4", "NVFP4", "IQ1_S", "IQ2_XXS", "IQ2_XS", "IQ2_S"} {
		name := seen[typ]
		if name == "" {
			t.Fatalf("%s holds no %s expert tensor", filepath.Base(path), typ)
		}
		dims, _, raw, _, _ := g.LowBitRaw(name)
		in, out, nExp := dims[0], dims[1], dims[2]
		kind := linalg.Kind(strings.ToLower(typ))
		rb, _ := linalg.GGMLRowBytes(kind, in)
		_, deq, err := g.RowDequantizer(name)
		if err != nil {
			t.Fatal(err)
		}
		e := nExp / 2
		const s = float32(0.8125)
		w, err := linalg.WrapGGML(kind, raw[e*out*rb:(e+1)*out*rb], out, in, s)
		if err != nil {
			t.Fatal(err)
		}
		a := make([]float32, in)
		for i := range a {
			a[i] = float32(math.Sin(float64(i)*0.61 + 0.3))
		}
		dst := make([]float32, out)
		w.MatmulBTInto(&linalg.Workspace{}, a, dst, 1)
		ref, got := make([]float32, in), make([]float32, in)
		for _, r := range []int{0, out / 2, out - 1} {
			if err := deq((e*out+r)*in, ref); err != nil {
				t.Fatal(err)
			}
			w.Row(r, got)
			for j := range ref {
				if want := ref[j] * s; math.Float32bits(got[j]) != math.Float32bits(want) {
					t.Fatalf("%s %s expert %d row %d [%d] = %v, the reference %v", typ, name, e, r, j, got[j], want)
				}
			}
			var l [8]float32
			for k := range ref {
				l[k%8] = l[k%8] + float32(ref[k]*a[k])
			}
			want := (((l[0] + l[4]) + (l[2] + l[6])) + ((l[1] + l[5]) + (l[3] + l[7]))) * s
			if math.Float32bits(dst[r]) != math.Float32bits(want) {
				t.Fatalf("%s %s expert %d row %d: matmul %v, the reference %v", typ, name, e, r, dst[r], want)
			}
		}
		t.Logf("%s: %s expert %d rows 0, %d, %d of %d x %d match the reference", typ, name, e, out/2, out-1, out, in)
	}
}
