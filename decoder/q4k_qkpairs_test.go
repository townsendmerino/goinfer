package decoder

import (
	"bytes"
	"os"
	"slices"
	"testing"
)

// qkPairModels loads the two-layer Q4_K llama .gguf twice: as a direct CPU load, whose q/k stay in the file's order, and
// from bytes, which copies them into half-split order. Both attend with a softer scale: at the fixture's own, the softmax
// is so near one-hot that a wrong score would not show.
func qkPairModels(t *testing.T, kv string) (pairs, split *Model) {
	t.Helper()
	p := q4kGGUF(t, t.TempDir(), 2)
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatal(err)
	}
	opts := Options{Backend: "cpu", Quant: "q4k", DirectLoad: true, KVPrecision: kv}
	if pairs, err = Load(p, opts); err != nil {
		t.Fatal(err)
	}
	if split, err = LoadGGUFBytes(raw, opts); err != nil {
		t.Fatal(err)
	}
	for _, m := range []*Model{pairs, split} {
		t.Cleanup(func() { m.Close() })
		m.w.Arch.AttnScale /= 64
		m.prog = buildProgram(m.w.Arch, m.w.HasExperts)
	}
	if !pairs.w.Arch.QKPairs || !pairs.w.Arch.RoPEInterleave || split.w.Arch.QKPairs || split.w.Arch.RoPEInterleave {
		t.Fatalf("pair order: direct load %v, load from bytes %v; want true, false", pairs.w.Arch.QKPairs, split.w.Arch.QKPairs)
	}
	return pairs, split
}

// qkPairLogits is the logits of 16 tokens fed one at a time.
func qkPairLogits(t *testing.T, m *Model) [][]float32 {
	t.Helper()
	c := m.NewCache(16)
	var out [][]float32
	for p := range 16 {
		lg, err := m.forward(3+(37*p)%60, c)
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, slices.Clone(lg))
	}
	return out
}

// TestQ4KDirectLoad_qkZeroCopyBitIdentical: q/k left in the file's order and rotated pairwise give the logits of the
// half-split copy bit for bit at positions 0 to 15, at each K/V precision, one token at a time and as a batched prefill.
// The same rows under the wrong rotation do not, past position 0, which rotates nothing.
func TestQ4KDirectLoad_qkZeroCopyBitIdentical(t *testing.T) {
	for _, kv := range []string{"f32", "f16", "i8"} {
		t.Run(kv, func(t *testing.T) {
			pairs, split := qkPairModels(t, kv)
			got, want := qkPairLogits(t, pairs), qkPairLogits(t, split)
			for p := range want {
				if !sameBits(got[p], want[p]) {
					t.Errorf("position %d: logits differ from the half-split load's", p)
				}
			}
			prompt := []int{3, 14, 15, 9, 26, 5, 35, 8, 41, 2, 59, 33}
			if a, b := greedyTokens(t, pairs, prompt, 8), greedyTokens(t, split, prompt, 8); !slices.Equal(a, b) {
				t.Errorf("greedy tokens after a prefill: %v, half-split %v", a, b)
			}

			pairs.w.Arch.RoPEInterleave = false
			pairs.prog = buildProgram(pairs.w.Arch, pairs.w.HasExperts)
			wrong := qkPairLogits(t, pairs)
			differ := 0
			for p := range want {
				if !sameBits(wrong[p], want[p]) {
					differ++
				}
			}
			if differ < 12 {
				t.Errorf("only %d of 16 positions differ under the wrong rotation: the fixture does not test the rows' order", differ)
			}
		})
	}
}

// TestQ4KDirectLoad_qkPairsNeverLeaveTheProcess: a .giw written from a pair-ordered model, and a session snapshot in
// either direction, hold what a half-split model's would, so they can be read by a model loaded any other way.
func TestQ4KDirectLoad_qkPairsNeverLeaveTheProcess(t *testing.T) {
	pairs, split := qkPairModels(t, "f32")
	split.w.Cfg = pairs.w.Cfg // a load from a path also notes the stop tokens it looked for beside the file
	a, err := SerializeWeights(pairs.w, "id")
	if err != nil {
		t.Fatal(err)
	}
	b, err := SerializeWeights(split.w, "id")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(a, b) {
		t.Error("the serialized weights differ from the half-split load's")
	}
	if !pairs.w.Arch.QKPairs {
		t.Error("serializing changed the model")
	}
	for _, kv := range []string{"f32", "f16", "i8"} {
		pairs, split := qkPairModels(t, kv)
		snap := func(m *Model) []byte {
			s := m.NewSession(32)
			ch, gen := s.Generate(t.Context(), []int{3, 14, 15, 9, 26, 5, 35, 8}, 4, SamplingParams{})
			for range ch {
			}
			if err := gen.Err(); err != nil {
				t.Fatal(err)
			}
			blob := s.Snapshot("id")
			if again := s.Snapshot("id"); !bytes.Equal(blob, again) {
				t.Errorf("%s: taking a snapshot changed the session", kv)
			}
			return blob
		}
		pb, sb := snap(pairs), snap(split)
		if len(pb) == 0 || !bytes.Equal(pb, sb) {
			t.Errorf("%s: the pair-ordered model's snapshot differs from the half-split one's", kv)
		}
		before := bytes.Clone(sb)
		s, err := pairs.LoadSession(sb, "id")
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(s.Snapshot("id"), sb) {
			t.Errorf("%s: a half-split snapshot restored by the pair-ordered model does not write itself back", kv)
		}
		if !bytes.Equal(sb, before) {
			t.Errorf("%s: LoadSession wrote into its input", kv)
		}
	}
}

// TestQ4KDirectLoad_qkCopiedForGPU: a load that does not name the CPU backend may reach a GPU one, whose kernels read
// half-split rows, so it copies q/k.
func TestQ4KDirectLoad_qkCopiedForGPU(t *testing.T) {
	m, err := Load(q4kGGUF(t, t.TempDir(), 1), Options{Quant: "q4k", DirectLoad: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.w.Arch.QKPairs || m.w.Arch.RoPEInterleave {
		t.Error("q/k kept in pair order without Backend \"cpu\"")
	}
}
