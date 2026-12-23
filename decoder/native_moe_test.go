package decoder

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"

	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
	"github.com/townsendmerino/goinfer/internal/runtime/wbuild"
	"github.com/townsendmerino/goinfer/internal/testassets"
)

// lowBitKinds is every native low-bit GGUF kind: its ggml type and block layout.
var lowBitKinds = []struct {
	kind              linalg.Kind
	typ               uint32
	blockElems, bytes int
}{
	{linalg.KindQ2_0, 42, 64, 18},
	{linalg.KindMXFP4, 39, 32, 17},
	{linalg.KindNVFP4, 40, 64, 36},
	{linalg.KindIQ1S, 19, 256, 50},
	{linalg.KindIQ1M, 29, 256, 56},
	{linalg.KindIQ2XXS, 16, 256, 66},
	{linalg.KindIQ2XS, 17, 256, 74},
	{linalg.KindIQ2S, 22, 256, 82},
	{linalg.KindIQ3XXS, 18, 256, 98},
	{linalg.KindIQ3S, 21, 256, 110},
	{linalg.KindIQ4NL, 20, 32, 18},
	{linalg.KindIQ4XS, 23, 256, 136},
}

// lowBitMoEGGUF writes a Qwen3-MoE .gguf with one layer per lowBitKinds entry, whose attention projections and expert stacks are
// random blocks of that kind, and returns its path.
func lowBitMoEGGUF(t *testing.T) string {
	t.Helper()
	const arch, hidden, heads, hd, inter, experts, vocab = "qwen3moe", 256, 4, 64, 256, 4, 256
	toks := make([]string, vocab)
	for i := range toks {
		toks[i] = fmt.Sprintf("t%d", i)
	}
	kvs := []ggufKV{
		kvStr("general.architecture", arch),
		kvU32(arch+".context_length", 256), kvU32(arch+".embedding_length", hidden),
		kvU32(arch+".block_count", uint32(len(lowBitKinds))), kvU32(arch+".feed_forward_length", inter),
		kvU32(arch+".attention.head_count", heads), kvU32(arch+".attention.head_count_kv", heads),
		kvU32(arch+".attention.key_length", hd), kvU32(arch+".expert_feed_forward_length", inter),
		kvU32(arch+".expert_count", experts), kvU32(arch+".expert_used_count", 2),
		kvF32(arch+".attention.layer_norm_rms_epsilon", 1e-6), kvF32(arch+".rope.freq_base", 10000),
		kvStr("tokenizer.ggml.model", "gpt2"), kvStrArr("tokenizer.ggml.tokens", toks),
	}
	r := rand.New(rand.NewPCG(5, 14))
	f32 := func(name string, val func() float32, dims ...uint64) ggufRawTensor {
		n := uint64(1)
		for _, d := range dims {
			n *= d
		}
		b := make([]byte, 0, 4*n)
		for range n {
			b = append(b, gF32(val())...)
		}
		return ggufRawTensor{name, dims, 0, b}
	}
	one := func() float32 { return 1 }
	small := func() float32 { return float32(r.NormFloat64()) * 0.05 }
	ts := []ggufRawTensor{
		f32("token_embd.weight", small, hidden, vocab),
		f32("output_norm.weight", one, hidden),
		f32("output.weight", small, hidden, vocab),
	}
	for l, k := range lowBitKinds {
		low := func(name string, dims ...uint64) ggufRawTensor {
			n := 1
			for _, d := range dims {
				n *= int(d)
			}
			raw := make([]byte, n/k.blockElems*k.bytes)
			for i := range raw {
				raw[i] = byte(r.Uint32())
			}
			for b := 0; b < len(raw); b += k.bytes { // scales that keep the layer's activations ordinary
				switch k.kind {
				case linalg.KindMXFP4:
					raw[b] = byte(118 + r.IntN(4))
				case linalg.KindNVFP4:
					for s := range 4 {
						raw[b+s] = byte(0x28 + r.IntN(8))
					}
				case linalg.KindIQ1M:
					d := []uint16{0x1800, 0x1C00, 0x2000}[r.IntN(3)]
					raw[b+49] = (raw[b+49] & 0x0F) | byte((d&0x000F)<<4)
					raw[b+51] = (raw[b+51] & 0x0F) | byte(d&0x00F0)
					raw[b+53] = (raw[b+53] & 0x0F) | byte((d>>4)&0x00F0)
					raw[b+55] = (raw[b+55] & 0x0F) | byte((d>>8)&0x00F0)
				default:
					binary.LittleEndian.PutUint16(raw[b:], []uint16{0x1800, 0x1C00, 0x2000}[r.IntN(3)])
				}
			}
			return ggufRawTensor{name, dims, k.typ, raw}
		}
		b := fmt.Sprintf("blk.%d.", l)
		ts = append(ts,
			f32(b+"attn_norm.weight", one, hidden), f32(b+"ffn_norm.weight", one, hidden),
			f32(b+"attn_q_norm.weight", one, hd), f32(b+"attn_k_norm.weight", one, hd),
			low(b+"attn_q.weight", hidden, heads*hd), low(b+"attn_k.weight", hidden, heads*hd),
			low(b+"attn_v.weight", hidden, heads*hd), low(b+"attn_output.weight", heads*hd, hidden),
			f32(b+"ffn_gate_inp.weight", small, hidden, experts),
			low(b+"ffn_gate_exps.weight", hidden, inter, experts), low(b+"ffn_up_exps.weight", hidden, inter, experts),
			low(b+"ffn_down_exps.weight", inter, hidden, experts),
		)
	}
	p := filepath.Join(t.TempDir(), "lowbit-moe.gguf")
	if err := os.WriteFile(p, buildGGUFRaw(kvs, ts), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// sameRows fails unless a and b hold bit-identical values, row by row.
func sameRows(t *testing.T, what string, a, b *linalg.WeightMat) {
	t.Helper()
	if a.Rows() != b.Rows() || a.Cols() != b.Cols() {
		t.Fatalf("%s: %dx%d and %dx%d", what, a.Rows(), a.Cols(), b.Rows(), b.Cols())
	}
	ra, rb := make([]float32, a.Cols()), make([]float32, b.Cols())
	for i := range a.Rows() {
		a.Row(i, ra)
		b.Row(i, rb)
		for j := range ra {
			if math.Float32bits(ra[j]) != math.Float32bits(rb[j]) {
				t.Fatalf("%s row %d [%d]: %v and %v", what, i, j, ra[j], rb[j])
			}
		}
	}
}

// finiteForward fails unless one forward step of m gives finite logits that are not all equal, and returns them.
func finiteForward(t *testing.T, m *Model, tok int) []float32 {
	t.Helper()
	logits, _, err := m.ForwardCapture(tok, m.NewCache(1), nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range logits {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("logit %v", v)
		}
	}
	if slices.Min(logits) == slices.Max(logits) {
		t.Fatal("every logit is equal")
	}
	return logits
}

// TestLowBitGGUF_denseAndExpertsLoad: a GGUF whose 2-D projections and 3-D expert stacks are in a low-bit ggml type loads on the
// CPU and runs a forward step, for every such type; at f32 the projections hold the values the GGUF reader dequantizes.
func TestLowBitGGUF_denseAndExpertsLoad(t *testing.T) {
	path := lowBitMoEGGUF(t)
	g, err := OpenGGUFMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	for _, quant := range []string{"f32", "int8int8", "int4"} {
		m, err := Load(path, Options{Quant: quant, DirectLoad: true, Backend: "cpu"})
		if err != nil {
			t.Fatalf("%s: %v", quant, err)
		}
		defer m.Close()
		finiteForward(t, m, 5)
		if quant != "f32" {
			continue
		}
		for l, k := range lowBitKinds {
			name := fmt.Sprintf("blk.%d.attn_q.weight", l)
			_, typ, _, ok, err := g.LowBitRaw(name)
			if err != nil || !ok || linalg.Kind(strings.ToLower(typ)) != k.kind {
				t.Fatalf("%s is stored as %q (%v, %v), want %s", name, typ, ok, err, k.kind)
			}
			dims, want, err := g.Tensor(name)
			if err != nil {
				t.Fatal(err)
			}
			wm := linalg.WrapF32(want, dims[1], dims[0])
			sameRows(t, name, &m.w.Layers[l].QProj, &wm)
		}
	}
}

// TestNativeExperts_denseFamilyMoE: an explicit NativeExperts keeps a Qwen3-MoE GGUF's expert stacks as the file's blocks, in
// every native kind, with the f32 load's values and its logits to rounding; the default leaves the same file re-quantized.
func TestNativeExperts_denseFamilyMoE(t *testing.T) {
	path := lowBitMoEGGUF(t)
	plain, err := Load(path, Options{Quant: "f32", DirectLoad: true, Backend: "cpu"})
	if err != nil {
		t.Fatal(err)
	}
	defer plain.Close()
	native, err := Load(path, Options{Quant: "f32", DirectLoad: true, Backend: "cpu", NativeExperts: true})
	if err != nil {
		t.Fatal(err)
	}
	defer native.Close()
	for l, k := range lowBitKinds {
		for e := range native.w.Layers[l].Experts {
			n, p := &native.w.Layers[l].Experts[e], &plain.w.Layers[l].Experts[e]
			for name, pair := range map[string][2]*linalg.WeightMat{"gate": {&n.Gate, &p.Gate}, "up": {&n.Up, &p.Up}, "down": {&n.Down, &p.Down}} {
				what := fmt.Sprintf("layer %d expert %d %s", l, e, name)
				if pair[0].Kind() != k.kind {
					t.Fatalf("%s: kind %s, want %s", what, pair[0].Kind(), k.kind)
				}
				sameRows(t, what, pair[0], pair[1])
			}
		}
	}
	nl, pl := finiteForward(t, native, 5), finiteForward(t, plain, 5)
	if cos := cosine32(nl, pl); cos < 0.99999 {
		t.Fatalf("native logits' cosine with the f32 load's %.8f", cos)
	}

	def, err := Load(path, Options{Quant: "int8int8", DirectLoad: true, Backend: "cpu", NativeExperts: true, NativeExpertsDefault: true})
	if err != nil {
		t.Fatal(err)
	}
	defer def.Close()
	if n := wbuild.CountNativeGGML(def.w); n != 0 {
		t.Fatalf("a defaulted NativeExperts kept %d experts as stored on a family that needs an explicit request", n)
	}
}

// TestNativeExperts_committedFixtures: the gpt-oss and GLM tiny fixtures, their expert stacks re-encoded in native kinds (the gate
// stacks with a weight scale), keep every expert as stored and track the f32 load's logits to rounding.
func TestNativeExperts_committedFixtures(t *testing.T) {
	for _, src := range []string{"testdata/gptoss_tiny.gguf", "../testdata/glm-tiny.gguf"} {
		t.Run(filepath.Base(src), func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "native.gguf")
			if err := testassets.WriteNativeTinyMoEGGUF(src, path); err != nil {
				t.Fatal(err)
			}
			plain, err := Load(path, Options{Quant: "f32", DirectLoad: true, Backend: "cpu"})
			if err != nil {
				t.Fatal(err)
			}
			defer plain.Close()
			native, err := Load(path, Options{Quant: "f32", DirectLoad: true, Backend: "cpu", NativeExperts: true})
			if err != nil {
				t.Fatal(err)
			}
			defer native.Close()
			want := 0
			for l := range native.w.Layers {
				want += 3 * len(native.w.Layers[l].Experts)
			}
			if got := wbuild.CountNativeGGML(native.w); want == 0 || got != want {
				t.Fatalf("%d native expert matrices, want %d", got, want)
			}
			nc, pc := native.NewCache(4), plain.NewCache(4)
			for _, tok := range []int{1, 5, 9, 17} {
				nl, _, err := native.ForwardCapture(tok, nc, nil)
				if err != nil {
					t.Fatal(err)
				}
				pl, _, err := plain.ForwardCapture(tok, pc, nil)
				if err != nil {
					t.Fatal(err)
				}
				if cos := cosine32(nl, pl); !(cos >= 0.99999) {
					t.Fatalf("token %d: cosine %.8f with the f32 load", tok, cos)
				}
			}
		})
	}
}

// TestNativeExperts_batchedPaths: with native experts the CPU's batched prefill and a speculative verify each give what the
// one-token path gives; the batched CPU decode takes no MoE model.
func TestNativeExperts_batchedPaths(t *testing.T) {
	m, err := Load(lowBitMoEGGUF(t), Options{Quant: "int8int8", DirectLoad: true, Backend: "cpu", NativeExperts: true})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	ctx := context.Background()
	prompt := ogPrompt()

	if !m.canBatchN(len(prompt)) {
		t.Fatal("canBatchN is false: the batched prefill would not run")
	}
	seq := m.NewCache(len(prompt) + 1)
	for _, id := range prompt[:len(prompt)-1] {
		if _, err := m.runLayers(id, seq); err != nil {
			t.Fatal(err)
		}
	}
	seqLogits, err := m.forward(prompt[len(prompt)-1], seq)
	if err != nil {
		t.Fatal(err)
	}
	s := m.NewSession(len(prompt) + 1)
	got := gen(t, func() (<-chan int, *Generation) { return s.Generate(ctx, prompt, 1, SamplingParams{}) })
	if len(got) != 1 || got[0] != sampling.Argmax(seqLogits) {
		t.Errorf("batched prefill picked %v, sequential picks %d", got, sampling.Argmax(seqLogits))
	}
	if d := ogMaxDiff(ogKV(s.cache, len(prompt)), ogKV(seq, len(prompt))); d != 0 {
		t.Errorf("batched prefill KV differs from sequential by %v", d)
	}

	const maxTok = 24
	ref := gen(t, func() (<-chan int, *Generation) {
		return m.NewSession(0).Generate(ctx, prompt, maxTok, SamplingParams{})
	})
	ngram, reject := &ogCountingDrafter{}, &ogRejectingDrafter{full: append(slices.Clone(prompt), ref...)}
	for name, d := range map[string]Drafter{"ngram": ngram, "rejecting": reject} {
		spec := gen(t, func() (<-chan int, *Generation) {
			ch, g, err := m.NewSession(0).GenerateNgramSpeculative(ctx, prompt, maxTok, d, 4, SamplingParams{})
			if err != nil {
				t.Fatal(err)
			}
			return ch, g
		})
		if !slices.Equal(spec, ref) {
			t.Errorf("%s: speculative %v, plain greedy %v", name, spec, ref)
		}
	}

	if ngram.drafts == 0 || reject.blocks == 0 {
		t.Errorf("no verify ran: %d n-gram drafts, %d rejected blocks", ngram.drafts, reject.blocks)
	}

	if m.cpuBatchModelEligible() == nil {
		t.Fatal("the batched CPU decode takes an MoE model: the option grid's n/a cell for NativeExperts needs a test")
	}
}

// TestNativeExperts_gpuDeclines: a family with no resident kernels for native experts is declined by every GPU backend's admission
// with a reason naming the option; Inkling 2's native experts stay admitted on CUDA and Metal.
func TestNativeExperts_gpuDeclines(t *testing.T) {
	const reason = "NativeExperts: "
	path := lowBitMoEGGUF(t)
	load := func(path string, native bool) *Model {
		m, err := Load(path, Options{Quant: "int8int8", DirectLoad: true, Backend: "cpu", NativeExperts: native})
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { m.Close() })
		return m
	}
	native, plain, ink := load(path, true), load(path, false), load(nativeTinyGGUF(t), true)
	for _, be := range []string{"cuda", "metal", "webgpu"} {
		if why := native.planAdmitDecline(be); !strings.Contains(why, reason) {
			t.Errorf("%s admits a Qwen3-MoE with native experts: %q", be, why)
		}
		if why := plain.planAdmitDecline(be); strings.Contains(why, reason) {
			t.Errorf("%s declines the re-quantized load for native experts: %q", be, why)
		}
		if why := ink.planAdmitDecline(be); be != "webgpu" && strings.Contains(why, reason) {
			t.Errorf("%s declines Inkling 2's native experts: %q", be, why)
		}
	}
}
