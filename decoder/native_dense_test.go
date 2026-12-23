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
	"sync"
	"testing"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/sampling"
)

// lowBitDenseGGUF writes a dense .gguf of family arch ("llama", whose file holds q/k in pair order, or "qwen3") with one layer
// per lowBitKinds entry, every projection random blocks of that kind, and returns its path.
func lowBitDenseGGUF(t *testing.T, arch string) string {
	t.Helper()
	const hidden, heads, hd, inter, vocab = 256, 4, 64, 512, 256
	toks := make([]string, vocab)
	for i := range toks {
		toks[i] = fmt.Sprintf("t%d", i)
	}
	kvs := []ggufKV{
		kvStr("general.architecture", arch),
		kvU32(arch+".context_length", 256), kvU32(arch+".embedding_length", hidden),
		kvU32(arch+".block_count", uint32(len(lowBitKinds))), kvU32(arch+".feed_forward_length", inter),
		kvU32(arch+".attention.head_count", heads), kvU32(arch+".attention.head_count_kv", heads/2),
		kvU32(arch+".attention.key_length", hd),
		kvF32(arch+".attention.layer_norm_rms_epsilon", 1e-6), kvF32(arch+".rope.freq_base", 10000),
		kvStr("tokenizer.ggml.model", "gpt2"), kvStrArr("tokenizer.ggml.tokens", toks),
	}
	r := rand.New(rand.NewPCG(19, 3))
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
		low := func(name string, in, out int) ggufRawTensor {
			raw := make([]byte, in*out/k.blockElems*k.bytes)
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
			return ggufRawTensor{name, []uint64{uint64(in), uint64(out)}, k.typ, raw}
		}
		b := fmt.Sprintf("blk.%d.", l)
		ts = append(ts,
			f32(b+"attn_norm.weight", one, hidden), f32(b+"ffn_norm.weight", one, hidden),
			low(b+"attn_q.weight", hidden, heads*hd), low(b+"attn_k.weight", hidden, heads/2*hd),
			low(b+"attn_v.weight", hidden, heads/2*hd), low(b+"attn_output.weight", heads*hd, hidden),
			low(b+"ffn_gate.weight", hidden, inter), low(b+"ffn_up.weight", hidden, inter), low(b+"ffn_down.weight", inter, hidden),
		)
		if arch == "qwen3" {
			ts = append(ts, f32(b+"attn_q_norm.weight", one, hd), f32(b+"attn_k_norm.weight", one, hd))
		}
	}
	p := filepath.Join(t.TempDir(), "lowbit-"+arch+".gguf")
	if err := os.WriteFile(p, buildGGUFRaw(kvs, ts), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func loadCPU(t *testing.T, path string, o Options) *Model {
	t.Helper()
	o.Backend, o.DirectLoad = "cpu", true
	m, err := Load(path, o)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { m.Close() })
	return m
}

func denseProjs(l *darch.LayerWeights) map[string]*linalg.WeightMat {
	return map[string]*linalg.WeightMat{"attn_q": &l.QProj, "attn_k": &l.KProj, "attn_v": &l.VProj, "attn_output": &l.OProj,
		"ffn_gate": &l.GateProj, "ffn_up": &l.UpProj, "ffn_down": &l.DownProj}
}

// TestNativeDense_forwardMatchesF32: under Options.NativeDense every projection is a slice of the file's mapping, for each
// native kind, the pair-ordered q/k of a Llama-family file included; and the logits are bit for bit those of a model whose
// projections linalg.WrapGGML was given by hand, and the f32 load's to rounding. Without the option nothing is kept.
func TestNativeDense_forwardMatchesF32(t *testing.T) {
	for _, arch := range []string{"llama", "qwen3"} {
		t.Run(arch, func(t *testing.T) {
			path := lowBitDenseGGUF(t, arch)
			native := loadCPU(t, path, Options{Quant: "f32", NativeDense: true})
			g := native.w.GGUF
			if g == nil {
				t.Fatal("Weights.GGUF is nil: the load closed the mapping its weights alias")
			}
			f32 := loadCPU(t, path, Options{Quant: "f32"})
			byHand := loadCPU(t, path, Options{Quant: "f32"})
			for l, k := range lowBitKinds {
				hand := denseProjs(&byHand.w.Layers[l])
				for name, m := range denseProjs(&native.w.Layers[l]) {
					dims, _, raw, ok, err := g.LowBitRaw(fmt.Sprintf("blk.%d.%s.weight", l, name))
					if err != nil || !ok {
						t.Fatalf("layer %d %s: %v, %v", l, name, ok, err)
					}
					kind, blocks, _, ok := m.GGML()
					if !ok || kind != k.kind {
						t.Fatalf("layer %d %s is held as %s, want %s", l, name, m.Kind(), k.kind)
					}
					if unsafe.SliceData(blocks) != unsafe.SliceData(raw) || len(blocks) != len(raw) {
						t.Errorf("layer %d %s (%s) is a copy, not the file's mapping", l, name, kind)
					}
					if arch == "llama" && (name == "attn_q" || name == "attn_k") {
						half := make([]byte, len(raw))
						darch.SwapQKOrder(half, raw, len(raw)/dims[1], 64, false)
						raw = half
					}
					if *hand[name], err = linalg.WrapGGML(k.kind, raw, dims[1], dims[0], 1); err != nil {
						t.Fatal(err)
					}
				}
			}
			cn, ch, cf := native.NewCache(16), byHand.NewCache(16), f32.NewCache(16)
			for p := range 16 {
				id := 3 + (37*p)%60
				got, err := native.forward(id, cn)
				if err != nil {
					t.Fatal(err)
				}
				got = slices.Clone(got)
				want, err := byHand.forward(id, ch)
				if err != nil {
					t.Fatal(err)
				}
				if !sameBits(got, want) {
					t.Fatalf("position %d: logits differ from the hand-wrapped model's", p)
				}
				ref, err := f32.forward(id, cf)
				if err != nil {
					t.Fatal(err)
				}
				if e := relL2(got, ref); !(e < 1e-4) {
					t.Fatalf("position %d: relative error %g against the f32 load", p, e)
				}
			}

			for _, quant := range []string{"int8int8", "int4", "q4k"} {
				plain, kept := loadCPU(t, path, Options{Quant: quant}), loadCPU(t, path, Options{Quant: quant, NativeDense: true})
				for l, k := range lowBitKinds {
					if m := &plain.w.Layers[l].UpProj; linalg.IsGGMLKind(m.Kind()) {
						t.Errorf("%s without NativeDense kept layer %d as %s", quant, l, m.Kind())
					}
					if m := &kept.w.Layers[l].UpProj; m.Kind() != k.kind {
						t.Errorf("%s with NativeDense holds layer %d as %s, want %s", quant, l, m.Kind(), k.kind)
					}
				}
				if a, b := kept.ResidentWeightBytes(), plain.ResidentWeightBytes(); a >= b {
					t.Errorf("%s: %d weight bytes with NativeDense, %d without", quant, a, b)
				}
			}
		})
	}
}

// TestNativeDense_batchedPaths: the batched prefill, a speculative verify and the batched CPU decode of several
// conversations each give what one token at a time gives.
func TestNativeDense_batchedPaths(t *testing.T) {
	path := lowBitDenseGGUF(t, "llama")
	m := loadCPU(t, path, Options{Quant: "int8int8", NativeDense: true, CPUBatchDecode: CPUBatchOff})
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
	reject := &ogRejectingDrafter{full: append(slices.Clone(prompt), ref...)}
	spec := gen(t, func() (<-chan int, *Generation) {
		ch, g, err := m.NewSession(0).GenerateNgramSpeculative(ctx, prompt, maxTok, reject, 4, SamplingParams{})
		if err != nil {
			t.Fatal(err)
		}
		return ch, g
	})
	if !slices.Equal(spec, ref) || reject.blocks == 0 {
		t.Errorf("speculative %v after %d rejected blocks, plain greedy %v", spec, reject.blocks, ref)
	}

	const conversations = 4
	batched := loadCPU(t, path, Options{Quant: "int8int8", NativeDense: true, CPUBatchDecode: CPUBatchOn})
	if !batched.EnableCPUBatch(conversations) {
		t.Fatalf("EnableCPUBatch declined: %v", batched.cpuBatchModelEligible())
	}
	prompts, want := make([][]int, conversations), make([][]int, conversations)
	for c := range conversations {
		prompts[c] = []int{1, 2, 3, c*17 + 5, c*29 + 9}
		want[c] = gen(t, func() (<-chan int, *Generation) {
			return m.NewSession(64).Generate(ctx, prompts[c], maxTok, SamplingParams{})
		})
	}
	// Whether the generations overlap is up to the scheduler: repeat until a step held two, checking every attempt.
	for attempt := 1; ; attempt++ {
		var wg sync.WaitGroup
		start := make(chan struct{})
		out := make([][]int, conversations)
		for c := range conversations {
			wg.Go(func() {
				<-start
				ch, g := batched.NewSession(64).Generate(ctx, prompts[c], maxTok, SamplingParams{})
				for id := range ch {
					out[c] = append(out[c], id)
				}
				if err := g.Err(); err != nil {
					t.Errorf("conversation %d: %v", c, err)
				}
			})
		}
		close(start)
		wg.Wait()
		for c := range conversations {
			if !slices.Equal(out[c], want[c]) {
				t.Errorf("conversation %d: batched %v, alone %v", c, out[c], want[c])
			}
		}
		st := batched.CPUBatchStats()
		if st.StepTokens > st.Steps {
			break
		}
		if attempt == 5 {
			t.Fatalf("no step held two conversations: %+v", st)
		}
	}
}

// TestNativeDense_refusals: Load refuses the option where it could keep nothing or run nothing, and a .giw is not written
// from a load that holds the file's blocks.
func TestNativeDense_refusals(t *testing.T) {
	path := lowBitDenseGGUF(t, "qwen3")
	for _, c := range []struct {
		name, path string
		opts       Options
		want       string
	}{
		{"webgpu", path, Options{Backend: "webgpu"}, "cpu and metal"},
		{"cuda", path, Options{Backend: "cuda"}, "cpu and metal"},
		{"stream", path, Options{Backend: "cpu", StreamWeights: true}, "StreamWeights"},
		{"no such tensor", q4kGGUF(t, t.TempDir(), 1), Options{Backend: "cpu"}, "no dense projection"},
		{"giw", filepath.Join(t.TempDir(), "absent.giw"), Options{}, "needs a .gguf"},
	} {
		c.opts.Quant, c.opts.DirectLoad, c.opts.NativeDense = "int8", true, true
		if m, err := Load(c.path, c.opts); err == nil || !strings.Contains(err.Error(), c.want) {
			if err == nil {
				m.Close()
			}
			t.Errorf("%s: error %v, want one naming %q", c.name, err, c.want)
		}
	}
	for _, o := range []Options{{NativeDense: true}, {NativeExperts: true}} {
		m := loadCPU(t, lowBitMoEGGUF(t), Options{Quant: "int8", NativeDense: o.NativeDense, NativeExperts: o.NativeExperts})
		if _, err := SerializeWeights(m.w, "id"); err == nil || !strings.Contains(err.Error(), "native") {
			t.Errorf("%+v: serializing gave %v, want a refusal naming the native kind", o, err)
		}
	}
}

// TestNativeDense_fitPricesStoredBytes: the fit guard prices each kept projection at its stored bytes.
func TestNativeDense_fitPricesStoredBytes(t *testing.T) {
	path := lowBitDenseGGUF(t, "llama")
	g, err := OpenGGUFMmap(path)
	if err != nil {
		t.Fatal(err)
	}
	defer g.Close()
	var stored, elems int64
	for _, name := range g.Names() {
		if dims, _, raw, ok, err := g.LowBitRaw(name); err != nil {
			t.Fatal(err)
		} else if ok {
			stored += int64(len(raw))
			elems += int64(dims[0] * dims[1])
		}
	}
	plain, _, _ := estimateGGUFWeightBreakdownWith(path, quantInt8, ggufPricing{}, nil)
	kept, _, _ := estimateGGUFWeightBreakdownWith(path, quantInt8, ggufPricing{nativeDense: true}, nil)
	asInt8 := int64(math.Round(float64(elems) * quantBytesPerElemFor(quantInt8, false)))
	if d := (plain - kept) - (asInt8 - stored); stored == 0 || d < -64 || d > 64 {
		t.Errorf("priced %d with NativeDense and %d without; the stored blocks are %d bytes against %d at int8", kept, plain, stored, asInt8)
	}
}

// TestNativeDense_nvfp4ScalarScale: a GGUF NVFP4 dense projection carrying a 1-element F32 .scale companion tensor
// (not equal to 1) stays native under Options.NativeDense, aliases the mapping with the tensor's outScale, matches
// the f32 load to rounding (and diverges if the scale were ignored), and is fit-priced at its stored bytes.
func TestNativeDense_nvfp4ScalarScale(t *testing.T) {
	const hidden, heads, hd, inter, vocab = 256, 4, 64, 512, 256
	toks := make([]string, vocab)
	for i := range toks {
		toks[i] = fmt.Sprintf("t%d", i)
	}
	for _, arch := range []string{"llama", "qwen3"} {
		t.Run(arch, func(t *testing.T) {
			kvs := []ggufKV{
				kvStr("general.architecture", arch),
				kvU32(arch+".context_length", 256), kvU32(arch+".embedding_length", hidden),
				kvU32(arch+".block_count", 1), kvU32(arch+".feed_forward_length", inter),
				kvU32(arch+".attention.head_count", heads), kvU32(arch+".attention.head_count_kv", heads/2),
				kvU32(arch+".attention.key_length", hd),
				kvF32(arch+".attention.layer_norm_rms_epsilon", 1e-6), kvF32(arch+".rope.freq_base", 10000),
				kvStr("tokenizer.ggml.model", "gpt2"), kvStrArr("tokenizer.ggml.tokens", toks),
			}
			r := rand.New(rand.NewPCG(29, 7))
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
			nvSpec := struct {
				typ               uint32
				blockElems, bytes int
			}{40, 64, 36}
			nvfp4Scaled := func(base string, in, out int, scale float32) []ggufRawTensor {
				raw := make([]byte, in*out/nvSpec.blockElems*nvSpec.bytes)
				for i := range raw {
					raw[i] = byte(r.Uint32())
				}
				for b := 0; b < len(raw); b += nvSpec.bytes {
					for s := range 4 {
						raw[b+s] = byte(0x28 + r.IntN(8))
					}
				}
				return []ggufRawTensor{
					{base + ".weight", []uint64{uint64(in), uint64(out)}, nvSpec.typ, raw},
					{base + ".scale", []uint64{1}, 0, gF32(scale)},
				}
			}
			scales := map[string]float32{
				"attn_q": 0.375, "attn_k": 1.75, "attn_v": 0.625, "attn_output": 2.25,
				"ffn_gate": 0.5, "ffn_up": 1.5, "ffn_down": 0.25,
			}
			ts := []ggufRawTensor{
				f32("token_embd.weight", small, hidden, vocab),
				f32("output_norm.weight", one, hidden),
				f32("output.weight", small, hidden, vocab),
				f32("blk.0.attn_norm.weight", one, hidden),
				f32("blk.0.ffn_norm.weight", one, hidden),
			}
			ts = append(ts, nvfp4Scaled("blk.0.attn_q", hidden, heads*hd, scales["attn_q"])...)
			ts = append(ts, nvfp4Scaled("blk.0.attn_k", hidden, heads/2*hd, scales["attn_k"])...)
			ts = append(ts, nvfp4Scaled("blk.0.attn_v", hidden, heads/2*hd, scales["attn_v"])...)
			ts = append(ts, nvfp4Scaled("blk.0.attn_output", heads*hd, hidden, scales["attn_output"])...)
			ts = append(ts, nvfp4Scaled("blk.0.ffn_gate", hidden, inter, scales["ffn_gate"])...)
			ts = append(ts, nvfp4Scaled("blk.0.ffn_up", hidden, inter, scales["ffn_up"])...)
			ts = append(ts, nvfp4Scaled("blk.0.ffn_down", inter, hidden, scales["ffn_down"])...)
			if arch == "qwen3" {
				ts = append(ts, f32("blk.0.attn_q_norm.weight", one, hd), f32("blk.0.attn_k_norm.weight", one, hd))
			}
			path := filepath.Join(t.TempDir(), "nvfp4-scaled-"+arch+".gguf")
			if err := os.WriteFile(path, buildGGUFRaw(kvs, ts), 0o644); err != nil {
				t.Fatal(err)
			}

			native := loadCPU(t, path, Options{Quant: "f32", NativeDense: true})
			f32Model := loadCPU(t, path, Options{Quant: "f32"})
			if native.w.GGUF == nil {
				t.Fatal("Weights.GGUF is nil: scaled NVFP4 projections were not aliased")
			}
			g := native.w.GGUF
			for name, m := range denseProjs(&native.w.Layers[0]) {
				_, _, raw, ok, err := g.LowBitRaw("blk.0." + name + ".weight")
				if err != nil || !ok {
					t.Fatalf("%s: LowBitRaw ok=%v err=%v", name, ok, err)
				}
				kind, blocks, gotScale, ok := m.GGML()
				if !ok || kind != linalg.KindNVFP4 {
					t.Fatalf("%s is held as %s, want %s", name, m.Kind(), linalg.KindNVFP4)
				}
				if gotScale != scales[name] {
					t.Errorf("%s outScale = %v, want %v", name, gotScale, scales[name])
				}
				if unsafe.SliceData(blocks) != unsafe.SliceData(raw) || len(blocks) != len(raw) {
					t.Errorf("%s is a copy, not the file's mapping", name)
				}
			}

			cn, cf := native.NewCache(16), f32Model.NewCache(16)
			for p := range 8 {
				id := 3 + (37*p)%60
				got, err := native.forward(id, cn)
				if err != nil {
					t.Fatal(err)
				}
				ref, err := f32Model.forward(id, cf)
				if err != nil {
					t.Fatal(err)
				}
				if e := relL2(got, ref); !(e < 1e-4) {
					t.Fatalf("position %d: relative error %g against scaled f32 load", p, e)
				}
			}

			// Fit guard prices scaled NVFP4 dense projections at their stored bytes under NativeDense.
			var stored, elems int64
			for _, name := range g.Names() {
				if dims, _, raw, ok, err := g.LowBitRaw(name); err != nil {
					t.Fatal(err)
				} else if ok {
					stored += int64(len(raw))
					elems += int64(dims[0] * dims[1])
				}
			}
			plainBytes, _, _ := estimateGGUFWeightBreakdownWith(path, quantInt8, ggufPricing{}, nil)
			keptBytes, _, _ := estimateGGUFWeightBreakdownWith(path, quantInt8, ggufPricing{nativeDense: true}, nil)
			asInt8 := int64(math.Round(float64(elems) * quantBytesPerElemFor(quantInt8, false)))
			if d := (plainBytes - keptBytes) - (asInt8 - stored); stored == 0 || d < -64 || d > 64 {
				t.Errorf("fit priced %d with NativeDense and %d without; stored=%d vs int8=%d", keptBytes, plainBytes, stored, asInt8)
			}
		})
	}
}
