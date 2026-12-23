//go:build cuda && goinfer_testhooks

package cuda

import (
	"bytes"
	"context"
	"encoding/binary"
	"fmt"
	"math"
	randv2 "math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/mem/probe"
)

// TestQ4K_fusedG32ResidentBitIdentical: on a model the fused per-32 kernels serve (qwen2.5-coder-1.5b,
// H=1536 ≤ fusedG32MaxHidden), q4k resident logits with fused_rms_qkv_g32 / fused_rms_gu_g32 equal the
// unfused per-32 chain's (GOINFER_CUDA_NO_FUSE) EXACTLY over 40 positions, and each load really took the
// path it names. GOINFER_QWEN15_GGUF overrides the default ~/models path; skips without the model.
func TestQ4K_fusedG32ResidentBitIdentical(t *testing.T) {
	path := os.Getenv("GOINFER_QWEN15_GGUF")
	if path == "" {
		home, err := os.UserHomeDir()
		if err != nil {
			t.Skipf("no home directory: %v", err)
		}
		path = filepath.Join(home, "models", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("no model at %s", path)
	}
	run := func(noFuse bool) [][]float32 {
		opts := decoder.Options{Backend: "cuda", Quant: "q4k", ResidentContext: 256}
		if noFuse {
			opts.Knobs = &decoder.Knobs{"GOINFER_CUDA_NO_FUSE": "1"}
		}
		m, err := decoder.Load(path, opts)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		rf := m.ResidentForwardForTest()
		if rf == nil {
			t.Fatalf("resident did not engage: %s", m.ResidentDecline())
		}
		r := rf.(*cudaResident)
		if r.fuseG32 == noFuse {
			t.Fatalf("noFuse=%v but fuseG32=%v", noFuse, r.fuseG32)
		}
		var out [][]float32
		for p := range 40 {
			lg, err := rf.Forward(m.EmbedResidentForTest(100+37*p%5000), p)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, slices.Clone(lg))
		}
		return out
	}
	fused, plain := run(false), run(true)
	for p := range fused {
		for i := range fused[p] {
			if math.Float32bits(fused[p][i]) != math.Float32bits(plain[p][i]) {
				t.Fatalf("pos %d logit %d: fused %v, unfused %v — not bit-identical", p, i, fused[p][i], plain[p][i])
			}
		}
	}
	t.Logf("40 positions × %d logits bit-identical, fused vs unfused", len(fused[0]))
}

// TestGGUFPagesDroppedAfterResidentUpload: a direct q4k load of a .gguf on CUDA, whose weights alias the file's mapping,
// leaves that mapping's quantized pages out of the process's resident set once the resident build has uploaded them, keeps
// the mapping valid for the CPU path (its logits re-read the dropped pages), and changes neither the resident's logits nor
// the CPU's against a load that keeps the pages (decoder.SetKeepGGUFPagesForTest). Runs on the synthetic two-layer Q4_K
// llama, and on Qwen2.5-Coder-1.5B Q4_K_M when GOINFER_QWEN15_GGUF or the default local path names it.
func TestGGUFPagesDroppedAfterResidentUpload(t *testing.T) {
	requireCUDADevice(t)
	tiny := filepath.Join(t.TempDir(), "testdata/llama-q4k-tiny.gguf") // a written fixture, in the small heavy group
	if err := os.MkdirAll(filepath.Dir(tiny), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := decoder.WriteLlamaQ4KTinyGGUFForTest(tiny); err != nil {
		t.Fatal(err)
	}
	t.Run("tiny", func(t *testing.T) { checkGGUFPagesDropped(t, tiny, 1, 24) })
	t.Run("qwen15", func(t *testing.T) {
		path := os.Getenv("GOINFER_QWEN15_GGUF")
		if path == "" {
			home, _ := os.UserHomeDir()
			path = filepath.Join(home, "models", "qwen15", "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf")
		}
		if _, err := os.Stat(path); err != nil {
			t.Skipf("no model at %s", path)
		}
		checkGGUFPagesDropped(t, path, 100, 16)
	})
}

func checkGGUFPagesDropped(t *testing.T, path string, firstID, positions int) {
	type arm struct {
		rssKiB     int64
		resident   [][]float32
		cpu        []float32
		decodePath string
	}
	run := func(keep bool) arm {
		opts := decoder.Options{Backend: "cuda", Quant: "q4k", DirectLoad: true, ResidentContext: positions + 8}
		decoder.SetKeepGGUFPagesForTest(&opts, keep)
		m, err := decoder.Load(path, opts)
		if err != nil {
			t.Fatal(err)
		}
		defer m.Close()
		rss, ok := probe.MappedFileRSS(path)
		if !ok {
			t.Skip("no /proc/self/smaps")
		}
		a := arm{rssKiB: rss >> 10, decodePath: m.DecodePath()}
		rf := m.ResidentForwardForTest()
		if rf == nil {
			t.Fatalf("resident did not engage: %s", m.ResidentDecline())
		}
		for p := range positions {
			lg, err := rf.Forward(m.EmbedResidentForTest((firstID+7*p)%m.Shape().Vocab), p)
			if err != nil {
				t.Fatal(err)
			}
			a.resident = append(a.resident, slices.Clone(lg))
		}
		cache := m.NewCache(positions + 8)
		lg, err := m.ForwardForTest(firstID, cache) // the CPU path reads the weights through the mapping
		if err != nil {
			t.Fatal(err)
		}
		a.cpu = slices.Clone(lg)
		return a
	}
	kept, dropped := run(true), run(false)
	t.Logf("%s: decode path %q; GGUF mapping resident %d KiB kept, %d KiB after the drop", filepath.Base(path), dropped.decodePath, kept.rssKiB, dropped.rssKiB)
	if kept.rssKiB == 0 {
		t.Fatal("a kept load holds none of the file resident: its weights do not alias the mapping, and the test proves nothing")
	}
	if dropped.rssKiB*4 > kept.rssKiB {
		t.Fatalf("GGUF mapping resident %d KiB after the drop, want under a quarter of the %d KiB a kept load holds", dropped.rssKiB, kept.rssKiB)
	}
	same := func(what string, a, b []float32) {
		for i := range a {
			if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
				t.Fatalf("%s logit %d: kept %v, dropped %v — not bit-identical", what, i, a[i], b[i])
			}
		}
	}
	for p := range kept.resident {
		same(fmt.Sprintf("resident pos %d", p), kept.resident[p], dropped.resident[p])
	}
	same("cpu", kept.cpu, dropped.cpu)
	t.Logf("%d resident positions and one CPU forward bit-identical, kept vs dropped", len(kept.resident))
}

// writeNativeDenseTestGGUF writes a minimal synthetic dense llama/qwen3 GGUF whose per-layer projections use the
// requested native low-bit or f32 kinds (one kind per layer in layerKinds), optionally with 1-element F32 .scale
// companion tensors for NVFP4 projections.
func writeNativeDenseTestGGUF(t *testing.T, arch string, layerKinds []string, withScales bool) string {
	t.Helper()
	const (
		hidden  = 256
		inter   = 256
		heads   = 4
		kvHeads = 2
		hd      = 64
		vocab   = 128
	)
	var hdr, data bytes.Buffer
	wU32 := func(b *bytes.Buffer, v uint32) { _ = binary.Write(b, binary.LittleEndian, v) }
	wU64 := func(b *bytes.Buffer, v uint64) { _ = binary.Write(b, binary.LittleEndian, v) }
	wF32 := func(b *bytes.Buffer, v float32) { _ = binary.Write(b, binary.LittleEndian, v) }
	wStr := func(b *bytes.Buffer, s string) { wU64(b, uint64(len(s))); b.WriteString(s) }
	type kv struct {
		key string
		typ uint32
		val []byte
	}
	mkStr := func(k, v string) kv {
		var b bytes.Buffer
		wStr(&b, v)
		return kv{k, 8, b.Bytes()}
	}
	mkU32 := func(k string, v uint32) kv {
		var b bytes.Buffer
		wU32(&b, v)
		return kv{k, 4, b.Bytes()}
	}
	mkF32 := func(k string, v float32) kv {
		var b bytes.Buffer
		wF32(&b, v)
		return kv{k, 6, b.Bytes()}
	}
	mkStrArr := func(k string, vs []string) kv {
		var b bytes.Buffer
		wU32(&b, 8)
		wU64(&b, uint64(len(vs)))
		for _, s := range vs {
			wStr(&b, s)
		}
		return kv{k, 9, b.Bytes()}
	}
	toks := make([]string, vocab)
	for i := range toks {
		toks[i] = fmt.Sprintf("t%d", i)
	}
	kvs := []kv{
		mkStr("general.architecture", arch),
		mkU32(arch+".context_length", 128),
		mkU32(arch+".embedding_length", hidden),
		mkU32(arch+".block_count", uint32(len(layerKinds))),
		mkU32(arch+".feed_forward_length", inter),
		mkU32(arch+".attention.head_count", heads),
		mkU32(arch+".attention.head_count_kv", kvHeads),
		mkU32(arch+".attention.key_length", hd),
		mkF32(arch+".attention.layer_norm_rms_epsilon", 1e-6),
		mkF32(arch+".rope.freq_base", 10000),
		mkStr("tokenizer.ggml.model", "gpt2"),
		mkStrArr("tokenizer.ggml.tokens", toks),
	}

	type rawT struct {
		name string
		dims []uint64
		typ  uint32
		raw  []byte
	}
	rng := randv2.New(randv2.NewPCG(77, 13))
	f32T := func(name string, fn func() float32, dims ...uint64) rawT {
		n := uint64(1)
		for _, d := range dims {
			n *= d
		}
		b := make([]byte, 4*n)
		for i := range n {
			binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(fn()))
		}
		return rawT{name, dims, 0, b}
	}
	one := func() float32 { return 1 }
	small := func() float32 { return float32(rng.NormFloat64()) * 0.05 }

	ts := []rawT{
		f32T("token_embd.weight", small, hidden, vocab),
		f32T("output_norm.weight", one, hidden),
		f32T("output.weight", small, hidden, vocab),
	}
	projScales := map[string]float32{
		"attn_q": 0.375, "attn_k": 1.75, "attn_v": 0.625, "attn_output": 2.25,
		"ffn_gate": 0.5, "ffn_up": 1.5, "ffn_down": 0.25,
	}
	addProj := func(layer int, pName string, in, out int, kind string) {
		base := fmt.Sprintf("blk.%d.%s", layer, pName)
		switch kind {
		case "nvfp4":
			rb, _ := linalg.GGMLRowBytes(linalg.KindNVFP4, in)
			raw := make([]byte, out*rb)
			for i := range raw {
				raw[i] = byte(rng.Uint32())
			}
			for b := 0; b < len(raw); b += 36 {
				for s := range 4 {
					raw[b+s] = byte(0x28 + rng.IntN(8))
				}
			}
			ts = append(ts, rawT{base + ".weight", []uint64{uint64(in), uint64(out)}, 40, raw})
			if withScales {
				var sb bytes.Buffer
				wF32(&sb, projScales[pName])
				ts = append(ts, rawT{base + ".scale", []uint64{1}, 0, sb.Bytes()})
			}
		case "mxfp4":
			rb, _ := linalg.GGMLRowBytes(linalg.KindMXFP4, in)
			raw := make([]byte, out*rb)
			for i := range raw {
				raw[i] = byte(rng.Uint32())
			}
			for b := 0; b < len(raw); b += 17 {
				raw[b] = byte(118 + rng.IntN(4))
			}
			ts = append(ts, rawT{base + ".weight", []uint64{uint64(in), uint64(out)}, 39, raw})
		case "iq2_s", "iq1_m", "iq3_xxs", "iq3_s", "iq4_nl", "iq4_xs", "q2_0", "iq1_s", "iq2_xxs", "iq2_xs":
			ggufType := map[string]struct {
				kind   linalg.Kind
				typ    uint32
				bbytes int
			}{
				"q2_0":    {linalg.KindQ2_0, 42, 18},
				"iq1_s":   {linalg.KindIQ1S, 19, 50},
				"iq1_m":   {linalg.KindIQ1M, 29, 56},
				"iq2_xxs": {linalg.KindIQ2XXS, 16, 66},
				"iq2_xs":  {linalg.KindIQ2XS, 17, 74},
				"iq2_s":   {linalg.KindIQ2S, 22, 82},
				"iq3_xxs": {linalg.KindIQ3XXS, 18, 98},
				"iq3_s":   {linalg.KindIQ3S, 21, 110},
				"iq4_nl":  {linalg.KindIQ4NL, 20, 18},
				"iq4_xs":  {linalg.KindIQ4XS, 23, 136},
			}[kind]
			rb, _ := linalg.GGMLRowBytes(ggufType.kind, in)
			raw := make([]byte, out*rb)
			for i := range raw {
				raw[i] = byte(rng.Uint32())
			}
			for b := 0; b < len(raw); b += ggufType.bbytes {
				switch kind {
				case "iq1_m":
					d := []uint16{0x1800, 0x1C00, 0x2000}[rng.IntN(3)]
					raw[b+49] = (raw[b+49] & 0x0F) | byte((d&0x000F)<<4)
					raw[b+51] = (raw[b+51] & 0x0F) | byte(d&0x00F0)
					raw[b+53] = (raw[b+53] & 0x0F) | byte((d>>4)&0x00F0)
					raw[b+55] = (raw[b+55] & 0x0F) | byte((d>>8)&0x00F0)
				case "iq4_nl":
					binary.LittleEndian.PutUint16(raw[b:], []uint16{0x1000, 0x1400, 0x1800}[rng.IntN(3)])
				case "iq3_xxs":
					binary.LittleEndian.PutUint16(raw[b:], []uint16{0x0C00, 0x1000, 0x1400}[rng.IntN(3)])
				default:
					binary.LittleEndian.PutUint16(raw[b:], []uint16{0x1800, 0x1C00, 0x2000}[rng.IntN(3)])
				}
			}
			ts = append(ts, rawT{base + ".weight", []uint64{uint64(in), uint64(out)}, ggufType.typ, raw})
		case "f32":
			ts = append(ts, f32T(base+".weight", small, uint64(in), uint64(out)))
		default:
			t.Fatalf("unknown test kind %q", kind)
		}
	}

	for l, k := range layerKinds {
		b := fmt.Sprintf("blk.%d.", l)
		ts = append(ts, f32T(b+"attn_norm.weight", one, hidden), f32T(b+"ffn_norm.weight", one, hidden))
		addProj(l, "attn_q", hidden, heads*hd, k)
		addProj(l, "attn_k", hidden, kvHeads*hd, k)
		addProj(l, "attn_v", hidden, kvHeads*hd, k)
		addProj(l, "attn_output", heads*hd, hidden, k)
		addProj(l, "ffn_gate", hidden, inter, k)
		addProj(l, "ffn_up", hidden, inter, k)
		addProj(l, "ffn_down", inter, hidden, k)
		if arch == "qwen3" {
			ts = append(ts, f32T(b+"attn_q_norm.weight", one, hd), f32T(b+"attn_k_norm.weight", one, hd))
		}
	}

	wU32(&hdr, 0x46554747)
	wU32(&hdr, 3)
	wU64(&hdr, uint64(len(ts)))
	wU64(&hdr, uint64(len(kvs)))
	for _, k := range kvs {
		wStr(&hdr, k.key)
		wU32(&hdr, k.typ)
		hdr.Write(k.val)
	}
	for _, tn := range ts {
		for data.Len()%32 != 0 {
			data.WriteByte(0)
		}
		wStr(&hdr, tn.name)
		wU32(&hdr, uint32(len(tn.dims)))
		for _, d := range tn.dims {
			wU64(&hdr, d)
		}
		wU32(&hdr, tn.typ)
		wU64(&hdr, uint64(data.Len()))
		data.Write(tn.raw)
	}
	for hdr.Len()%32 != 0 {
		hdr.WriteByte(0)
	}
	dir := filepath.Join(t.TempDir(), "testdata")
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(dir, fmt.Sprintf("native-dense-%s-%s", arch, strings.Join(layerKinds, "_"))+".gguf")
	if err := os.WriteFile(p, append(hdr.Bytes(), data.Bytes()...), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// TestNativeDense_cudaEndToEnd verifies Options.NativeDense end-to-end on CUDA across all twelve native low-bit dense
// GGUF formats (including NVFP4 scalar .scale companions and mixed native+quant layers): resident admission, post-pool
// margin accounting, multi-token greedy generation, and per-position logit parity against CPU NativeDense.
func TestNativeDense_cudaEndToEnd(t *testing.T) {
	if dev, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no cuda device: %v", err)
	} else {
		dev.ReleaseObjects()
	}
	ctx := context.Background()
	prompt := []int{3, 17, 42, 7, 91, 12}

	collectGen := func(t *testing.T, m *decoder.Model, maxTok int) []int {
		t.Helper()
		ch, g := m.Generate(ctx, prompt, maxTok, decoder.SamplingParams{})
		var out []int
		for id := range ch {
			out = append(out, id)
		}
		if err := g.Err(); err != nil {
			t.Fatalf("Generate: %v", err)
		}
		return out
	}
	argmax := func(v []float32) int {
		best := 0
		for i := 1; i < len(v); i++ {
			if v[i] > v[best] {
				best = i
			}
		}
		return best
	}
	cosine := func(a, b []float32) float64 {
		var dot, na, nb float64
		for i := range a {
			dot += float64(a[i]) * float64(b[i])
			na += float64(a[i]) * float64(a[i])
			nb += float64(b[i]) * float64(b[i])
		}
		return dot / math.Sqrt(math.Max(na*nb, 1e-30))
	}

	for _, tc := range []struct {
		name       string
		arch       string
		kinds      []string
		withScales bool
		quant      string
	}{
		{"llama_nvfp4_scaled_int8int8", "llama", []string{"nvfp4"}, true, "int8int8"},
		{"qwen3_nvfp4_scaled_int8int8", "qwen3", []string{"nvfp4"}, true, "int8int8"},
		{"llama_mxfp4_int8int8", "llama", []string{"mxfp4"}, false, "int8int8"},
		{"llama_q2_0_int8int8", "llama", []string{"q2_0"}, false, "int8int8"},
		{"qwen3_iq1_s_int8int8", "qwen3", []string{"iq1_s"}, false, "int8int8"},
		{"llama_iq1_m_int8int8", "llama", []string{"iq1_m"}, false, "int8int8"},
		{"llama_iq2_xxs_int8int8", "llama", []string{"iq2_xxs"}, false, "int8int8"},
		{"qwen3_iq2_xs_int8int8", "qwen3", []string{"iq2_xs"}, false, "int8int8"},
		{"qwen3_iq2_s_int8int8", "qwen3", []string{"iq2_s"}, false, "int8int8"},
		{"llama_iq3_xxs_int8int8", "llama", []string{"iq3_xxs"}, false, "int8int8"},
		{"qwen3_iq3_s_int8int8", "qwen3", []string{"iq3_s"}, false, "int8int8"},
		{"llama_iq4_nl_int8int8", "llama", []string{"iq4_nl"}, false, "int8int8"},
		{"llama_iq4_xs_int8int8", "llama", []string{"iq4_xs"}, false, "int8int8"},
		{"llama_mixed_gsq_rco_f32_int8int8", "llama", []string{"nvfp4", "iq4_xs", "iq3_s", "f32"}, true, "int8int8"},
		{"qwen3_mixed_nvfp4_f32_int4", "qwen3", []string{"nvfp4", "f32"}, true, "int4"},
		{"llama_mixed_nvfp4_f32_q4k", "llama", []string{"nvfp4", "f32"}, true, "q4k"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := writeNativeDenseTestGGUF(t, tc.arch, tc.kinds, tc.withScales)
			cpuM, err := decoder.Load(path, decoder.Options{
				Backend: "cpu", Quant: tc.quant, NativeDense: true, DirectLoad: true,
			})
			if err != nil {
				t.Fatalf("cpu native load: %v", err)
			}
			defer cpuM.Close()

			cuM, err := decoder.Load(path, decoder.Options{
				Backend: "cuda", Quant: tc.quant, NativeDense: true, DirectLoad: true, ResidentContext: 64,
			})
			if err != nil {
				t.Fatalf("cuda load: %v", err)
			}
			defer cuM.Close()

			dp := cuM.DecodePath()
			if !cuM.ResidentActive() || !strings.HasPrefix(dp, "cuda-resident (") {
				t.Fatalf("DecodePath() = %q (resident=%v, decline=%q), want cuda-resident", dp, cuM.ResidentActive(), cuM.ResidentDecline())
			}

			wantToks := collectGen(t, cpuM, 8)
			gotToks := collectGen(t, cuM, 8)
			if !slices.Equal(gotToks, wantToks) {
				t.Fatalf("greedy Generate cuda=%v != cpu=%v", gotToks, wantToks)
			}

			prefixes := make([][]int, len(prompt))
			for i := range prompt {
				prefixes[i] = prompt[:i+1]
			}
			cpuLogits, err := cpuM.PromptLogitsMany(ctx, prefixes)
			if err != nil {
				t.Fatalf("cpu PromptLogitsMany: %v", err)
			}
			cuLogits, err := cuM.PromptLogitsMany(ctx, prefixes)
			if err != nil {
				t.Fatalf("cuda PromptLogitsMany: %v", err)
			}
			minCos := 1.0
			for i := range prompt {
				c := cosine(cuLogits[i], cpuLogits[i])
				minCos = min(minCos, c)
				if c < 0.9999 {
					t.Fatalf("pos %d: cosine vs cpu-native %.7f < 0.9999", i, c)
				}
				if argmax(cuLogits[i]) != argmax(cpuLogits[i]) {
					t.Fatalf("pos %d: argmax cuda=%d != cpu=%d (cos=%.7f)", i, argmax(cuLogits[i]), argmax(cpuLogits[i]), c)
				}
			}
			t.Logf("%s: path=%q minCos=%.7f tokens=%v", tc.name, dp, minCos, gotToks)
		})
	}
}
