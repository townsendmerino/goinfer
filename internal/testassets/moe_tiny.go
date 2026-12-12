package testassets

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"strings"
	"time"
)

// MoETinyExperts and MoETinyExpertElems are WriteMoETinyGGUF's routed experts in its one MoE layer and the elements of each
// expert's three projections together.
const (
	MoETinyExperts     = 4
	MoETinyExpertElems = 3 * 64 * 2048
)

// WriteMoETinyGGUF writes, to dst, a two-layer GLM-4.5 MoE .gguf that carries a tokenizer, so the sidecar transcode takes it:
// a dense layer, then one MoE layer of MoETinyExperts routed experts (two used a token) and a shared one. Each expert
// projection is 64x2048, which at int4 still spans several 16 KiB pages: a load that maps its sidecar has expert bytes to
// page, where the committed tiny fixtures' experts fit inside one page and are never priced. The file is backdated an hour,
// as a real source is older than the sidecar built from it. Written, not committed: its weights are no family's fixture.
func WriteMoETinyGGUF(dst string) error {
	const arch, hidden, heads, kvHeads, hd, inter, expInter, vocab = "glm4moe", 64, 4, 2, 16, 128, 2048, 64
	const tU32, tF32, tBool, tStr, tArr = 4, 6, 7, 8, 9
	le := binary.LittleEndian
	var hdr, data bytes.Buffer
	u32 := func(b *bytes.Buffer, v uint32) { _ = binary.Write(b, le, v) }
	u64 := func(b *bytes.Buffer, v uint64) { _ = binary.Write(b, le, v) }
	str := func(b *bytes.Buffer, s string) { u64(b, uint64(len(s))); b.WriteString(s) }
	type kv struct {
		key string
		put func()
	}
	kvU32 := func(k string, v uint32) kv { return kv{arch + "." + k, func() { u32(&hdr, tU32); u32(&hdr, v) }} }
	kvF32 := func(k string, v float32) kv {
		return kv{arch + "." + k, func() { u32(&hdr, tF32); u32(&hdr, math.Float32bits(v)) }}
	}
	kvs := []kv{
		{"general.architecture", func() { u32(&hdr, tStr); str(&hdr, arch) }},
		kvU32("context_length", 128), kvU32("embedding_length", hidden), kvU32("block_count", 2),
		kvU32("attention.head_count", heads), kvU32("attention.head_count_kv", kvHeads),
		kvU32("attention.key_length", hd), kvU32("attention.value_length", hd),
		kvF32("attention.layer_norm_rms_epsilon", 1e-6),
		kvU32("feed_forward_length", inter), kvU32("expert_feed_forward_length", expInter),
		kvU32("expert_count", MoETinyExperts), kvU32("expert_used_count", 2), kvU32("expert_shared_count", 1),
		kvU32("leading_dense_block_count", 1), kvF32("expert_weights_scale", 1),
		{arch + ".expert_weights_norm", func() { u32(&hdr, tBool); hdr.WriteByte(1) }},
		kvU32("rope.dimension_count", hd/2), kvF32("rope.freq_base", 10000), kvU32("vocab_size", vocab),
		{"tokenizer.ggml.model", func() { u32(&hdr, tStr); str(&hdr, "gpt2") }},
		{"tokenizer.ggml.tokens", func() {
			u32(&hdr, tArr)
			u32(&hdr, tStr)
			u64(&hdr, vocab)
			for i := range vocab {
				str(&hdr, string(rune('a'+i%26))+strings.Repeat("x", i/26))
			}
		}},
	}
	type tensor struct {
		name string
		dims []uint64 // GGUF order: in-features first
		one  bool     // a norm weight: all ones
	}
	mat := func(name string, dims ...uint64) tensor { return tensor{name, dims, false} }
	norm := func(name string, n uint64) tensor { return tensor{name, []uint64{n}, true} }
	ts := []tensor{mat("token_embd.weight", hidden, vocab), norm("output_norm.weight", hidden), mat("output.weight", hidden, vocab)}
	for l := range 2 {
		p := fmt.Sprintf("blk.%d.", l)
		ts = append(ts, norm(p+"attn_norm.weight", hidden),
			mat(p+"attn_q.weight", hidden, heads*hd), norm(p+"attn_q_norm.weight", hd),
			mat(p+"attn_k.weight", hidden, kvHeads*hd), norm(p+"attn_k_norm.weight", hd),
			mat(p+"attn_v.weight", hidden, kvHeads*hd), mat(p+"attn_output.weight", heads*hd, hidden),
			norm(p+"post_attention_norm.weight", hidden))
		if l == 0 {
			ts = append(ts, mat(p+"ffn_gate.weight", hidden, inter), mat(p+"ffn_up.weight", hidden, inter), mat(p+"ffn_down.weight", inter, hidden))
			continue
		}
		ts = append(ts, mat(p+"ffn_gate_inp.weight", hidden, MoETinyExperts), tensor{p + "exp_probs_b.bias", []uint64{MoETinyExperts}, false},
			mat(p+"ffn_gate_exps.weight", hidden, expInter, MoETinyExperts), mat(p+"ffn_up_exps.weight", hidden, expInter, MoETinyExperts),
			mat(p+"ffn_down_exps.weight", expInter, hidden, MoETinyExperts),
			mat(p+"ffn_gate_shexp.weight", hidden, expInter), mat(p+"ffn_up_shexp.weight", hidden, expInter), mat(p+"ffn_down_shexp.weight", expInter, hidden))
	}
	u32(&hdr, 0x46554747) // "GGUF"
	u32(&hdr, 3)
	u64(&hdr, uint64(len(ts)))
	u64(&hdr, uint64(len(kvs)))
	for _, k := range kvs {
		str(&hdr, k.key)
		k.put()
	}
	for ti, t := range ts {
		for data.Len()%32 != 0 {
			data.WriteByte(0)
		}
		str(&hdr, t.name)
		u32(&hdr, uint32(len(t.dims)))
		n := 1
		for _, d := range t.dims {
			u64(&hdr, d)
			n *= int(d)
		}
		u32(&hdr, 0) // F32
		u64(&hdr, uint64(data.Len()))
		buf := make([]byte, 4*n)
		for i := range n {
			v := float32(1)
			if !t.one {
				v = float32(0.05 * math.Sin(float64(ti*7919+i)))
			}
			le.PutUint32(buf[4*i:], math.Float32bits(v))
		}
		data.Write(buf)
	}
	for hdr.Len()%32 != 0 {
		hdr.WriteByte(0)
	}
	if err := os.WriteFile(dst, append(hdr.Bytes(), data.Bytes()...), 0o644); err != nil {
		return err
	}
	old := time.Now().Add(-time.Hour)
	return os.Chtimes(dst, old, old)
}
