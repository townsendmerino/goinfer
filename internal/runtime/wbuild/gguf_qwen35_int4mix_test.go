package wbuild_test

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/goinfer/decoder/config"
	"github.com/townsendmerino/goinfer/internal/runtime/families"
	"github.com/townsendmerino/goinfer/internal/runtime/wbuild"
)

// writeF32GGUF writes a v3 GGUF with no metadata and every tensor F32, dims in GGUF order (dims[0] innermost).
func writeF32GGUF(t *testing.T, path string, tensors map[string][]int) {
	t.Helper()
	names := make([]string, 0, len(tensors))
	for n := range tensors {
		names = append(names, n)
	}
	sort.Strings(names)
	le := binary.LittleEndian
	var hdr []byte
	hdr = le.AppendUint32(hdr, 0x46554747) // "GGUF"
	hdr = le.AppendUint32(hdr, 3)
	hdr = le.AppendUint64(hdr, uint64(len(names)))
	hdr = le.AppendUint64(hdr, 0)
	var data []byte
	seed := uint32(1)
	for _, n := range names {
		dims := tensors[n]
		hdr = le.AppendUint64(hdr, uint64(len(n)))
		hdr = append(hdr, n...)
		hdr = le.AppendUint32(hdr, uint32(len(dims)))
		cnt := 1
		for _, d := range dims {
			hdr = le.AppendUint64(hdr, uint64(d))
			cnt *= d
		}
		hdr = le.AppendUint32(hdr, 0) // F32
		for len(data)%32 != 0 {
			data = append(data, 0)
		}
		hdr = le.AppendUint64(hdr, uint64(len(data)))
		for range cnt {
			seed = seed*1664525 + 1013904223
			v := float32(int32(seed>>8)%2001-1000) / 10000
			data = le.AppendUint32(data, math.Float32bits(v))
		}
	}
	for len(hdr)%32 != 0 {
		hdr = append(hdr, 0)
	}
	if err := os.WriteFile(path, append(hdr, data...), 0o600); err != nil {
		t.Fatal(err)
	}
}

// TestBuildWeightsFromGGUF_qwen35Int4mixQuantizesAttention: a Qwen3.5 (qwen3_5_moe) GGUF at int4mix gives its Gated
// DeltaNet projections (InProjQKV, InProjZ, OutProj) and gated-attention projections int8, with the FFN bulk at int4
// (MatmulQuant), as the fit guard prices them. They were passed the raw int4mix mode, which the quantizer does not
// handle, and stayed f32.
func TestBuildWeightsFromGGUF_qwen35Int4mixQuantizesAttention(t *testing.T) {
	cfg, err := config.Load(os.DirFS(filepath.Join("..", "..", "..", "testdata", "qwen35-tiny")), "config.json")
	if err != nil {
		t.Fatal(err)
	}
	arch, _, err := families.Resolve(cfg)
	if err != nil {
		t.Fatal(err)
	}
	q := arch.Qwen35
	if q == nil || arch.MoE == nil {
		t.Fatalf("fixture is not a qwen3.5 MoE (Qwen35=%v MoE=%v)", q != nil, arch.MoE != nil)
	}
	h, v := arch.HiddenDim, arch.VocabSize
	keyDim, valueDim := q.NumKeyHeads*q.KeyHeadDim, q.NumValueHeads*q.ValueHeadDim
	convDim, numV := 2*keyDim+valueDim, q.NumValueHeads
	ne, mi, si := arch.MoE.NumExperts, arch.MoE.IntermediateDim, arch.MoE.SharedIntermediateDim
	ts := map[string][]int{"token_embd.weight": {h, v}, "output_norm.weight": {h}, "output.weight": {h, v}}
	for i := range arch.NumLayers {
		p := fmt.Sprintf("blk.%d.", i)
		ts[p+"attn_norm.weight"] = []int{h}
		ts[p+"post_attention_norm.weight"] = []int{h}
		if arch.IsLinearLayer(i) {
			ts[p+"attn_qkv.weight"] = []int{h, convDim}
			ts[p+"attn_gate.weight"] = []int{h, valueDim}
			ts[p+"ssm_alpha.weight"] = []int{h, numV}
			ts[p+"ssm_beta.weight"] = []int{h, numV}
			ts[p+"ssm_conv1d.weight"] = []int{q.ConvKernel, convDim}
			ts[p+"ssm_a"] = []int{numV}
			ts[p+"ssm_dt.bias"] = []int{numV}
			ts[p+"ssm_norm.weight"] = []int{q.ValueHeadDim}
			ts[p+"ssm_out.weight"] = []int{valueDim, h}
		} else {
			shd := arch.HeadDim
			ts[p+"attn_q.weight"] = []int{h, arch.NumHeads * shd * 2}
			ts[p+"attn_k.weight"] = []int{h, arch.NumKVHeads * shd}
			ts[p+"attn_v.weight"] = []int{h, arch.NumKVHeads * shd}
			ts[p+"attn_output.weight"] = []int{arch.NumHeads * shd, h}
			ts[p+"attn_q_norm.weight"] = []int{shd}
			ts[p+"attn_k_norm.weight"] = []int{shd}
		}
		ts[p+"ffn_gate_inp.weight"] = []int{h, ne}
		ts[p+"ffn_gate_exps.weight"] = []int{h, mi, ne}
		ts[p+"ffn_up_exps.weight"] = []int{h, mi, ne}
		ts[p+"ffn_down_exps.weight"] = []int{mi, h, ne}
		ts[p+"ffn_gate_shexp.weight"] = []int{h, si}
		ts[p+"ffn_up_shexp.weight"] = []int{h, si}
		ts[p+"ffn_down_shexp.weight"] = []int{si, h}
		ts[p+"ffn_gate_inp_shexp.weight"] = []int{h}
	}
	path := filepath.Join(t.TempDir(), "qwen35-tiny.gguf")
	writeF32GGUF(t, path, ts)
	g, err := gguf.OpenGGUF(path)
	if err != nil {
		t.Fatal(err)
	}
	w, err := wbuild.BuildWeightsFromGGUF(cfg, arch, g, wbuild.QuantInt4Mix, false, true, false, false, nil, "", nil, wbuild.Hooks{})
	if err != nil {
		t.Fatal(err)
	}
	var lin, full = -1, -1
	for i := range arch.NumLayers {
		if arch.IsLinearLayer(i) && lin < 0 {
			lin = i
		} else if !arch.IsLinearLayer(i) && full < 0 {
			full = i
		}
	}
	d, a := w.Layers[lin].Delta, w.Layers[full].QAttn
	ex, sh := w.Layers[lin].Experts[0], w.Layers[lin].SharedExpert
	for _, c := range []struct {
		name string
		kind fmt.Stringer
		want string
	}{
		{fmt.Sprintf("layer %d delta.InProjQKV", lin), d.InProjQKV.Kind(), "int8"},
		{fmt.Sprintf("layer %d delta.InProjZ", lin), d.InProjZ.Kind(), "int8"},
		{fmt.Sprintf("layer %d delta.OutProj", lin), d.OutProj.Kind(), "int8"},
		{fmt.Sprintf("layer %d qattn.QProj", full), a.QProj.Kind(), "int8"},
		{fmt.Sprintf("layer %d qattn.KProj", full), a.KProj.Kind(), "int8"},
		{fmt.Sprintf("layer %d qattn.VProj", full), a.VProj.Kind(), "int8"},
		{fmt.Sprintf("layer %d qattn.OProj", full), a.OProj.Kind(), "int8"},
		{fmt.Sprintf("layer %d expert 0 gate", lin), ex.Gate.Kind(), "int4"},
		{fmt.Sprintf("layer %d expert 0 up", lin), ex.Up.Kind(), "int4"},
		{fmt.Sprintf("layer %d expert 0 down", lin), ex.Down.Kind(), "int4"},
		{fmt.Sprintf("layer %d shared expert gate", lin), sh.Gate.Kind(), "int4"},
		{fmt.Sprintf("layer %d shared expert up", lin), sh.Up.Kind(), "int4"},
		{fmt.Sprintf("layer %d shared expert down", lin), sh.Down.Kind(), "int4"},
	} {
		if got := c.kind.String(); got != c.want {
			t.Errorf("%s is %s under int4mix, want %s (MatmulQuant: attention int8, FFN bulk int4)", c.name, got, c.want)
		}
	}
}
