//go:build darwin && goinfer_testhooks

package metal

import (
	"context"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
)

// TestQKNormPostRoPE_pagedMoEEqualsResident holds the paged generic MoE's own attention encoder to the all-resident one on a
// family whose QK-norm follows the rotation (Hunyuan): the paged build's decode and its layer-major prefill equal the
// resident build's decode bit for bit. The resident build's decode runs the program's operations in order, so it is the
// reference. The batched step's half of the same contract is TestKVPages_everyResidentFixture's step comparison.
func TestQKNormPostRoPE_pagedMoEEqualsResident(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	const dir = "../../decoder/testdata/hunyuan-moe-tiny"
	if _, err := os.Stat(dir + "/model.safetensors"); err != nil {
		t.Skipf("no fixture: %v", err)
	}
	load := func(slots int) (*decoder.Model, *metalResident) {
		m, err := decoder.Load(dir, decoder.Options{Backend: "metal", Quant: "int4", MoECacheSlots: slots})
		if err != nil {
			t.Fatalf("load, %d slots: %v", slots, err)
		}
		t.Cleanup(func() { m.Close() })
		a, ok := m.ResidentForwardForTest().(*metalResident)
		if !ok {
			t.Fatalf("%d slots: no Metal resident: %s", slots, m.ResidentDecline())
		}
		if paged := a.r.moe != nil && a.r.moe.paged; paged != (slots > 0) {
			t.Fatalf("%d slots: paged %v", slots, paged)
		}
		return m, a
	}
	mAll, all := load(0)
	_, paged := load(3)

	const n = 9
	embs := make([][]float32, n)
	for i := range embs {
		embs[i] = mAll.EmbedResidentForTest((i*29 + 7) % 256)
	}
	var want [][]float32
	for i, e := range embs {
		l, err := all.Forward(e, i)
		if err != nil {
			t.Fatal(err)
		}
		want = append(want, slices.Clone(l))
	}
	same := func(what string, i int, got []float32) {
		t.Helper()
		diff := 0
		for k := range want[i] {
			if math.Float32bits(want[i][k]) != math.Float32bits(got[k]) {
				diff++
			}
		}
		if diff != 0 || len(got) != len(want[i]) {
			t.Errorf("%s, position %d: %d of %d logits differ from the resident build's decode", what, i, diff, len(want[i]))
		}
	}
	for i, e := range embs {
		l, err := paged.Forward(e, i)
		if err != nil {
			t.Fatal(err)
		}
		same("paged decode", i, l)
	}
	if !paged.moeLayerMajor() {
		t.Fatal("the paged build does not take the layer-major prefill")
	}
	paged.Reset()
	got, err := paged.PrefillLast(context.Background(), embs, 0)
	if err != nil {
		t.Fatal(err)
	}
	same("paged layer-major prefill", n-1, got)
}

// TestQKNormPostRoPE_promptEqualsDecode holds a post-RoPE-norm family's prompt, as a load with the default step options runs
// it, to the single-token decode: the batched prefill pass does not implement the family, so the prompt runs on the batched
// step.
func TestQKNormPostRoPE_promptEqualsDecode(t *testing.T) {
	if _, err := CreateSystemDefaultDevice(); err != nil {
		t.Skipf("no metal device: %v", err)
	}
	const dir = "../../decoder/testdata/hunyuan-dense-tiny"
	if _, err := os.Stat(dir + "/model.safetensors"); err != nil {
		t.Skipf("no fixture: %v", err)
	}
	m, err := decoder.Load(dir, decoder.Options{Backend: "metal", Quant: "int4"})
	if err != nil {
		t.Fatalf("load: %v", err)
	}
	defer m.Close()
	a, ok := m.ResidentForwardForTest().(*metalResident)
	if !ok {
		t.Fatalf("no Metal resident: %s", m.ResidentDecline())
	}
	if a.r.prefillOK || !a.stepPrefill() {
		t.Fatalf("the prompt does not run on the step (batched pass %v, step %v), so this holds nothing", a.r.prefillOK, a.stepPrefill())
	}
	const n = 9
	embs := make([][]float32, n)
	for i := range embs {
		embs[i] = m.EmbedResidentForTest((i*29 + 7) % 256)
	}
	var want []float32
	for i, e := range embs {
		l, err := a.Forward(e, i)
		if err != nil {
			t.Fatal(err)
		}
		want = slices.Clone(l)
	}
	a.Reset()
	got, err := a.PrefillLast(context.Background(), embs, 0)
	if err != nil {
		t.Fatal(err)
	}
	diff := 0
	for k := range want {
		if math.Float32bits(want[k]) != math.Float32bits(got[k]) {
			diff++
		}
	}
	if diff != 0 || len(got) != len(want) {
		t.Errorf("%d of %d logits of a %d-token prompt differ from decoding it a token at a time", diff, len(want), n)
	}
}
