//go:build darwin

package metal

import (
	"slices"
	"testing"

	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/embeddinggemma2"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/multimodal"
)

// G-S8c: this build's live tower registrations equal Metal's row of
// multimodal's declaration, and Metal implements the hybrid image prefill exactly where decoder declares it, so the
// support table's Metal column is true. Planted: a declaration with one tower dropped must be reported.
func TestSupportTable_metalDeclarations(t *testing.T) {
	var extra []string
	if slices.Contains(embeddinggemma2.AudioAccelerators(), "metal") {
		extra = append(extra, multimodal.TowerGemma4Audio)
	}
	if slices.Contains(embeddinggemma2.Accelerators(), "metal") {
		extra = append(extra, multimodal.TowerEmbeddingGemma2)
	}
	live, declared := multimodal.LiveTowers("metal", extra...), multimodal.DeclaredTowers("metal")
	if missing, undeclared := multimodal.TowerDrift(live, declared); len(missing)+len(undeclared) > 0 {
		t.Errorf("Metal towers: declared but not registered %v, registered but not declared %v (live %v)", missing, undeclared, live)
	}
	_, hybrid := any((*metalResident)(nil)).(decoder.ResidentHybridMRoPEPrefill)
	if hybrid != decoder.HybridImagePrefillDeclared("metal", false) {
		t.Errorf("Metal implements ResidentHybridMRoPEPrefill: %v; decoder declares it for Metal: %v", hybrid, decoder.HybridImagePrefillDeclared("metal", false))
	}
	if reg := slices.Contains(whisper.Devices(), "metal"); reg != multimodal.WhisperDecoderDeclared("metal") {
		t.Errorf("Metal registers a Whisper decoder device: %v; multimodal declares one: %v", reg, multimodal.WhisperDecoderDeclared("metal"))
	}
	if _, undeclared := multimodal.TowerDrift(live, declared[1:]); len(undeclared) != 1 || undeclared[0] != declared[0] {
		t.Errorf("planted: a tower dropped from the declaration (%s) was not reported as registered but undeclared: %v", declared[0], undeclared)
	}
}

// TestTowerBudget_countsWhatIsLoaded: a buffer this process holds on the GPU comes off the budget the next tower is checked
// against.
func TestTowerBudget_countsWhatIsLoaded(t *testing.T) {
	d, err := gpu.CreateSystemDefaultDevice()
	if err != nil {
		t.Skipf("no metal device: %v", err)
	}
	defer func() { d.ReleaseAll(); d.ReleaseObjects() }()
	before, ok := towerBudget()
	if !ok {
		t.Fatal("no budget on a machine with a Metal device")
	}
	const held = 64 << 20
	b := d.NewBufferLenOn(mem.LineTest, held/4)
	after, _ := towerBudget()
	if got := before - after; got < held*9/10 {
		t.Errorf("with %d bytes held the budget fell by %d", b.Len()*4, got)
	}
}
