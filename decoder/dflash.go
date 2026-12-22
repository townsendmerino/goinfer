package decoder

import (
	"github.com/townsendmerino/goinfer/internal/runtime/blockdraft"
	"github.com/townsendmerino/goinfer/internal/runtime/cpuengine"
)

type (
	DFlashContext            = blockdraft.Context
	DSparkDrafter            = blockdraft.DSpark
	DrafterRows              = blockdraft.DrafterRows
	DrafterLayerRows         = blockdraft.DrafterLayerRows
	StreamedDrafterWeights   = blockdraft.StreamedDrafterWeights
	StreamingDrafterHost     = blockdraft.StreamingDrafterHost
	ReleasableDrafterWeights = blockdraft.ReleasableDrafterWeights
	// DFlashDrafter is an imported z-lab DFlash block drafter.
	DFlashDrafter struct{ *blockdraft.DFlash }
)

var (
	ErrDrafterReleased                                  = blockdraft.ErrReleased
	ErrDrafterStreamed                                  = blockdraft.ErrStreamed
	LoadDSparkDrafter                                   = blockdraft.LoadDSpark
	DrafterResidentBytesEstimate                        = blockdraft.EstimateResidentBytes
	DrafterKVBytesPerPosition                           = blockdraft.KVBytesPerPosition
	_                            StreamedDrafterWeights = (*DFlashDrafter)(nil)
	_                            BlockDrafterWeights    = (*DSparkDrafter)(nil)
)

func wrapDFlash(d *blockdraft.DFlash, err error) (*DFlashDrafter, error) {
	if err != nil {
		return nil, err
	}
	return &DFlashDrafter{DFlash: d}, nil
}

func LoadDFlashDrafter(dir string) (*DFlashDrafter, error) {
	return wrapDFlash(blockdraft.LoadDFlash(dir))
}
func OpenDFlashDrafter(dir string) (*DFlashDrafter, error) {
	return wrapDFlash(blockdraft.OpenDFlash(dir))
}
func (d *DFlashDrafter) EmbedBlock(m *Model, ids []int) [][]float32 {
	return d.EmbedBlockWith(ids, m.DrafterEmbedBlock)
}
func (d *DFlashDrafter) DraftIDs(m *Model, rows [][]float32) []int {
	return d.DraftIDsWith(func() cpuengine.Backend { return m.be }, rows, m.DrafterHeadLogits)
}

// DrafterHeadLogits applies the TARGET's LM head to one already-normed hidden row and
// returns next-token logits over the target vocabulary. It is the output end that a
// drafter shipping no `lm_head` of its own (DFlash) borrows from the target.
//
// It deliberately does NOT apply the target's final norm — the drafter has already
// applied its OWN `norm`, and running both would be a second normalization the reference
// does not do. That is the only difference from logitsFromHidden, and it is why this
// cannot just call it. The post-head transforms (Gemma softcap, Granite logit scale) ARE
// applied, mirroring the reference's compute_logits.
//
// Declared here rather than in model.go on purpose: model.go is in the parity manifest's core set, and adding a
// drafter-only accessor there would re-stale every family's deps_hash for a function no existing forward calls.
func (m *Model) DrafterHeadLogits(h []float32) []float32 {
	arch := m.w.Arch
	logits := make([]float32, arch.VocabSize)
	if arch.TiedLMHead {
		cpuengine.Matmul(m.be, &m.w.Embed, h, logits, 1)
	} else {
		cpuengine.Matmul(m.be, &m.w.LMHead, h, logits, 1)
	}
	if arch.LogitScale != 0 && arch.LogitScale != 1 {
		inv := float32(1 / arch.LogitScale)
		for i := range logits {
			logits[i] *= inv
		}
	}
	if arch.FinalLogitSoftcap > 0 {
		cpuengine.SoftcapParallel(logits, float32(arch.FinalLogitSoftcap))
	}
	return logits
}

// DrafterEmbedBlock fills the drafter's block input with the TARGET's token embeddings —
// the input end DFlash borrows. ids must be blockSize long (slot 0 the anchor, the rest
// the mask token).
func (m *Model) DrafterEmbedBlock(ids []int) [][]float32 {
	rows := make([][]float32, len(ids))
	for i, id := range ids {
		rows[i] = make([]float32, m.w.Arch.HiddenDim)
		m.embedToken(id, rows[i])
	}
	return rows
}
