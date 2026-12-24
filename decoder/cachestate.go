package decoder

import "github.com/townsendmerino/goinfer/internal/runtime/cpuengine"

// The cache-state grid: every kind of per-sequence state a
// KVCache can hold, against every lifecycle path that has to know about it, with what that path does with it. It
// guards against a kind of state a lifecycle path never accounted for (Mamba-2 and DeltaNet state across a reset,
// LFM2's conv window, Bailing Hybrid's KDA state, the adapter that built a reused prefix), which an audit would
// otherwise find after it shipped, one path at a time (docs/measurements/audit-classes-2026-10-08.md).
//
// Two things make the grid fail closed rather than document intent:
//
//   - TestKVCache_everyFieldHasAState fails the commit that adds a KVCache field without saying
//     which kind of state it is (or that it is geometry, not state), and
//     TestCacheStateGrid_everyCellDeclared fails a kind with an undeclared lifecycle cell. A sixth
//     recurrent kind cannot land the way KDA did.
//   - The paths READ the grid: Snapshot refuses, and a partial TruncateTo reports inexact, for
//     every kind the grid marks so (holdsStateHandled), instead of each site hand-listing kinds.
//
// The behaviour behind each declaration is checked against real caches in cachestate_test.go, so
// a cell that says "refused" and is not fails there.

// cacheState is one kind of state a KVCache can hold.
type cacheState string

const (
	statePositional  cacheState = "positional KV"          // keys/vals per position on global (append-forever) layers
	stateRing        cacheState = "sliding-window ring"    // local layers' physical rings (rings, localAny)
	stateInt8KV      cacheState = "int8 KV + scales"       // keysQ/valsQ/keyScale/valScale under KVQuant i8
	stateMLALatent   cacheState = "MLA latent"             // DeepSeek/Kimi compressed-KV latent per position
	stateDeltaNet    cacheState = "DeltaNet state"         // Gated DeltaNet conv window + matrix state (recurrent)
	stateShortConv   cacheState = "short-conv window"      // LFM2's rolling conv window (recurrent)
	stateMamba2      cacheState = "Mamba-2 state"          // conv window + SSM state (recurrent)
	stateKDA         cacheState = "KDA state"              // Bailing Hybrid's three conv windows + matrix state (recurrent)
	stateInkling2    cacheState = "Inkling 2 conv windows" // each visit's four short-convolution windows (recurrent)
	stateQwen4       cacheState = "Qwen4 state"            // GDN + QSA indexer + PLE history (recurrent)
	stateImageBlocks cacheState = "image blocks"           // VL position ranges that attend bidirectionally
	stateMRoPE       cacheState = "m-RoPE positions"       // Qwen2.5-VL per-position (t,h,w) rotary positions + delta
	stateDeepstack   cacheState = "deepstack rows"         // Qwen3-VL visual rows added after early layers during the image prefill
	stateCapture     cacheState = "capture rows"           // per-forward hidden-state capture (EAGLE, sub-layer test hooks)
	stateTree        cacheState = "tree-verify mask"       // tree attention mask and row positions (tested plumbing; unset in production)
	stateAdapter     cacheState = "LoRA adapter binding"   // the compute-time adapter this stream projects through
)

// cacheStates is every kind, in the grid's display order. TestCacheStateGrid_everyCellDeclared
// fails a kind that is declared in the grid but missing here, or the reverse.
var cacheStates = []cacheState{
	statePositional, stateRing, stateInt8KV, stateMLALatent,
	stateDeltaNet, stateShortConv, stateMamba2, stateKDA, stateInkling2, stateQwen4,
	stateImageBlocks, stateMRoPE, stateDeepstack,
	stateCapture, stateTree, stateAdapter,
}

// lifecyclePath is a place a sequence's state must survive, be cleared, or be refused.
type lifecyclePath string

const (
	lcRewind       lifecyclePath = "partial rewind"       // KVCache.TruncateTo(p), 0 < p < Pos()
	lcReset        lifecyclePath = "full reset"           // KVCache.TruncateTo(0): Session.Reset, sessionLRU eviction
	lcSnapshot     lifecyclePath = "snapshot"             // Session.Snapshot / Model.LoadSession
	lcReuse        lifecyclePath = "session prefix reuse" // Session.rewindForReuse
	lcSpecRollback lifecyclePath = "speculative rollback" // Model.specRollbackSafe and the rollback TruncateTo sites
	// The KV manager's paths over a resident's sequences (resident_reuse.go, internal/kvmgr). The same kinds of state
	// live in a resident's slot as in a KVCache, so the same grid declares what each of these does with them.
	lcPublish lifecyclePath = "publish" // a completed generation's rows enter the index: residentCommitIDs -> kvmgr.Slots.Commit
	lcShare   lifecyclePath = "share"   // a request takes rows a sequence already holds: residentAcquireSlot -> kvmgr.Slots.Score
	lcEvict   lifecyclePath = "evict"   // a slot's rows stop being a known sequence's: residentForgetIDs, or the slot given to another prompt
	// The recurrent checkpoint's two paths (recurrent_checkpoint.go): the save at the end of a prefill, and the restore at that position.
	lcCkptSave    lifecyclePath = "checkpoint save"    // residentCheckpointSave, after the prefill and before the first decode step
	lcCkptRestore lifecyclePath = "checkpoint restore" // residentCheckpointRestore, when kvmgr's scoreRecurrentTokens returns the checkpoint's c
)

// lifecyclePaths is every path, in display order.
var lifecyclePaths = []lifecyclePath{lcRewind, lcReset, lcSnapshot, lcReuse, lcSpecRollback, lcPublish, lcShare, lcEvict, lcCkptSave, lcCkptRestore}

// stateHandling is what a lifecycle path does with a kind of state.
type stateHandling string

const (
	hExact              stateHandling = "exact"                // rewound or restored per position
	hExactUnlessWrapped stateHandling = "exact unless wrapped" // exact until a ring wraps; then the path reports inexact itself
	hInexact            stateHandling = "inexact → cold"       // no per-position history: the path reports inexact and the caller cold-prefills
	hCleared            stateHandling = "cleared"              // zeroed or dropped
	hPersisted          stateHandling = "persisted"            // written by Snapshot and restored by LoadSession
	hRefused            stateHandling = "refused"              // the path declines while this kind is held (Snapshot → nil, rollback unsafe)
	hKept               stateHandling = "kept"                 // survives on purpose; the cell's reason says why that is right
	hTransient          stateHandling = "transient"            // built and dropped inside one forward or call; never live at this boundary
	hCallerBound        stateHandling = "caller-bound"         // not carried by this path; the caller must re-establish it (the reason names who does)
	hColdOnMismatch     stateHandling = "cold on mismatch"     // reuse only when it matches what the cached prefix was built under
)

// stateCell is one declaration: what the path does, and why that is correct. why is required for
// every handling except the self-evident exact/persisted/cleared ones.
type stateCell struct {
	h   stateHandling
	why string
}

// cacheStateGrid is the declaration. Every kind × every path has a cell.
var cacheStateGrid = map[cacheState]map[lifecyclePath]stateCell{
	statePositional: {
		lcRewind:       {hExact, ""},
		lcReset:        {hCleared, ""},
		lcSnapshot:     {hPersisted, ""},
		lcReuse:        {hExact, ""},
		lcSpecRollback: {hExact, ""},
		lcPublish:      {hExact, "the full blocks of a completed generation become immutable and are indexed under their chain hash; the partial tail stays its sequence's own"},
		lcShare:        {hExact, "rows match on token ids under an equal root, and the last token is always recomputed"},
		lcEvict:        {hCleared, ""},
		lcCkptSave:     {hKept, "not copied: the rows stay in the slot by position"},
		lcCkptRestore:  {hExact, "truncated to c by position: the prefill from c overwrites what lies past it, and attention reads pos+1 keys"},
	},
	stateRing: {
		lcRewind:       {hExactUnlessWrapped, "ring.truncate returns false for a wrapped ring rewound by more than one position (C1), other than to the row the session kept (Ring.SetRewind); TruncateTo passes it on"},
		lcReset:        {hCleared, ""},
		lcSnapshot:     {hPersisted, "the snapshot writes each ring's physical rows and count (C2), not the rows kept for a rewind: a restored session rewinds as an unkept one does"},
		lcReuse:        {hExactUnlessWrapped, "rewindForReuse resumes at the row the last turn kept (Session.keepRewind), else goes cold on an inexact TruncateTo"},
		lcSpecRollback: {hRefused, "specRollbackSafe refuses every SlidingWindow > 0 model: rollback sites do not consume an inexact rewind (audit C-04)"},
		lcPublish:      {hExactUnlessWrapped, "a resident may keep only a window of these layers' rows; the block is published and the resident answers for what it still holds"},
		lcShare:        {hExactUnlessWrapped, "residentReuseFloor asks the resident (ReusableKV): a prefix whose window was dropped is served as 0, and the prompt is prefilled whole"},
		lcEvict:        {hCleared, ""},
		lcCkptSave:     {hKept, "not copied: the ring stays in the slot"},
		lcCkptRestore:  {hExactUnlessWrapped, "exact while the window holds what c attends to; once dropped, ReusableKV's floor sends the request cold before any restore"},
	},
	stateInt8KV: {
		lcRewind:       {hExact, ""},
		lcReset:        {hCleared, ""},
		lcSnapshot:     {hPersisted, ""},
		lcReuse:        {hExact, ""},
		lcSpecRollback: {hExact, ""},
		lcPublish:      {hExact, "the scales are stored with the rows they scale"},
		lcShare:        {hColdOnMismatch, "the KV element type is in the root every block is keyed under: rows of another precision match nothing"},
		lcEvict:        {hCleared, ""},
		lcCkptSave:     {hKept, "not copied: the rows stay in the slot by position"},
		lcCkptRestore:  {hExact, "truncated to c by position, as the f32 rows"},
	},
	stateMLALatent: {
		lcRewind:       {hExact, "TruncateTo re-slices the per-layer latent by latentDim"},
		lcReset:        {hCleared, ""},
		lcSnapshot:     {hRefused, "the snapshot format does not carry the latent store"},
		lcReuse:        {hExact, ""},
		lcSpecRollback: {hExact, ""},
		lcPublish:      {hExact, "the latent is the row its group stores"},
		lcShare:        {hExact, "as positional rows"},
		lcEvict:        {hCleared, ""},
		lcCkptSave:     {hKept, "not copied: the rows stay in the slot by position"},
		lcCkptRestore:  {hExact, "truncated to c by position, as the f32 rows"},
	},
	stateDeltaNet:  recurrentCells,
	stateShortConv: recurrentCells,
	stateMamba2:    recurrentCells,
	stateKDA:       recurrentCells,
	stateInkling2:  recurrentCells,
	stateQwen4:     recurrentCells,
	stateImageBlocks: {
		lcRewind:       {hInexact, "the blocks are position ranges with no per-position rewind; a rewind below one would let new text attend bidirectionally"},
		lcReset:        {hCleared, "resetMultimodal (audit M-25)"},
		lcSnapshot:     {hRefused, "the snapshot format does not carry image blocks"},
		lcReuse:        {hInexact, "follows the rewind; a CPU session's image turn clears the blocks and sets its own (Session.rewindImages)"},
		lcSpecRollback: {hTransient, "the speculative loops take text prompts; nothing they run puts an image block in their cache"},
		lcPublish:      {hExact, "each span's content hash, offset and length are in the key of every block it touches"},
		lcShare:        {hColdOnMismatch, "a span is taken whole, and only when the request claims the same image at the same place; otherwise the match stops at its start"},
		lcEvict:        {hCleared, "residentForgetIDs drops the bound sequence's image blocks with its ids, always"},
		lcCkptSave:     {hKept, "the checkpoint copies only the recurrent state; the blocks stay in the slot's record, which the commit writes with the prompt the state was saved at (GenerateQwenVLDeepstackSpans saves at Keep's cut, moved to an image's start when it falls inside one, or else at the prompt's end)"},
		lcCkptRestore:  {hColdOnMismatch, "a hit at c needs every image before c claimed again at the same place with the same content hash, and none across c (kvmgr's imagesAgreeThrough); an image after c is the suffix's"},
	},
	stateMRoPE: {
		lcRewind:       {hInexact, "positions and the decode delta are set by the image prefill and have no per-position rewind"},
		lcReset:        {hCleared, "resetMultimodal (audit M-25)"},
		lcSnapshot:     {hRefused, "the snapshot format does not carry m-RoPE positions"},
		lcReuse:        {hInexact, "follows the rewind; a CPU session's image turn clears them and sets its own prompt's (Session.rewindImages), the rows before the reused point being the same tokens and images"},
		lcSpecRollback: {hTransient, "the speculative loops take text prompts; nothing they run sets m-RoPE positions in their cache"},
		lcPublish:      {hCallerBound, "the positions of published rows are in their K rows and follow from the image spans, which are in the key; the decode delta is not stored"},
		lcShare:        {hCallerBound, "GenerateQwenVL recomputes the positions and the delta from the prompt's placeholder run and image grid on every call"},
		lcEvict:        {hCleared, "nothing of it is kept outside the rows"},
		lcCkptSave:     {hKept, "not copied: the rows carry their positions, and GenerateQwenVLDeepstackSpans recomputes the decode delta from the prompt on every call"},
		lcCkptRestore:  {hColdOnMismatch, "the rows' positions before c follow from the image spans there, which must be the same images (stateImageBlocks' cell); the delta is recomputed from the prompt"},
	},
	stateDeepstack: {
		lcRewind:       {hTransient, "GenerateQwenVL sets the rows for the image prefill and clears them right after (generate_vl.go)"},
		lcReset:        {hTransient, "cleared after the prefill that set them"},
		lcSnapshot:     {hTransient, "cleared after the prefill that set them"},
		lcReuse:        {hTransient, "cleared after the prefill that set them"},
		lcSpecRollback: {hTransient, "cleared after the prefill that set them"},
		lcPublish:      {hTransient, "cleared after the prefill that set them"},
		lcShare:        {hTransient, "cleared after the prefill that set them"},
		lcEvict:        {hTransient, "cleared after the prefill that set them"},
		lcCkptSave:     {hTransient, "cleared after the prefill that set them"},
		lcCkptRestore:  {hTransient, "cleared after the prefill that set them"},
	},
	stateCapture: {
		lcRewind:       {hTransient, "captured rows are overwritten by every forward before anything reads them"},
		lcReset:        {hTransient, "overwritten by every forward"},
		lcSnapshot:     {hTransient, "overwritten by every forward"},
		lcReuse:        {hTransient, "overwritten by every forward"},
		lcSpecRollback: {hTransient, "overwritten by every forward"},
		lcPublish:      {hTransient, "overwritten by every forward; a hidden-state route never commits (it calls residentForgetIDs)"},
		lcShare:        {hTransient, "overwritten by every forward"},
		lcEvict:        {hTransient, "overwritten by every forward"},
		lcCkptSave:     {hTransient, "overwritten by every forward"},
		lcCkptRestore:  {hTransient, "overwritten by every forward"},
	},
	stateTree: {
		lcRewind:       {hTransient, "nothing in production sets the tree fields since EAGLE tree drafting was removed (be9aeea8, 2026-09-24); only tests do, on caches they own"},
		lcReset:        {hTransient, "unset in production (be9aeea8)"},
		lcSnapshot:     {hTransient, "unset in production (be9aeea8)"},
		lcReuse:        {hTransient, "unset in production (be9aeea8)"},
		lcSpecRollback: {hTransient, "unset in production (be9aeea8)"},
		lcPublish:      {hTransient, "unset in production (be9aeea8)"},
		lcShare:        {hTransient, "unset in production (be9aeea8)"},
		lcEvict:        {hTransient, "unset in production (be9aeea8)"},
		lcCkptSave:     {hTransient, "unset in production (be9aeea8)"},
		lcCkptRestore:  {hTransient, "unset in production (be9aeea8)"},
	},
	stateAdapter: {
		lcRewind:       {hKept, "the adapter is the stream's binding, not sequence state: positions are rewound under the same projections"},
		lcReset:        {hKept, "a reset session keeps its adapter; serve's per-adapter session LRUs rely on it"},
		lcSnapshot:     {hPersisted, "format v3 records the adapter name; LoadSession rebinds it, or refuses when the model has not loaded it"},
		lcReuse:        {hColdOnMismatch, "rewindForReuse goes cold when the bound adapter is not the one the cached prefix was built under"},
		lcSpecRollback: {hKept, "a rollback stays under the same projections"},
		lcPublish:      {hKept, "the adapter's identity is in the root every block of the sequence is keyed under"},
		lcShare:        {hColdOnMismatch, "another adapter, or none, is another root: nothing matches (rule 4 of resident_reuse.go)"},
		lcEvict:        {hKept, "the binding is the generation's, not the slot's"},
		lcCkptSave:     {hKept, "the adapter is in the root the sequence, and so its checkpoint, is keyed under"},
		lcCkptRestore:  {hColdOnMismatch, "another adapter, or none, is another root: Score matches nothing"},
	},
}

// recurrentCells is the row every recurrent kind shares: state mutated in place per token, with no
// per-position history (hasRecurrentState's own comment).
var recurrentCells = map[lifecyclePath]stateCell{
	lcRewind:       {hInexact, "mutated in place per token; no per-position history to rewind to"},
	lcReset:        {hCleared, "resetRecurrent (audit C-01, C-03)"},
	lcSnapshot:     {hRefused, "the snapshot format does not carry recurrent state"},
	lcReuse:        {hInexact, "follows the rewind; rewindForReuse goes cold"},
	lcSpecRollback: {hRefused, "specRollbackSafe refuses every model with recurrent state on a loop that rolls back with TruncateTo; BlockSpec on a resident whose fold path serves every recurrent layer (RecurrentSpecAvailable, SP2: Gated DeltaNet on CUDA) verifies without writing it and folds the committed rows in"},
	lcPublish:      {hKept, "the state is not in any block: it stays live in the resident, which is why such a model has one slot (residentSlotCount)"},
	lcShare:        {hInexact, "a strict extension of the whole sequence continues from where the state stopped; a request that matches it only through its checkpoint restarts from there (lcCkptRestore); on a resident whose prefix snapshots carry the state (KVSnapshotterAvailable.KVSnapshotRecurrent: CUDA and Metal, Gated-DeltaNet, Mamba-2 and short-conv), a prompt that repeats a snapshot's exact prefix restores it and continues (B35, kvsnap.go); anything else is cold"},
	lcEvict:        {hCleared, "the resident re-zeroes it at position 0 of the prefill that follows; the sequence's checkpoint record goes with it"},
	lcCkptSave:     {hExact, "the resident copies every recurrent layer's state and conv window at c, the end of the prompt (RecurrentCheckpointBytes); one that cannot copy every recurrent kind the model has keeps none. A CPU session's image turn copies Gated DeltaNet states and LFM2's short-conv windows (Session.saveCheckpoint), and keeps none for another kind"},
	lcCkptRestore:  {hExact, "copied back whole at c, conv window included; the prefill continues from c"},
}

// kvCacheFieldState names the kind of state each KVCache field belongs to. Fields that are geometry,
// counters or scratch rather than per-sequence state are in kvCacheNotState instead, with a reason.
// TestKVCache_everyFieldHasAState fails a field that is in neither.
var kvCacheFieldState = map[string]cacheState{
	"KeysBuf": statePositional, "ValsBuf": statePositional, "Stride": statePositional, "PosN": statePositional, "ManualPos": statePositional,
	"KeysH": statePositional, "ValsH": statePositional, // the same rows at f16 (KVQuant f16)
	"Rings": stateRing, "LocalAny": stateRing,
	"Quant": stateInt8KV, "KeysQ": stateInt8KV, "ValsQ": stateInt8KV, "KeyScale": stateInt8KV, "ValScale": stateInt8KV,
	"MLALatent": stateMLALatent,
	"Delta":     stateDeltaNet, "Conv": stateShortConv, "Mamba": stateMamba2, "KDA": stateKDA, "Ink": stateInkling2, "Qwen4": stateQwen4,
	"ImgBlocks": stateImageBlocks,
	"MRopePos":  stateMRoPE, "MRopeDelta": stateMRoPE, "Deepstack": stateDeepstack,
	"CaptureLayers": stateCapture, "Captured": stateCapture, "LayerInputs": stateCapture,
	"SubCapture": stateCapture, "SubAttn": stateCapture, "SubMLP": stateCapture, "SubMLPPre": stateCapture, "SubCtx": stateCapture, "SubPLE": stateCapture, "Interp": stateCapture,
	"TreeRowPos": stateTree, "TreeMask": stateTree,
	"LoRALayers": stateAdapter,
}

var kvCacheNotState = map[string]string{
	"NumLayers":       "geometry, fixed at NewCache",
	"KVDim":           "geometry, fixed at NewCache",
	"Window":          "geometry: the ring capacity, fixed at NewCache",
	"HeadDim":         "geometry, fixed at NewCache",
	"LatentDim":       "geometry: the MLA latent width, fixed at NewCache",
	"RecurrentResets": "a counter of resetRecurrent calls, for tests (audit R-16)",
	"Scr":             "per-stream scratch buffers, overwritten by every forward",
	"PlanRows":        "the current request's planned size, set by every generation before its prefill; capacity only",
	"RowCeiling":      "the context size the current request may grow to, set with planRows; capacity only",
	"RegrownBytes":    "bytes a growth dropped within the position being appended, zeroed at its last layer",
	"SkipAppend":      "geometry: the layers that reserve no append-forever capacity, fixed at NewCache",
	"Cost":            "the cost counters a forward charges (internal/cost); nil is off. What a forward cost, not what the sequence holds",
	"CostPhase":       "the phase the cost counters charge, set with cost",
	"RowPad":          "geometry: the row pad the global layers' rows carry, fixed at NewCache; the share paths copy it with the rows",
	"F16InPlaceReads": "a counter of how decode read the f16 rows, not what the sequence holds",
	"Knobs":           "the owning model's operator-knob snapshot, set at NewCache; configuration the forward reads, not what the sequence holds",
	"Seams":           "the owning model's test seams, stamped at every call (Model.cpuCache); configuration, zero in production",
}

// holdsState reports whether c currently holds kind s. "Holds" follows allocation, as
// hasRecurrentState does: a recurrent kind is held from NewCache on, whether or not a token has run.
func (c *KVCache) holdsState(s cacheState) bool { return holdsCacheState(&c.c, c.lora, s) }

func holdsCacheState(cc *cpuengine.Cache, lora *loraRuntime, s cacheState) bool {
	switch s {
	case statePositional:
		return len(cc.KeysBuf) > 0 || len(cc.KeysQ) > 0 || len(cc.KeysH) > 0
	case stateRing:
		return cc.LocalAny
	case stateInt8KV:
		return cc.Quant == kvI8
	case stateMLALatent:
		return len(cc.MLALatent) > 0
	case stateDeltaNet:
		return cc.Delta != nil
	case stateShortConv:
		return cc.Conv != nil
	case stateMamba2:
		return cc.Mamba != nil
	case stateKDA:
		return cc.KDA != nil
	case stateInkling2:
		return cc.Ink != nil
	case stateQwen4:
		return cc.Qwen4 != nil
	case stateImageBlocks:
		return len(cc.ImgBlocks) > 0
	case stateMRoPE:
		return cc.MRopePos != nil || cc.MRopeDelta != 0
	case stateDeepstack:
		return cc.Deepstack != nil
	case stateCapture:
		return cc.CaptureLayers != nil || cc.SubCapture || cc.LayerInputs != nil || cc.Interp != nil
	case stateTree:
		return cc.TreeMask != nil || cc.TreeRowPos != nil
	case stateAdapter:
		return lora != nil
	}
	// An unknown kind is held: every caller asks "may I proceed", and the safe answer for a kind
	// this switch does not know is no. TestCacheStateGrid_holdsStateKnowsEveryKind keeps it unreached.
	return true
}

// holdsStateHandled reports whether c holds any kind whose cell on path p is h. It is how the
// lifecycle paths read the grid instead of hand-listing kinds.
func (c *KVCache) holdsStateHandled(p lifecyclePath, h stateHandling) bool {
	return holdsCacheStateHandled(&c.c, c.lora, p, h)
}

func holdsCacheStateHandled(cc *cpuengine.Cache, lora *loraRuntime, p lifecyclePath, h stateHandling) bool {
	for _, s := range cacheStates {
		if cacheStateGrid[s][p].h == h && holdsCacheState(cc, lora, s) {
			return true
		}
	}
	return false
}

func init() {
	cpuengine.SetInexactRewindCheck(func(cc *cpuengine.Cache) bool { return holdsCacheStateHandled(cc, nil, lcRewind, hInexact) })
}
