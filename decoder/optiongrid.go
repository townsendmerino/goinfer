package decoder

// The option grid: every decoder.Options field against every
// execution path, with what that path does with it and the evidence. It guards against a load option that no guard on
// some path knew about (docs/measurements/audit-classes-2026-10-08.md).
//
// A combination that runs without a test that drives it is declared ogUntested and keeps running; TestOptionGrid_ratchet
// holds the number of such cells at a ceiling that can only come down. What fails closed is the registry itself: a new
// Options field fails TestOptionGrid_everyOptionClassified until it is classified on every path, and a cell that claims
// a test or a decline must name one that exists.

import "maps"

// ogPath is an execution path an option can reach.
type ogPath string

const (
	pathCPUDecode        ogPath = "CPU decode"                 // per-token forward on the CPU (and the sequential prefill)
	pathCPUBatchPrefill  ogPath = "CPU batched prefill"        // forwardN over a prompt (canBatchN)
	pathCPUBatchDecode   ogPath = "CPU batched decode"         // concurrent generations joined into one forward (EnableCPUBatch)
	pathResidentDecode   ogPath = "GPU resident decode"        // CUDA / Metal / WebGPU resident per-token decode
	pathResidentPrefill  ogPath = "GPU resident prefill"       // a resident's batched prefill (PrefillPath on each resident)
	pathSpecVerify       ogPath = "speculative verify"         // the speculative loops' verify step (SpecDecodeConflict, specRollbackSafe)
	pathSessionLifecycle ogPath = "session reuse and snapshot" // Session prefix reuse, Snapshot / LoadSession
)

// ogPaths is every path, in display order.
var ogPaths = []ogPath{
	pathCPUDecode, pathCPUBatchPrefill, pathCPUBatchDecode,
	pathResidentDecode, pathResidentPrefill, pathSpecVerify, pathSessionLifecycle,
}

// ogHandling is what a path does with an option.
type ogHandling string

const (
	ogTested ogHandling = "tested" // honoured, and `test` drives the option through this path
	// "Drives" is strict (CLAUDE.md: a test that supplies its own calling convention vouches for the unit, not
	// for the system): the test sets the option through Options (or the public entry that sets it) and runs the
	// path. A test that sets the internal field itself shows the path works, not that the option reaches it.
	ogDeclined ogHandling = "declined"           // the path refuses the option at `decline`; `test` (optional) shows it does
	ogUntested ogHandling = "admitted, untested" // runs today with no test that drives it; counted by the ratchet
	ogNA       ogHandling = "n/a"                // the option does not reach this path; `why` says why
)

// ogCell is one declaration.
type ogCell struct {
	h       ogHandling
	test    string // a Test function in this repository (any module) that drives the cell
	decline string // the function where the path refuses the option
	why     string
	// cuda is CUDA's own evidence for this path, per option value, where it differs from the cell's (which names the other residents').
	cuda []ogValueCell
}

// ogValueCell is one option value's declaration on one backend.
type ogValueCell struct {
	value string
	ogCell
}

func ogTestedBy(test string) ogCell { return ogCell{h: ogTested, test: test} }
func ogDeclinedAt(decline, test string) ogCell {
	return ogCell{h: ogDeclined, decline: decline, test: test}
}
func ogUntestedCell() ogCell { return ogCell{h: ogUntested} }

// ogWithCUDA is c with CUDA's own per-value evidence beside it.
func ogWithCUDA(c ogCell, cuda ...ogValueCell) ogCell {
	c.cuda = cuda
	return c
}
func ogNACell(why string) ogCell       { return ogCell{h: ogNA, why: why} }
func ogAll(c ogCell) map[ogPath]ogCell { return ogFill(nil, c) }
func ogFill(m map[ogPath]ogCell, c ogCell) map[ogPath]ogCell {
	out := map[ogPath]ogCell{}
	for _, p := range ogPaths {
		if v, ok := m[p]; ok {
			out[p] = v
		} else {
			out[p] = c
		}
	}
	return out
}

// ogCPUNA / ogResidentNA mark an option's other side n/a, quoting the option's own documentation.
func ogCPUNA(why string) map[ogPath]ogCell {
	return map[ogPath]ogCell{pathCPUDecode: ogNACell(why), pathCPUBatchPrefill: ogNACell(why), pathCPUBatchDecode: ogNACell(why)}
}

func ogResidentNA(why string) map[ogPath]ogCell {
	return map[ogPath]ogCell{pathResidentDecode: ogNACell(why), pathResidentPrefill: ogNACell(why)}
}

func ogMerge(ms ...map[ogPath]ogCell) map[ogPath]ogCell {
	out := map[ogPath]ogCell{}
	for _, m := range ms {
		maps.Copy(out, m)
	}
	return out
}

// ogLoadOnly is an Options field consumed while loading (planning, pricing, refusing, merging) and
// read by no execution path afterwards. Every path is n/a for it, for the reason given.
var ogLoadOnly = map[string]string{
	"noSelfTest":                   "the resident self-test's own fixture loads; read by the self-test at load",
	"planResidency":                "FitQuery's open of a .giw, PlanResidentLoad's open and the sidecar self-check's, which build no resident and are closed before they run anything",
	"seams":                        "test seams read while the weights are built and priced; a loaded model runs whatever was built",
	"DirectLoad":                   "chooses the file Load opens (the source or its sidecar .giw); the paths run whatever was opened",
	"LoRA":                         "merged into the base weights at load (\"merged into the base at load\"), so every path runs the merged weights; compute-time adapters are Session state, in the cache-state grid",
	"AcceptSlowMoE":                "an acknowledgement checked when a paged-MoE load is planned; a no-op afterwards",
	"RequireBackend":               "turns a backend's decline at load into Load's error; a loaded model runs whatever was built",
	"DisableFit":                   "selects load-time fit-by-default behaviour (resolveCtxCapFit, guardFit)",
	"ExtraResidentBytes":           "prices a companion allocation when the resident is planned",
	"ExtraResidentKVPerPosition":   "prices a companion allocation's K/V when the resident context is chosen",
	"Drafter":                      "tells ResolveKV at load that a block drafter will attach: auto stays f32 on CUDA, and an explicit f16 refuses",
	"LoadAbort":                    "checked between layers during a GGUF weight build, a .giw load and a backend's resident build; nil afterwards in effect",
	"BackendAuto":                  "tells a backend at load that \"auto\" chose it, so it may decline a precision it would requantize",
	"SidecarFor":                   "a planner's stand-in for the sidecar a load would build first: the weights in that sidecar's layout, the host copy as it maps them",
	"ResidentKVSlotsDefault":       "tells the backend at load that ResidentKVSlots is the caller's default, not a chosen count",
	"ResidentRecurrentStepDefault": "tells the backend at load that ResidentRecurrentStep is the caller's default, not a choice",
	"ResidentGemma4StepDefault":    "tells the backend at load that ResidentGemma4Step is the caller's default, not a choice",
	"EmbedInt4Default":             "resolved into EmbedInt4 at the top of Load (EmbedInt4For) and cleared, so no path reads it",
	"NativeExpertsDefault":         "resolved into NativeExperts at the top of Load (NativeExpertsFor) and cleared, so no path reads it",
	"FlashDecodeHD96Default":       "tells the backend at load that FlashDecodeHD96 is the caller's default, which CUDA and Metal apply only at a context of at most 4096",
	"attnSoftcapOff":               "a test seam applied in withResidency at load: it zeroes the arch's attention softcap before the CPU program and the resident are built; the paths run whatever was built",
	"keepGGUFPages":                "a test seam read once in withResidency after the resident build, choosing whether the host mapping's pages are advised away; no path reads it afterwards",
	"moeSlowFloor":                 "a test seam read when a paged or mapped MoE load is checked against the working-set floor, before its sidecar is built and at load",
	"MoECacheExpertsDefault":       "tells the Metal build at load that MoECacheExperts is the caller's default, so a routed MoE that does not fit resident takes the expert cache; the paths run whatever was built",
}

// ogGrid is the declaration for every Options field that reaches a path.
var ogGrid = map[string]map[ogPath]ogCell{
	"Backend": ogAll(ogNACell("selects which paths run; it is the row, not an input to one")),
	"Knobs": ogAll(ogNACell("routes per-model operator knobs by name to the code that reads each " +
		"(knobs.go); each knob is an environment read listed in testdata/env_reads.txt and owned there")),

	"Quant": ogFill(map[ogPath]ogCell{
		pathCPUDecode:        ogTestedBy("TestDecodeParityInt4"),
		pathCPUBatchPrefill:  ogTestedBy("TestOptionPath_cpuBatchedPrefill"),
		pathCPUBatchDecode:   ogTestedBy("TestOptionPath_cpuBatchedDecode"),
		pathSessionLifecycle: ogTestedBy("TestOptionPath_sessionSnapshot"),
		pathSpecVerify:       ogDeclinedAt("SpecDecodeConflict", "TestSpecDecodeConflict_refusesStagedWebGPUInt4"),
		pathResidentDecode:   ogTestedBy("TestOptionPathMetal_quant"),
		pathResidentPrefill:  ogTestedBy("TestOptionPathMetal_quant"),
	}, ogUntestedCell()),
	"EmbedInt4": ogFill(map[ogPath]ogCell{
		// TestOptionPath_cpuBatchedPrefill's sequential reference is this path (runLayers per token); a defect
		// planted in the decode-only embedding lookup turns it red.
		pathCPUDecode:        ogTestedBy("TestOptionPath_cpuBatchedPrefill"),
		pathCPUBatchDecode:   ogTestedBy("TestOptionPath_cpuBatchedDecode"),
		pathCPUBatchPrefill:  ogTestedBy("TestOptionPath_cpuBatchedPrefill"),
		pathSpecVerify:       ogTestedBy("TestOptionPath_specVerify"),
		pathSessionLifecycle: ogNACell("a weight format; the session's cache does not depend on it"),
		// Metal's resident needs an int8 embedding table; an int4 one is declined at build and runs on the CPU.
		pathResidentDecode:  ogDeclinedAt("int8BufOn", "TestOptionPathMetal_embedInt4Declines"),
		pathResidentPrefill: ogDeclinedAt("int8BufOn", "TestOptionPathMetal_embedInt4Declines"),
	}, ogUntestedCell()),
	"NativeExperts": ogFill(map[ogPath]ogCell{
		pathCPUDecode:        ogTestedBy("TestNativeExperts_tinyInkling2"),
		pathCPUBatchPrefill:  ogTestedBy("TestNativeExperts_batchedPaths"),
		pathSpecVerify:       ogTestedBy("TestNativeExperts_batchedPaths"),
		pathSessionLifecycle: ogNACell("a weight format; the session's cache does not depend on it"),
		// WebGPU refuses it at load; Metal and CUDA hold Inkling 2's native blocks and decline any other
		// family's (ggmlExpertsDecline, TestNativeExperts_gpuDeclines). An Inkling 2 visit is one token at a time
		// on both, so prefill is the same per-token path.
		pathResidentDecode: ogWithCUDA(ogTestedBy("TestInkling2_metalNativeExperts"),
			ogValueCell{"true", ogTestedBy("TestInkling2_cudaNativeExperts")}),
		pathResidentPrefill: ogWithCUDA(ogTestedBy("TestInkling2_metalNativeExperts"),
			ogValueCell{"true", ogTestedBy("TestInkling2_cudaNativeExperts")}),
	}, ogNACell("it applies to MoE models, which this path does not take (TestNativeExperts_batchedPaths asserts it)")),
	"NativeDense": map[ogPath]ogCell{
		pathCPUDecode:        ogTestedBy("TestNativeDense_forwardMatchesF32"),
		pathCPUBatchPrefill:  ogTestedBy("TestNativeDense_batchedPaths"),
		pathCPUBatchDecode:   ogTestedBy("TestNativeDense_batchedPaths"),
		pathSpecVerify:       ogTestedBy("TestNativeDense_batchedPaths"),
		pathSessionLifecycle: ogNACell("a weight format; the session's cache does not depend on it"),
		// Metal and CUDA run all twelve native low-bit dense kinds on f32 activations (CUDA sequentially for prefill);
		// WebGPU refuses NativeDense at load (checkNativeDenseLoad, TestNativeDense_refusals).
		pathResidentDecode:  ogWithCUDA(ogTestedBy("TestNativeDense_metalEndToEnd"), ogValueCell{"true", ogTestedBy("TestNativeDense_cudaEndToEnd")}),
		pathResidentPrefill: ogWithCUDA(ogTestedBy("TestNativeDense_metalEndToEnd"), ogValueCell{"true", ogTestedBy("TestNativeDense_cudaEndToEnd")}),
	},
	"ActQuantGroup": ogFill(map[ogPath]ogCell{
		pathCPUDecode: ogTestedBy("TestActQuantGroup_perModel"),
		// Tested on CUDA and WebGPU, the residents with per-group activation scales (WebGPU's twin:
		// TestActG32_phi3TinyResidentMatchesCPU). Metal declines the load to the CPU (actGroupResidentDecline).
		pathResidentDecode:   ogTestedBy("TestActGroup_phi3ResidentMatchesCPU"),
		pathResidentPrefill:  ogDeclinedAt("actGroupResidentDecline", "TestOptionPathMetal_actQuantGroupDeclines"),
		pathCPUBatchDecode:   ogTestedBy("TestOptionPath_cpuBatchedDecode"),
		pathCPUBatchPrefill:  ogTestedBy("TestOptionPath_cpuBatchedPrefill"),
		pathSpecVerify:       ogTestedBy("TestOptionPath_specVerify"),
		pathSessionLifecycle: ogNACell("an activation-quantization setting; the session's cache does not depend on it"),
	}, ogUntestedCell()),

	"KVQuant": ogMerge(
		map[ogPath]ogCell{
			// TestOptionPath_cpuBatchedPrefill's sequential reference is this path; a defect planted in the decode-only
			// int8 attention branch turns it red. (TestKVI8_genParity sets m.kvI8 itself, not through Options.)
			pathCPUDecode:        ogTestedBy("TestOptionPath_cpuBatchedPrefill"),
			pathCPUBatchPrefill:  ogTestedBy("TestOptionPath_cpuBatchedPrefill"), // TestKVI8_batchedPrefill sets m.kvI8 itself
			pathCPUBatchDecode:   ogTestedBy("TestOptionPath_cpuBatchedDecode"),
			pathSpecVerify:       ogTestedBy("TestOptionPath_specVerify"),
			pathSessionLifecycle: ogTestedBy("TestKVI8_snapshotRoundtrip"),
		},
		ogResidentNA("the CPU KV cache's precision (\"selects the CPU KV cache storage precision\"); a resident uses KVPrecision"),
	),
	// The cells name Metal's tests; CUDA's own are beside them (f16 by the CUDA f16 build's tests; i8, delivered on the dense families, by
	// the int8 build's). Every value's delivery, per backend and family, is docs/kv-precision-matrix.md.
	"KVPrecision": ogMerge(
		ogCPUNA("\"Ignored off the residency path\""),
		map[ogPath]ogCell{
			pathResidentDecode: ogWithCUDA(ogTestedBy("TestOptionPathMetal_kvPrecision"),
				ogValueCell{"f16", ogTestedBy("TestKV16_everyAttentionPathStaysCloseToF32")}, ogValueCell{"i8", ogTestedBy("TestKV8_G2exact_readersMatchTheCPUOnOneCache")}),
			pathResidentPrefill: ogWithCUDA(ogTestedBy("TestPrefill_int8KVOnThePass"),
				ogValueCell{"f16", ogTestedBy("TestKV16_everyAttentionPathStaysCloseToF32")}, ogValueCell{"i8", ogTestedBy("TestKV8_G2exact_readersMatchTheCPUOnOneCache")}),
			pathSpecVerify: ogWithCUDA(ogTestedBy("TestOptionPathMetal_kvPrecision"),
				ogValueCell{"i8", ogTestedBy("TestKV8_verifyIsSequentialDecode")}),
			pathSessionLifecycle: ogWithCUDA(ogTestedBy("TestOptionPathMetal_kvPrecision"),
				ogValueCell{"f16", ogTestedBy("TestKV7_restoreFull")}, ogValueCell{"i8", ogTestedBy("TestKV7_restoreFull")}),
		},
	),

	// Metal's expert cache: bit-identical to fully resident when both
	// prefill the same way. A paged model's prompt takes the layer-major prefill, bit-identical to sequential, so the
	// reference is the resident load with ExactPrefill (the default resident's batched f16 prefill differs, and only
	// --exact-prefill reproduces the paged one). int8 experts decline by name (errPagedExpertsNotInt4) rather than via a
	// recovered panic.
	"MoECacheExperts": ogMerge(
		ogCPUNA("\"CUDA and Metal residency; the CPU's expert paging is StreamWeights\""),
		map[ogPath]ogCell{
			pathResidentDecode:   ogTestedBy("TestMoECacheExperts_bitExactMetal"),
			pathResidentPrefill:  ogTestedBy("TestMoECacheExperts_bitExactMetal"),
			pathSpecVerify:       ogTestedBy("TestMoECacheExperts_specAndSessionMetal"),
			pathSessionLifecycle: ogTestedBy("TestMoECacheExperts_specAndSessionMetal"),
		},
	),
	// The CUDA expert cache's slots uploaded from pageable pages (docs/measurements/mem10-2026-11/README.md, "MEM10 opt-in: `--moe-experts-unpinned`"): the same bytes, so
	// every resident path is bit-identical to the pinned load on the paths it touches.
	// The CUDA expert cache's misses computed on the host CPU (docs/measurements/moe-cpu-misses-2026-12/README.md): a decode option.
	"MoECPUMisses": ogMerge(
		ogCPUNA("a CUDA expert-cache option (with MoECacheExperts); the CPU's expert paging is StreamWeights"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogTestedBy("TestMoECPUMisses_tinyMatchesTheCard"),
			pathResidentPrefill:  ogNACell("a batched prefill takes the expert-major path, on the card; the per-row loop it replaces runs decode's own steps"),
			pathSpecVerify:       ogNACell("verify rows take the batched pass, on the card; a recurrent family's verify loops over decode steps, which are the decode cell"),
			pathSessionLifecycle: ogNACell("a session's prefix, KV and snapshot hold no expert bytes; copies in flight are drained before the slots are freed"),
		},
	),
	// The CUDA expert cache's memory lent to a long prompt's passes: a prefill option.
	"MoEWidePrefill": ogMerge(
		ogCPUNA("a CUDA expert-cache option (with MoECacheExperts); the CPU's expert paging is StreamWeights"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogTestedBy("TestExpertLoan_bitExactTiny"),
			pathResidentPrefill:  ogTestedBy("TestExpertLoan_bitExactTiny"),
			pathSpecVerify:       ogNACell("a verify step is one pass of a few rows, under the length a loan starts at"),
			pathSessionLifecycle: ogNACell("a session's prefix, KV and snapshot hold no expert bytes; the slots are whole again before the prefill returns"),
		},
	),
	"MoEExpertsUnpinned": ogMerge(
		ogCPUNA("a CUDA expert-cache option (with MoECacheExperts); the CPU's expert paging is StreamWeights"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogTestedBy("TestMoEExpertsUnpinned_identityAndPricing"),
			pathResidentPrefill:  ogTestedBy("TestMoEExpertsUnpinned_identityAndPricing"),
			pathSpecVerify:       ogTestedBy("TestMoEExpertsUnpinned_identityAndPricing"),
			pathSessionLifecycle: ogNACell("it changes only where expert slots upload from; a session's prefix, KV and snapshot hold no expert bytes"),
		},
	),
	// A capped model on CUDA's flash-decode lane (docs/measurements/op1o2-fa-softcap-2026-11/README.md): decode and verify rows past the lane's
	// floor; the lane's eligibility, which both paths ask, is what the option changes.
	"FlashDecodeSoftcap": ogMerge(
		ogCPUNA("a CUDA flash-decode lane option; the CPU has no flash-decode lane"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogTestedBy("TestGemma2Softcap_lanesCUDA"),
			pathResidentPrefill:  ogNACell("the flash-decode lane serves decode and verify rows; a prompt's prefill keeps its kernels"),
			pathSpecVerify:       ogTestedBy("TestGemma2Softcap_lanesCUDA"),
			pathSessionLifecycle: ogNACell("it changes which kernel attends a decode row; a session's prefix, KV and snapshot are the same"),
		},
	),
	// A head-dim-96 model on CUDA's flash-decode lane (docs/measurements/fa-hd96-phi3-2026-11-22/README.md): the option changes only the
	// lane's eligibility, as FlashDecodeSoftcap does.
	"FlashDecodeHD96": ogMerge(
		ogCPUNA("a CUDA flash-decode lane option; the CPU has no flash-decode lane"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogTestedBy("TestFlashDecodeHD96_laneCUDA"),
			pathResidentPrefill:  ogNACell("the flash-decode lane serves decode and verify rows; a prompt's prefill keeps its kernels"),
			pathSpecVerify:       ogTestedBy("TestFlashDecodeHD96_laneCUDA"),
			pathSessionLifecycle: ogNACell("it changes which kernel attends a decode row; a session's prefix, KV and snapshot are the same"),
		},
	),
	"MoECacheSlots": ogMerge(
		ogCPUNA("\"Only meaningful with MoECacheExperts\", a residency option"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogTestedBy("TestMoECacheExperts_bitExactMetal"),
			pathResidentPrefill:  ogTestedBy("TestMoECacheExperts_bitExactMetal"),
			pathSpecVerify:       ogTestedBy("TestMoECacheExperts_specAndSessionMetal"),
			pathSessionLifecycle: ogTestedBy("TestMoECacheExperts_specAndSessionMetal"),
		},
	),

	// The tested cells are expert paging on an MoE .giw. StreamWeights on a dense .giw streams whole layers
	// instead (layerPager); that branch is held by TestLayerPaging_bitExact, which needs a downloaded GGUF.
	"StreamWeights": ogMerge(
		ogResidentNA("CPU expert paging of an mmap-backed .giw (\"the CPU's expert paging is StreamWeights\")"),
		map[ogPath]ogCell{
			pathCPUDecode:        ogTestedBy("TestOptionPath_moePaging"),
			pathCPUBatchPrefill:  ogTestedBy("TestOptionPath_moePaging"),
			pathCPUBatchDecode:   ogDeclinedAt("cpuBatchModelEligible", "TestOptionPath_moePagingDeclinesCPUBatch"),
			pathSpecVerify:       ogTestedBy("TestOptionPath_moePaging"),
			pathSessionLifecycle: ogNACell("pages weights, not the session's cache"),
		},
	),
	"WeightCacheBytes": ogMerge(
		ogResidentNA("the budget of StreamWeights, a CPU paging option"),
		map[ogPath]ogCell{
			pathCPUDecode:        ogTestedBy("TestOptionPath_moePaging"),
			pathCPUBatchPrefill:  ogTestedBy("TestOptionPath_moePaging"),
			pathCPUBatchDecode:   ogDeclinedAt("cpuBatchModelEligible", "TestOptionPath_moePagingDeclinesCPUBatch"),
			pathSpecVerify:       ogTestedBy("TestOptionPath_moePaging"),
			pathSessionLifecycle: ogNACell("budgets weights, not the session's cache"),
		},
	),
	"MoEPager": ogMerge(
		ogResidentNA("the CPU expert pager's backing mode"),
		map[ogPath]ogCell{
			pathCPUDecode:        ogTestedBy("TestOptionPath_moePaging"),
			pathCPUBatchPrefill:  ogTestedBy("TestOptionPath_moePaging"),
			pathCPUBatchDecode:   ogDeclinedAt("cpuBatchModelEligible", "TestOptionPath_moePagingDeclinesCPUBatch"),
			pathSpecVerify:       ogTestedBy("TestOptionPath_moePaging"),
			pathSessionLifecycle: ogNACell("pages weights, not the session's cache"),
		},
	),

	"ResidentContext": ogMerge(
		ogCPUNA("\"Ignored off the residency path\""),
		map[ogPath]ogCell{
			pathResidentDecode:   ogTestedBy("TestOptionPathMetal_neutralOptions"),
			pathResidentPrefill:  ogTestedBy("TestOptionPathMetal_neutralOptions"),
			pathSpecVerify:       ogTestedBy("TestOptionPathMetal_neutralOptions"),
			pathSessionLifecycle: ogTestedBy("TestOptionPathMetal_neutralOptions"),
		},
	),
	"ResidentKVSlots": ogMerge(
		ogCPUNA("asks a GPU-resident backend for independent KV caches"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogTestedBy("TestOptionPathMetal_neutralOptions"),
			pathResidentPrefill:  ogTestedBy("TestOptionPathMetal_neutralOptions"),
			pathSpecVerify:       ogTestedBy("TestOptionPathMetal_neutralOptions"),
			pathSessionLifecycle: ogTestedBy("TestOptionPathMetal_neutralOptions"),
		},
	),
	// CUDA's windowed KV: a sliding-window layer holds window+slack positions instead of the
	// context. Metal and WebGPU ignore it. The identity tests live in cuda/kvwindow_test.go (a GPU job, tags cuda goinfer_testhooks) and
	// compare logits bit for bit against the same load without the option.
	"KVShareOff": ogMerge(
		ogCPUNA("sharing chooses the rows a request starts from as it takes its session; the forward that follows is unchanged"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogNACell("a copy happens once, as a request takes its slot and before its prompt is prefilled; decode extends the slot's own rows"),
			pathResidentPrefill:  ogTestedBy("TestKV2_optionKVShareOff_resident"),
			pathSpecVerify:       ogNACell("sharing acts as a request takes its slot, before any speculative step"),
			pathSessionLifecycle: ogTestedBy("TestSessionLRU_sharesAPreamble"),
		},
	),
	"KVShareWait": ogMerge(
		ogCPUNA("the wait is the batched resident decode's, before a request takes its slot; a CPU session never waits for another's prefill"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogNACell("the wait ends before the request takes its slot and prefills; decode extends the slot's own rows"),
			pathResidentPrefill:  ogTestedBy("TestKVShareWait_sharesPrefixInFlight"),
			pathSpecVerify:       ogNACell("a speculative generation neither waits nor is waited for"),
			pathSessionLifecycle: ogNACell("a session's own KV is the CPU path's; this is the resident slot's"),
		},
	),
	"KVHostBytes": ogMerge(
		ogCPUNA("snapshots hold a GPU resident's KV in host memory; the CPU path keeps its own session LRU"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogNACell("a snapshot is taken after the prefill, before the first decode step, and restored before the prefill; decode extends the slot's own rows"),
			pathResidentPrefill:  ogTestedBy("TestKV7_optionKVHostBytes_resident"),
			pathSpecVerify:       ogNACell("snapshots act as a request takes its slot and as its prefill ends, before any speculative step"),
			pathSessionLifecycle: ogNACell("a session's own KV is the CPU path's; this is the resident slot's"),
		},
	),
	"KVDiskBytes": ogMerge(
		ogCPUNA("disk spillover holds evicted GPU resident snapshots; the CPU path keeps its own session LRU"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogNACell("eviction to disk and promotion back happen between requests around prefill; decode extends the slot's own rows"),
			pathResidentPrefill:  ogTestedBy("TestKV7_optionKVDiskBytes_resident"),
			pathSpecVerify:       ogNACell("disk spillover acts during snapshot eviction and restore around prefill, before any speculative step"),
			pathSessionLifecycle: ogNACell("a session's own KV is the CPU path's; this is the resident slot's"),
		},
	),
	"KVDiskDir": ogMerge(
		ogCPUNA("disk spillover holds evicted GPU resident snapshots; the CPU path keeps its own session LRU"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogNACell("eviction to disk and promotion back happen between requests around prefill; decode extends the slot's own rows"),
			pathResidentPrefill:  ogTestedBy("TestKV7_optionKVDiskBytes_resident"),
			pathSpecVerify:       ogNACell("disk spillover acts during snapshot eviction and restore around prefill, before any speculative step"),
			pathSessionLifecycle: ogNACell("a session's own KV is the CPU path's; this is the resident slot's"),
		},
	),
	"KVDemote": ogMerge(
		ogCPUNA("a released slot is a GPU resident's; the CPU path keeps its own session LRU"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogNACell("rows are promoted as a request takes its slot, before the prefill; decode extends the slot's own rows"),
			pathResidentPrefill:  ogTestedBy("TestKV7_demoteAndPromote"),
			pathSpecVerify:       ogNACell("promotion acts as a request takes its slot, before any speculative step"),
			pathSessionLifecycle: ogNACell("a session's own KV is the CPU path's; this is the resident slot's"),
		},
	),
	"ResidentWindowedKV": ogMerge(
		ogCPUNA("a CUDA resident's KV layout; the CPU cache keeps its own ring"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogTestedBy("TestWindowedKV_decodeIdentity"),
			pathResidentPrefill:  ogTestedBy("TestWindowedKV_prefillIdentity"),
			pathSpecVerify:       ogTestedBy("TestWindowedKV_verifyIdentity"),
			pathSessionLifecycle: ogTestedBy("TestWindowedKV_reuseFloor"),
		},
	),
	"ResidentMoEStep": ogMerge(
		ogCPUNA("admits a MoE model to the Metal resident's multi-sequence step; the CPU's batched decode is its own"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogTestedBy("TestOptionPathMetal_moeStep"), // through decoder.Load and Generate; TestMC3Step_moeBitIdentical is the step itself
			pathResidentPrefill:  ogTestedBy("TestMC3Step_moePromptRouteChangesNoOutput"),
			pathSpecVerify:       ogTestedBy("TestMC3Step_moeVerifyBitIdentical"),
			pathSessionLifecycle: ogNACell("chooses the kernels that run a step; a session's reuse rules do not depend on them"),
		},
	),
	"ResidentGemma4Step": ogMerge(
		ogCPUNA("admits a Gemma 4 dense model to the Metal resident's multi-sequence step; the CPU's batched decode is its own"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogTestedBy("TestOptionPathMetal_gemma4Step"), // through decoder.Load and Generate; TestMC3Step_gemma4BitIdentical is the step itself
			pathResidentPrefill:  ogNACell("a Gemma 4 model's logits are softcapped, so no prompt runs on the step (stepPrefill); its prefill is unchanged"),
			pathSpecVerify:       ogNACell("the step offers no verify to a model with a logit transform (stepPrefill)"),
			pathSessionLifecycle: ogNACell("chooses the kernels that run a step; a session's reuse rules do not depend on them"),
		},
	),
	"ResidentRecurrentStep": ogMerge(
		ogCPUNA("admits a Qwen3.5-family or Nemotron-H model to the Metal resident's multi-sequence step; the CPU's batched decode is its own"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogTestedBy("TestOptionPathMetal_recurrentStep"), // through decoder.Load and Generate; TestMC3Step_recurrentBitIdentical is the step itself
			pathResidentPrefill:  ogTestedBy("TestMC3Step_recurrentPromptRouteChangesNoOutput"),
			pathSpecVerify:       ogNACell("speculation refuses a family with recurrent state (specRollbackSafe), so no verify runs on the step"),
			pathSessionLifecycle: ogNACell("chooses the kernels that run a step; a session's reuse rules do not depend on them"),
		},
	),
	"ResidentPrefillChunk": ogMerge(
		ogCPUNA("chunks a resident's batched prefill under MC3"),
		map[ogPath]ogCell{
			pathResidentDecode:  ogNACell("chunks prefill; decode is one token"),
			pathResidentPrefill: ogTestedBy("TestOptionPathMetal_prefillChunk"), // chunks below the kernel floor are raised to it
			pathSpecVerify: ogNACell("chunking is mc3Prefill's, which only an MC3 holder's generation runs; the speculative " +
				"paths claim the resident exclusively (claimExclusive) and prefill whole"),
			pathSessionLifecycle: ogNACell("schedules a prefill; the session's cache is the same either way (chunk-invariant)"),
		},
	),
	"ExactPrefill": map[ogPath]ogCell{
		pathCPUDecode:        ogNACell("selects how a prompt is ingested; decode is one token"),
		pathCPUBatchPrefill:  ogTestedBy("TestOptionPath_cpuBatchedPrefill"),
		pathCPUBatchDecode:   ogNACell("selects how a prompt is ingested; decode is one token"),
		pathResidentDecode:   ogNACell("selects how a prompt is ingested; decode is one token"),
		pathResidentPrefill:  ogTestedBy("TestOptionPathMetal_exactPrefill"),
		pathSpecVerify:       ogTestedBy("TestOptionPath_specVerify"),
		pathSessionLifecycle: ogNACell("selects prefill numerics; a session's reuse rules do not depend on them"),
	},
	// Accepted and inert: a q4k-lane model's CUDA prefill takes the fast levers by default; the test holds that the option
	// changes no pass's class.
	"FastPrefillQ4K": ogMerge(
		ogCPUNA("a CUDA prefill option; the CPU has no q4k fast prefill"),
		map[ogPath]ogCell{
			pathResidentDecode:   ogNACell("selects how a prompt is ingested; decode is one token"),
			pathResidentPrefill:  ogTestedBy("TestFastPrefillQ4K_optionReachesThePass"),
			pathSpecVerify:       ogNACell("verify forces the exact kernels at every tail but an ordinary prefill's (choosePassKernels)"),
			pathSessionLifecycle: ogNACell("selects prefill numerics; a session's reuse rules do not depend on them"),
		},
	),
	"CPUBatchDecode": ogMerge(
		ogResidentNA("chooses the CPU's MC3c batching; a resident batches through its own MC3"),
		map[ogPath]ogCell{
			pathCPUDecode:        ogNACell("selects whether decode joins a batch; a single generation is unaffected"),
			pathCPUBatchPrefill:  ogNACell("a decode setting"),
			pathCPUBatchDecode:   ogTestedBy("TestEnableCPUBatch_policy"),
			pathSpecVerify:       ogTestedBy("TestOptionPath_specVerify"),
			pathSessionLifecycle: ogTestedBy("TestOptionPath_sessionSnapshot"),
		},
	),
}

// optionGridUntestedCeiling is the ratchet: the number of ogUntested cells may not rise above it,
// and when it falls the constant must be lowered to match (TestOptionGrid_ratchet), so a cell
// that gains a test cannot quietly lose it again.
const optionGridUntestedCeiling = 0
