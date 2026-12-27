package main

import (
	"fmt"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
)

const tsWhole = "*"

var (
	tsSkipDirs     = []string{"testdata/", "node_modules/", ".git/", "apps/site/"}
	tsWorkflowItem = regexp.MustCompile(`^-\s+(?:'([^']*)'|"([^"]*)"|(\S+))\s*(?:#.*)?$`)
	tsWorkflowKey  = regexp.MustCompile(`^['"]?([\w.-]+)['"]?\s*:`)
	tsPathRunRe    = regexp.MustCompile(`[\w./-]+`)
	tsTestFuzzDecl = regexp.MustCompile(`(?m)^func ((?:Test|Fuzz)\w+)\(`)
	tsGlobMetaRe   = regexp.MustCompile(`[*?\[]`)
	tsNotesAsDocs  = [][2]string{
		{"tasks/", "docs/tasks/"},
		{"completed/", "docs/completed/"},
		{"queues/", "docs/"},
		{"plans/", "docs/"},
		{"measurements/", "docs/measurements/"},
	}
)

type tsScope struct {
	kind string
	arg  string
}

type tsScan struct {
	pkg    string
	test   string
	scopes []tsScope
}

func tsF(paths ...string) []tsScope {
	out := make([]tsScope, len(paths))
	for i, p := range paths {
		out[i] = tsScope{"file", p}
	}
	return out
}

func tsNT(dirs ...string) []tsScope {
	out := make([]tsScope, len(dirs))
	for i, d := range dirs {
		out[i] = tsScope{"nt", d}
	}
	return out
}

func tsT(dirs ...string) []tsScope {
	out := make([]tsScope, len(dirs))
	for i, d := range dirs {
		out[i] = tsScope{"t", d}
	}
	return out
}

func tsCU(dirs ...string) []tsScope {
	out := make([]tsScope, len(dirs))
	for i, d := range dirs {
		out[i] = tsScope{"cu", d}
	}
	return out
}

func tsUnder(dirs ...string) []tsScope {
	out := make([]tsScope, len(dirs))
	for i, d := range dirs {
		out[i] = tsScope{"under_nt", d}
	}
	return out
}

func tsPathsOf(workflows ...string) []tsScope {
	out := make([]tsScope, len(workflows))
	for i, w := range workflows {
		out[i] = tsScope{"workflow_paths", w}
	}
	return out
}

func tsNamedIn(patterns ...string) []tsScope {
	out := make([]tsScope, len(patterns))
	for i, p := range patterns {
		out[i] = tsScope{"named_in", p}
	}
	return out
}

func tsJoin(groups ...[]tsScope) []tsScope {
	var out []tsScope
	for _, g := range groups {
		out = append(out, g...)
	}
	return out
}

var (
	tsTreeNT    = []tsScope{{"tree_nt", ""}}
	tsTreeT     = []tsScope{{"tree_t", ""}}
	tsTreeGo    = tsJoin(tsTreeNT, tsTreeT)
	tsRuntimeNT = tsUnder("decoder", "internal/runtime")
)

func tsBuildScans() []tsScan {
	scans := []tsScan{
		// decoder
		{"decoder", "TestDispatchCensus", tsNT("decoder", "internal/runtime/cpuengine")},
		{"decoder", "TestKVRowPad_keysReadersAreDeclinedFamilies", tsNT("decoder")},
		{"decoder", "TestResidentSubsystems_NoScatteredMicroAssertions", tsNT("decoder", "internal/runtime/residency")},
		{"decoder", "TestResidentSubsystems_NoScatteredMicroAssertionsInBackends", tsF("backend/cuda/*.go", "backend/metal/*.go", "backend/webgpu/*.go")},
		{"decoder", "TestPrefillRefSource_coversTheCPUForward", tsJoin(tsTreeNT, tsF("go.mod"))},
		{"decoder", "TestPrefillRefSource_refusesARootWithoutDecoder", tsF("decoder/prefill_ref_cache_testhook.go")},
		{"decoder", "TestStepShapes_assertedOnlyInStep", tsNT("decoder")},
		{"decoder", "TestDecisionCensus", tsJoin(tsF(
			"decoder/fitguard.go", "decoder/fitplan.go", "decoder/fitquery.go", "decoder/prefill_budget.go",
			"decoder/weightbytes.go", "decoder/residentneed.go", "decoder/kvresolve.go", "decoder/kvpolicy.go",
			"decoder/metal_fitctx.go", "decoder/memprobe.go", "testdata/machines/*.json", "testdata/census/*/*.txt.gz", "testdata/census/*/_meta.txt",
			"decoder/mm1_census_fixtures_test.go", "testdata/*tiny*", "decoder/testdata/*tiny*",
			"decoder/selftestdata/*tiny*", "internal/vision/testdata/*tiny*",
			"decoder/statebytes.go", "decoder/membufs.go", "decoder/program.go",
			"internal/runtime/program/buffers.go",
		), tsNT("internal/runtime/mem", "internal/runtime/memprice"))},
		{"decoder", "TestOptionStateGrid_fresh", tsJoin(tsNT("decoder"), tsF("decoder/optiongrid_test.go", "docs/option-state-grid.md"))},
		{"decoder", "TestMM5_noFamilySwitchInPricing", tsJoin(tsF("decoder/residentneed.go", "decoder/statebytes.go", "decoder/arch.go", "decoder/fitplan.go"), tsNT("internal/runtime/memprice"))},
		{"decoder", "TestPlan_derivesTheModelsOwnFactsOnce", tsF("decoder/admit.go", "decoder/builddemand.go", "decoder/fitplan.go")},
		{"decoder", "TestMM5b_decodeScratchNamesNoFamily", tsF("decoder/metal_scratch.go", "internal/runtime/memprice/metal.go")},
		{"internal/runtime/memprice", "TestNoFamilySwitchInPricing", tsNT("internal/runtime/memprice")},
		{"internal/runtime/memprice", "TestDecodeScratchNamesNoFamily", tsF("internal/runtime/memprice/metal.go")},
		{"internal/runtime/wbuild", "TestWbuild_everyTensorReadReleases", tsNT("internal/runtime/wbuild")},
		{"decoder", "TestCensusFixtures_areTheCommittedOnes", tsF("decoder/mm1_census_fixtures_test.go", "testdata/*", "decoder/testdata/*", "decoder/selftestdata/*", "internal/vision/testdata/*")},
		{"decoder", "TestParityManifest_adapterFilesOwned", tsJoin(tsNT("decoder", "internal/runtime/families"), tsF("testdata/parity/*.json"))},
		{"decoder", "TestParityManifest_configFilesOwned", tsJoin(tsNT("decoder", "decoder/config", "internal/runtime/families"), tsF("testdata/parity/*.json"))},
		{"decoder", "TestParityManifest_coreClosed", tsJoin(tsNT("decoder", "internal/runtime/cpuengine"), tsF("testdata/parity/*.json"))},
		{"decoder", "TestParityManifest_loadersClosed", tsJoin(tsNT("decoder", "decoder/quant", "decoder/config", "internal/runtime/families", "internal/runtime/wbuild"), tsF("testdata/parity/*.json"))},
		{"decoder", "TestTextParity_hashedWithItsUsers", tsJoin(tsT("decoder"), tsF("testdata/parity/*.json"))},
		{"decoder", "TestParityManifest_referenceNamesRefforward", tsF("decoder/parity_reference_test.go", "testdata/parity/*.json")},
		{"decoder", "TestTranscode_writesViaTempThenRenames", tsF("decoder/sidecar.go", "internal/runtime/sidecar/sidecar.go")},
		{"decoder", "TestTranscodeDir_writesViaTempThenRenames", tsF("decoder/sidecar.go", "internal/runtime/sidecar/sidecar.go")},
		{"decoder", "TestStreamableFamilyClosures_onlyReadPerLayerTensors", tsF("decoder/gguf.go", "internal/runtime/wbuild/gguf.go", "internal/runtime/wbuild/gguf_build*.go")},
		{"decoder", "TestEmbedInt4_noLoaderPinsTheHeadItself", tsNT("decoder", "internal/runtime/wbuild")},
		{"decoder", "TestProgram_noFamilyLoopAndEveryFamilyWalks", tsNT("decoder", "internal/runtime/cpuengine")},
		{"decoder", "TestFP8_shapeCheckDistinguishesTranspose", tsF("decoder/quant/fp8.go")},
		{"decoder", "TestGoDoc_listsEveryFieldOfOptionsAndSamplingParams", tsNT("decoder")},
		{"decoder", "TestBackendBanner_usesTheReport", tsTreeNT},
		{"decoder", "TestEnvVars_docAndCodeAgree", tsJoin(tsTreeGo, tsF("docs/env-vars.md", "testdata/env_reads.txt"))},
		{"decoder", "TestEnvVars_noNewPackageInitRead", tsTreeNT},
		{"internal/config", "TestInventory", tsJoin(tsF("decoder/knobs.go", "decoder/model.go", "testdata/env_reads.txt", "docs/flags.meta.json"), tsNT("internal/app/loadflags"))},
		{"internal/config", "TestInventory_plants", tsJoin(tsF("decoder/knobs.go", "decoder/model.go", "testdata/env_reads.txt", "docs/flags.meta.json"), tsNT("internal/app/loadflags"))},
		{"internal/config", "TestEnvVarsDoc", tsF("docs/env-vars.md", "docs/env-vars.meta.json")},
		{"internal/config", "TestEnvVarsDoc_plants", tsF("docs/env-vars.meta.json")},
		{"internal/app/serveapp", "TestOneMerge", tsNT("internal/app/serveapp")},
		{"internal/app/serveapp", "TestFlagsDoc", tsJoin(tsF("docs/flags.md", "docs/flags.meta.json"), tsNT("internal/app/serveapp"))},
		{"decoder", "TestGoldenNames_matchTheFileOnDisk", tsTreeT},
		{"decoder", "TestOptionGrid_cellsCarryEvidence", tsTreeGo},
		{"internal/testassets", "TestAssetRegistry_usedByExists", tsJoin(tsTreeT, tsF("testdata/assets.json", "internal/testassets/assets.go"))},
		{"internal/testassets", "TestAssetRegistry_noDirectReads", tsJoin(tsTreeT, tsF("testdata/assets.json", "internal/testassets/assets.go"))},
		{"internal/testassets", "TestAssetRegistry_resolvesFromEveryCallerDir", tsJoin(tsTreeT, tsF("testdata/assets.json", "internal/testassets/assets.go"))},
		{"decoder", "TestParityKey_matchesFreshDepsHash", tsJoin(tsF("decoder/parity_manifest_test.go", "testdata/parity/*.json", "testdata/kernel_fingerprints.json", "testdata/parity_key.json", "testdata/program_fingerprints.json"), tsNT("internal/guard/paritykey"))},
		{"decoder", "TestParityKey_shadowMatchesDecoder", tsJoin(tsF("testdata/loader_identity.json", "decoder/parity_manifest_test.go", "testdata/parity/*.json", "testdata/kernel_fingerprints.json", "testdata/program_fingerprints.json", "testdata/parity_key.json"), tsNT("internal/guard/paritykey", "decoder"))},
		{"internal/guard/paritykey", "TestKey_onTheTree", tsF("testdata/parity/*.json", "testdata/parity_key.json", "testdata/program_fingerprints.json", "testdata/loader_identity.json", "testdata/kernel_fingerprints.json")},
		{"decoder", "TestParityPrograms_mapping", tsJoin(tsF("testdata/parity/*.json", "testdata/program_fingerprints.json", "testdata/*/config.json"), tsNT("decoder", "internal/runtime/families"))},
	}

	for _, n := range []string{"FuzzLoadConfig", "TestConfigSnapshot_M23", "TestRecommendedSampling_sources", "TestQwen3ASR_loadedModelDoesNotStopOnIDZero"} {
		scans = append(scans, tsScan{"decoder", n, tsNT("decoder/config")})
	}
	for _, n := range []string{"TestValidateConfigBounds_hostileCountsAreRefusedBeforeAllocation", "TestLagunaArchitecture_realConfigs", "TestMellum21_configResolves", "TestNemotronH_attentionHeadDim"} {
		scans = append(scans, tsScan{"internal/runtime/families", n, tsNT("decoder/config")})
	}
	for _, n := range []string{"TestParityKey_matchesFreshDepsHash", "TestParityKey_shadowMatchesDecoder", "TestProgramFingerprint_table", "TestParityPrograms_mapping"} {
		scans = append(scans, tsScan{"decoder", n, tsNT("decoder/config", "internal/runtime/program")})
	}

	scans = append(scans,
		tsScan{"decoder", "TestParityLoaders_mapping", tsJoin(tsF("testdata/parity/*.json", "testdata/loader_identity.json"), tsNT("internal/guard/paritykey"))},
		tsScan{"internal/guard/paritykey", "TestBuilderFile_programTypesDeclareOnly", tsNT("internal/runtime/program")},
		tsScan{"decoder", "TestSerializeCensus_everyFixtureIsListedOrExcluded", tsF("testdata/*/config.json")},
		tsScan{"decoder", "TestSeams_subCaptureRefusedWhereGateSCannotRun", tsF("testdata/*/config.json")},
		tsScan{"decoder", "TestParityEmit_methodVocabulary", tsTreeT},
		tsScan{"decoder", "TestResidentMoECap_pinsKernelConstant", tsF("backend/webgpu/internal/wgsl/moe.go", "backend/cuda/moe.cu")},
		tsScan{"decoder", "TestResidentMoECap_runtimeDeclineReadsTheDeclaration", tsF("backend/webgpu/residency.go")},
	)

	type runtimeEntry struct {
		test string
		also []string
	}
	for _, re := range []runtimeEntry{
		{"TestKVCache_everyFieldHasAState", nil},
		{"TestKVCache_recurrentKindsResetAndRewindHonestly", nil},
		{"TestResidentAdmission_registryCovered", nil},
		{"TestResidentAdmission_matrix", nil},
		{"TestHardwareMatrix_fresh", []string{"docs/hardware-matrix.md", "docs/hardware-coverage.json"}},
		{"TestHardwareMatrix_declineReasonsNotHidden", nil},
		{"TestVerifiedOn_followsTheCensus", []string{"docs/hardware-coverage.json"}},
		{"TestKVBytesForCtx_isTheDeclaredRows", nil},
		{"TestKVBytesForRows_plantedShortRowGoesRed", nil},
		{"TestWebGPUKV_isTheDeclaredRows", nil},
		{"TestKVPrecisionMatrix_fresh", []string{"docs/kv-precision-matrix.md"}},
		{"TestLoaderIdentity_table", []string{"testdata/loader_identity.json"}},
		{"TestCapabilityMatrix", []string{"docs/capability-matrix.json", "docs/capability-matrix.md", "docs/hardware-coverage.json", "pull/capability-matrix.json"}},
		{"TestCapabilityMatrix_checkpointLabels", nil},
		{"TestCapabilityMatrix_siteDocsAreUsable", nil},
		{"TestCapabilityMatrix_CoverageComplete", nil},
		{"TestSupportTable_fresh", []string{"README.md", "docs/multimodal.md"}},
		{"TestSerializeCensus_noSilentFieldDrop", nil},
		{"TestGIWCopiedF32_everyFamily", nil},
		{"TestEmbedInt4_reachesEveryFamilyLoader", nil},
		{"TestExpertPaging_touchesEveryFamilyThatBuildsAPager", nil},
	} {
		scans = append(scans, tsScan{"decoder", re.test, tsJoin(tsRuntimeNT, tsF(re.also...))})
	}

	for _, n := range []string{"TestMemGate_cpu", "TestMemGate_cpuPlantsThroughTheTable", "TestMemGate_cpuRingsAcrossTheWindow"} {
		scans = append(scans, tsScan{"internal/guard/memgate", n, tsJoin(tsRuntimeNT, tsF("testdata/*/config.json", "testdata/sb2_admission_census.*.txt.gz"))})
	}

	scans = append(scans,
		tsScan{"internal/guard/gateidentity", "TestIdentityAssets_coverTheManifest", tsF("testdata/parity/*.json")},
		tsScan{"pull", "TestReadme_familyCountMatchesTheMatrix", tsF("README.md", "docs/capability-matrix.json")},
		tsScan{"pull", "TestBenchmarks_architectureCountMatchesTheMatrix", tsF("docs/benchmarks.md", "docs/capability-matrix.json")},
		tsScan{"internal/guard/qualityscan", tsWhole, tsJoin(tsTreeGo, tsF("internal/guard/qualityscan/testdata/*"))},
		// internal/app/serveapp
		tsScan{"internal/app/serveapp", "TestBanner_contextIsTheEnforcedWindow", tsF("internal/app/serveapp/banner.go", "internal/app/serveapp/model_load.go")},
		tsScan{"internal/app/serveapp", "TestServeVisionChat_appliesExtractionRuleBeforeThePromptIsBuilt", tsF("internal/app/serveapp/vision_serve.go")},
		tsScan{"internal/app/serveapp", "TestDockerfile_matchesTheServer", tsF("Dockerfile", "go.mod", "internal/app/serveapp/main.go", "internal/app/serveapp/flags.go")},
		tsScan{"internal/app/serveapp", "TestDockerignore_keepsWhatTheBinariesNeed", tsF(".dockerignore", "Dockerfile")},
		tsScan{"internal/app/serveapp", "TestServe_everyTokenizingRouteGuardsItsInputSize", tsNT("internal/app/serveapp")},
		tsScan{"engine", "TestSurface_exportsOnlyItsContract", tsNT("engine", "engine/enginetest")},
		tsScan{"internal/app/serveapp", "TestBlockDrafter_assignedThroughDrafterOf", tsNT("internal/app/serveapp")},
		tsScan{"internal/app/serveapp/sessions", "TestSessions_persistedStateIsOwnerOnly", tsF("internal/app/serveapp/sessions/sessions.go")},
		tsScan{"internal/app/serveapp", "TestAdminLoad_racedDuplicateIsClosed", tsF("internal/app/serveapp/admin.go", "internal/app/serveapp/webui.go")},
		tsScan{"internal/app/serveapp", "TestStartDrain_savesSessionsUnderTheLRULock", tsF("internal/app/serveapp/liveness.go")},
		tsScan{"internal/app/serveapp", "TestPanicGuard_everyGoFuncLiteralDefersARecover", tsNT("internal/app/serveapp")},
		tsScan{"internal/app/serveapp", "TestAdminLoad_requestQuantIsTheExplicitOne", tsF("internal/app/serveapp/admin.go")},
		tsScan{"internal/app/serveapp", "TestLookupLockedOnlyViaResolve", tsNT("internal/app/serveapp")},
		tsScan{"internal/app/serveapp", "TestStreamSurfaces_allSendUsageBeforeDone", tsF("internal/app/serveapp/openai.go", "internal/app/serveapp/tools.go", "internal/app/serveapp/vision_serve.go")},
		tsScan{"internal/app/serveapp", "TestStreamTokens_decodesAsAContinuation", tsF("internal/app/serveapp/openai_generate.go")},
		tsScan{"internal/app/serveapp", "TestServe_prepareEnforcesThePublishedWindow", tsF("internal/app/serveapp/openai_generate.go", "internal/app/serveapp/openai.go")},
		tsScan{"internal/app/serveapp", "TestDriveUsesRequestContext", tsNT("internal/app/serveapp")},
		tsScan{"internal/app/serveapp", "TestRespondTools_callsMaybeStoreWithTheToolCalls", tsF("internal/app/serveapp/responses.go")},
		tsScan{"internal/app/serveapp", "TestSSE_everyStreamingDriveSiteHeartbeats", tsF("internal/app/serveapp/openai.go", "internal/app/serveapp/anthropic_stream.go", "internal/app/serveapp/vision_serve.go", "internal/app/serveapp/responses.go")},
		tsScan{"internal/app/serveapp", "TestSSE_everyBufferedStreamSiteHeartbeats", tsNT("internal/app/serveapp")},
		tsScan{"internal/app/serveapp", "TestSupportTable_everyFamilyHasALoader", tsF("internal/app/serveapp/towerload/towerload.go", "docs/multimodal.md")},
		tsScan{"internal/app/serveapp", "TestServe_noRouteEncodesARenderedPrompt", tsNT("internal/app/serveapp")},
		tsScan{"internal/app/serveapp", "TestVision_imageBlockNewlinesMatchTheRealProcessors", tsF("internal/app/serveapp/towers/vision_tower.go", "internal/app/serveapp/vision_multi.go", "internal/app/serveapp/vision_serve.go")},
		tsScan{"internal/app/serveapp", "TestWebUI_rootRouteIsUnauthenticated", tsF("internal/app/serveapp/main.go")},
		tsScan{"internal/app/serveapp", "TestWebUI_pageRoutesExistOnlyUnderWebFlag", tsF("internal/app/serveapp/main.go")},
		tsScan{"internal/app/serveapp", "TestWebUI_listAndPullAreWrappedInSameOrigin", tsF("internal/app/serveapp/main.go")},
	)
	scans = append(scans, tsBuildExtraScans()...)
	return scans
}

func tsBuildExtraScans() []tsScan {
	return []tsScan{
		// other root-module packages
		tsScan{"internal/app/cliutil", "TestLdflagsTargetsExist", tsNT("internal/app/chatapp", "internal/app/serveapp")},
		tsScan{"internal/app/fitcmd", "TestDefaultCtx_agreesWithTheCudaPlannerAndHoldsAnAgentTurn", tsF("backend/cuda/resident.go", "internal/app/fitcmd/fit.go")},
		tsScan{"internal/app/fitcmd", "TestRun_closesFirstLoadBeforeMeasuring", tsF("internal/app/fitcmd/fit.go")},
		tsScan{"internal/diag/hwcensus", "TestHardwareCensus", tsJoin(tsTreeNT, tsF("docs/hardware-coverage.json"))},
		tsScan{"internal/runtime/mem/probe", "TestOnlyProbeReadsOSMemory", tsTreeNT},
		tsScan{"internal/guard/testcmdtags", "TestDocs_goTestCommandsCompileTheTestsTheyName", tsJoin(tsTreeT, tsF("docs/*.md"))},
		tsScan{"internal/testpath", "TestNoStrayRelativePathInInternalTests", tsTreeT},
		tsScan{"internal/runtime/mem", "TestImports", tsNT("internal/runtime/mem")},
		tsScan{"backend/cuda", "TestPlanSlack_oneCopy", tsNT("backend/cuda")},
		tsScan{"backend/cuda", "TestResidentModel_methodsAllCalled", tsNT("backend/cuda")},
		tsScan{"backend/cuda", "TestLedger_everyAllocationNamesALine", tsNT("backend/cuda")},
		tsScan{"internal/layout", "TestCUDASoloShapes_takeTodaysCalls", tsF("backend/cuda/resident.go", "backend/cuda/gumbel.go")},
		tsScan{"internal/runtime/mem", "TestSolve_pure", tsNT("internal/runtime/mem")},
		tsScan{"internal/runtime/mem", "TestNoGuardThresholdOutsideMem", tsTreeNT},
		tsScan{"internal/runtime/mem", "TestRecover_everyBroadRecoverLetsABugThrough", tsTreeNT},
		tsScan{"internal/runtime/mem/probe", "TestProbeImports", tsNT("internal/runtime/mem/probe")},
		tsScan{"internal/testgate", "TestNoProductionImporter", tsTreeGo},
		tsScan{"internal/layout", "TestBackendTests_decoderImportsOnlyFall", tsTreeGo},
		tsScan{"internal/layout", "TestServeappTests_decoderImportsOnlyFall", tsTreeGo},
		tsScan{"internal/layout", "TestForTestGlobals_onlyFall", tsTreeNT},
		tsScan{"internal/layout", "TestFuzzWeekly_listsEveryTarget", tsJoin(tsTreeT, tsF(".github/workflows/fuzz-weekly.yml"))},
		tsScan{"internal/layout", "TestLayout_arrows", tsJoin(tsTreeGo, tsF("internal/layout/imports.json", "go.mod"))},
		tsScan{"internal/layout", "TestLayout_towersStandalone", tsF("internal/layout/imports.json")},
		tsScan{"internal/layout", "TestPackageDocs_namedTestsExist", tsTreeGo},
		tsScan{"internal/layout", "TestArchitecture_importAppendix", tsF("internal/layout/imports.json", "docs/ARCHITECTURE.md")},
		tsScan{"internal/guard/prezerolint", "TestPreZero_noDeadZeroingBeforeOverwriteKernels", tsTreeNT},
		tsScan{"internal/runtime/logs", "TestLibraryOutput_goesThroughLogs", tsTreeNT},
		tsScan{"internal/guard/movedpaths", "TestNoMovedAikitPath", tsJoin(tsTreeGo, tsF("go.mod", "*/go.mod", "go.sum", "*/go.sum"))},
		tsScan{"internal/guard/modzip", "TestModuleZip_shipsNoTestModels", tsF("*go.mod", "*.safetensors*", "*.gguf*", "*.bin")},
		tsScan{"pull", "TestResolve_callsResolveOfflineBeforeCheckAccess", tsF("pull/resolve.go")},
		tsScan{"internal/app/loadflags", "TestDefaults_matchUseFromGo", tsF("docs/use-from-go.md", "internal/config/config.go")},
		tsScan{"apps/examples/structured", "TestUseFromGoDoc_codeIsFromExamples", tsF("apps/examples/*/main.go", "docs/use-from-go.md")},
		tsScan{"internal/guard/gatehygiene", "TestServeRoutes_findsTheRealOnes", tsNT("internal/app/serveapp")},
		tsScan{"decoder", "TestPolicyTests_loadedRatchet", tsF("decoder/spec_*_test.go", "decoder/speculative*_test.go", "decoder/session*_test.go", "testdata/sb5/loaded_policy_tests.txt")},
		tsScan{"decoder", "TestPolicyStreams_census", tsF("testdata/sb5/policy_streams.json")},
		tsScan{"cmd/gate", "TestHeavyPartition_cudaTreeFitsTheTable", tsT("backend/cuda")},
		tsScan{"cmd/gate", "TestGPU_isolatedGroupIsDerivedFromTheMarker", tsT("backend/cuda")},
		tsScan{"internal/guard/gatequick", "TestQuick_slowPatternsNameRealTests", tsT("backend/webgpu", "backend/cuda", "backend/metal")},
		tsScan{"internal/guard/gatequick", "TestQuick_checkpointAloneNamesExist", tsT("decoder")},
		tsScan{"cmd/gate", "TestWebGPUGateIsListedOrExplicitlyNotRequired", tsT("backend/webgpu")},
		tsScan{"cmd/gate", "TestRealckptGateIsListedOrExplicitlyNotRequired", tsT("decoder")},
		tsScan{"cmd/gate", "TestRealckptRunReachesEveryScannedAndRequiredGate", tsT("decoder")},
		tsScan{"cmd/gate", "TestRealckptCellCanReachEveryGate", tsT("decoder")},
		tsScan{"cmd/gate", "TestGateRunFilter_narrowsTheRealckptPattern", tsT("decoder")},
		tsScan{"cmd/gate", "TestGraderCensus_everySubcommand", tsJoin(tsF("cmd/gate/main.go", "docs/measurements/sb12-2026-10.md"), tsNT("cmd/gate", "internal/guard/gatecore", "internal/guard/gatehygiene", "internal/guard/gateidentity", "internal/guard/gatequick", "internal/guard/gaterelease"))},
		tsScan{"cmd/gate", "TestGraders_arePure", tsNT("cmd/gate", "internal/guard/gatecore", "internal/guard/gatehygiene", "internal/guard/gateidentity", "internal/guard/gatequick", "internal/guard/gaterelease")},
		tsScan{"cmd/gate", "TestGraderGoldens", tsF("testdata/gate/goldens/*", "docs/measurements/giw-v16-transcode-2026-10/*")},
		tsScan{"cmd/gate", "TestRealckptRunIsAdditiveOverTheLegacyPattern", tsT("decoder")},
		tsScan{"cmd/gate", "TestMetalGateIsListedOrExplicitlyNotRequired", tsT("backend/metal")},
		// demo/agent module
		tsScan{"demo/agent/agent", "TestAgentWeb_hardening", tsF("demo/agent/cmd/agent-web/main.go")},
		tsScan{"demo/agent/agent", "TestAgentSession_encodesSegmentsNotRenderedText", tsF("demo/agent/agent/agent.go")},
		tsScan{"demo/agent/agent", "TestTurnImage_wiresSpliceImageBlockBeforeEncoding", tsF("demo/agent/agent/agent.go")},
		// site module
		tsScan{"apps/site/internal/site", "TestHome_heroCodeIsFromTheExample", tsF("apps/examples/structured/main.go")},
		tsScan{"apps/site/internal/site", tsWhole, tsJoin(tsPathsOf(".github/workflows/site.yml"), tsNamedIn("apps/site/different/*.md", "apps/site/data/*.json"))},
		// gpu module
		tsScan{"backend/webgpu", "TestMM5b_webgpuDecodeScratchNamesNoFamily", tsF("backend/webgpu/sb2_census_test.go")},
		tsScan{"backend/webgpu", "TestResidentModel_everyMethodIsCalled", tsNT("backend/webgpu")},
		tsScan{"backend/webgpu", "TestNemotronBlockKind_hasADefault", tsF("backend/webgpu/residency.go", "backend/webgpu/residency_layer.go")},
		tsScan{"backend/webgpu/internal/kernels", "TestKernels_noDroppedTryError", tsNT("backend/webgpu/internal/kernels")},
		tsScan{"backend/webgpu/internal/kernels", "TestLedger_everyBufferIsLeased", tsNT("backend/webgpu", "backend/webgpu/internal/kernels")},
		tsScan{"backend/webgpu/internal/kernels", "TestRopeKernels_noBuiltinSinCos", tsNT("backend/webgpu/internal/kernels", "backend/webgpu/internal/wgsl")},
		tsScan{"backend/webgpu/internal/kernels", "TestShaderLoops_end", tsNT("backend/webgpu/internal/kernels", "backend/webgpu/internal/towers", "backend/webgpu/internal/wgsl")},
		tsScan{"backend/webgpu/internal/wgsl", "TestNoBuiltinSinCos", tsNT("backend/webgpu/internal/wgsl")},
		tsScan{"backend/webgpu", "TestEnsureAttnWide_guardsOnTheLastPipeline", tsF("backend/webgpu/internal/kernels/attention.go")},
		tsScan{"backend/webgpu", "TestGPU_deviceBoundaryErrorsAreNotDropped", tsF("backend/webgpu/internal/kernels/decoderunner.go", "backend/webgpu/residency.go")},
		tsScan{"backend/webgpu", "TestResidency_kvPrecisionDeclineCoversTheNonGenericBranches", tsF("backend/webgpu/residency.go", "backend/webgpu/residency_build.go")},
		// metal module
		tsScan{"backend/metal", "TestAttnFABlkIsTheGradedKernel", tsF("backend/metal/kernels/decode_attention_fa_blk.metal")},
		tsScan{"backend/metal", "TestGptOssBiasDispatches_alwaysIndexedByRealExpert", tsF("backend/metal/moe.go")},
		tsScan{"backend/metal", "TestLedger_everyMetalAllocationNamesALine", tsNT("backend/metal", "backend/metal/internal/gpudev")},
		tsScan{"backend/metal", "TestResidentModel_everyMethodIsCalled", tsNT("backend/metal")},
		tsScan{"backend/metal", "TestSwitchGuard_coversEveryAssignedSwitch", tsJoin(tsNT("backend/metal"), tsT("backend/metal"))},
		tsScan{"backend/metal/internal/gpudev", "TestOutputContract_newBufferDocsAgreeWithBackends", tsF("backend/cuda/internal/gpudev/cuda.go", "backend/metal/internal/gpudev/metal.go")},
		tsScan{"backend/metal/internal/gpudev", "TestOutputContract_hostWritersStateTheirs", tsF("backend/cuda/internal/gpudev/cuda.go", "backend/metal/internal/gpudev/metal.go", "backend/cuda/internal/gpudev/cuda_copy.go", "backend/metal/internal/gpudev/metal_copy.go")},
		// cuda module
		tsScan{"backend/cuda", "TestKernelLocalMemoryCensus", tsF("backend/cuda/kernels.go", "backend/cuda/backend.go", "backend/cuda/testdata/*.ptx")},
		tsScan{"backend/cuda/kernels", "TestKernelFMALint_coversEmbeddedPTX", tsJoin(tsF("backend/cuda/kernels.go"), tsCU("backend/cuda"))},
		tsScan{"backend/cuda/kernels", "TestKernelFMALint", tsCU("backend/cuda")},
		tsScan{"backend/cuda", "TestPTX_matchesSourcesAndBindings", tsJoin(tsF("backend/cuda/kernels.go"), tsNT("backend/cuda"), tsCU("backend/cuda"))},
		tsScan{"backend/cuda", "TestPTXModules_coverEveryEmbed", tsF("backend/cuda/kernels.go")},
		tsScan{"backend/cuda", "TestPipelineLint_boundKernelsAreLaunched", tsNT("backend/cuda")},
		tsScan{"backend/cuda", "TestPrefillCoreAndDraftBlockCallTheShmemGuards", tsF("backend/cuda/prefill.go", "backend/cuda/drafter.go")},
		tsScan{"backend/cuda", "TestPrefillCoreCallsMropePosWindow", tsF("backend/cuda/prefill.go")},
		tsScan{"backend/cuda", "TestKV8_everyFusedPrefillLaunchPassesScales", tsF("backend/cuda/prefill.go", "backend/cuda/prefill_pass.go")},
		tsScan{"backend/cuda", "TestPrefillCoreCallsCheckPrefillShmemImg", tsF("backend/cuda/prefill.go")},
		tsScan{"backend/cuda", "TestDeclineAdvice_wiredIntoBuildResident", tsF("backend/cuda/backend.go")},
		tsScan{"backend/cuda/kernels", "TestAttnKernelDigests_tableCoversTheSource", tsCU("backend/cuda")},
		tsScan{"backend/cuda/kernels", "TestAttnDigestRig_uploadsSynchronize", tsF("backend/cuda/kernels/attn_digest_rig_test.go", "backend/cuda/kernels/attn_digest_test.go")},
		tsScan{"backend/cuda/kernels", "TestKernels_uploadsSynchronize", tsT("backend/cuda/kernels")},
		tsScan{"backend/cuda/internal/launchgeom", "TestGemvRN_matchesCuDefines", tsF("backend/cuda/gemv_w4a8_rn.cu")},
		tsScan{"backend/cuda/internal/launchgeom", "TestKQuantGemv_matchesCuDefine", tsF("backend/cuda/actgroup.cu")},
		tsScan{"backend/cuda/internal/launchgeom", "TestGemmMMA_matchesCuDefines", tsF("backend/cuda/gemm_w4a8_mma.cu")},
		tsScan{"backend/cuda/internal/launchgeom", "TestGemmG32Exact_matchesCuDefines", tsF("backend/cuda/gemm_g32_exact.cu")},
		tsScan{"backend/cuda/internal/launchgeom", "TestGemmW8_matchesCuDefines", tsF("backend/cuda/gemm_w8a8_mma.cu")},
		tsScan{"backend/cuda/internal/launchgeom", "TestGemmW4Exact_matchesCuDefines", tsF("backend/cuda/gemm_w4a8_exact.cu")},
		tsScan{"backend/cuda/internal/launchgeom", "TestGemmTC80_matchesCuDefines", tsF("backend/cuda/gemm_w4a8_tc80.cu")},
		tsScan{"backend/cuda/internal/launchgeom", "TestPrefillG32_matchesCuDefines", tsF("backend/cuda/prefill_g32.cu")},
		tsScan{"backend/cuda/internal/launchgeom", "TestGumbel_matchesCuDefine", tsF("backend/cuda/gumbel.cu")},
		tsScan{"backend/cuda/internal/gpudev", "TestPTXReproducible", tsJoin(tsCU("backend/cuda/internal/gpudev"), tsF("backend/cuda/internal/gpudev/testdata/*.ptx"))},
		// workflow & repotool tests
		tsScan{"internal/runtime/sampling", "TestSweepCoverage_fullSweepRunsSomewhere", tsF(".github/workflows/ci.yml")},
		tsScan{"multimodal", "TestRaceSubset_runsInFullSomewhere", tsF(".github/workflows/ci.yml")},
		tsScan{"internal/runtime/kvmgr", "TestOracle_runsInFullSomewhere", tsF(".github/workflows/ci.yml")},
		tsScan{"cmd/repotool", "TestCUDADeviceSuite", tsF("internal/testgate/testgate.go")},
		tsScan{"cmd/repotool", "TestBenchPeerGrade_reproducesNovemberRows", tsF(
			"docs/measurements/peer-reanchor-2026-11-19/results/*.jsonl", "docs/measurements/peer-reanchor-2026-11-19/results/*/*.json")},
		tsScan{"cmd/repotool", "TestBenchmarksTLDR_fresh", tsJoin(
			tsF("docs/benchmarks.md", "docs/benchmarks-tldr.json"),
			tsNamedIn("docs/benchmarks-tldr.json"))},
		// cmd/lint
		tsScan{"cmd/lint", "TestTargets_matchCI", tsF(".github/workflows/ci.yml")},
		tsScan{"cmd/lint", "TestPinnedVersion", tsF(".github/actions/staticcheck/go.mod")},
		tsScan{"cmd/lint", "TestFindingIsFail", tsF(".github/actions/staticcheck/go.mod", "go.mod")},
		tsScan{"cmd/lint", "TestCanaryPerPlatform", tsF(".github/actions/staticcheck/go.mod", "go.mod")},
		tsScan{"cmd/lint", "TestWorkspaceEnv", tsF("go.mod")},
		tsScan{"cmd/lint", "TestWorkspaceEnv_relativeRoot", tsF("go.mod")},
		tsScan{"cmd/lint", "TestCgoTargets_noPlatformFiles", tsF("backend/webgpu/*.go")},
		// chat
		tsScan{"chat", "TestCodecCensus", tsJoin(tsNT("tokenizer", "multimodal"), tsF("testdata/chat_goldens/*.json", "testdata/chat_think_goldens/*.json", "tokenizer/testdata/*.gguf"))},
		tsScan{"chat", "TestCodecCensus_throughCodec", tsJoin(tsNT("internal/codec", "tokenizer", "multimodal"), tsF("testdata/chat_goldens/*.json", "testdata/chat_think_goldens/*.json", "tokenizer/testdata/*.gguf"))},
		tsScan{"chat", "TestReleasing_standaloneBuildGateExists", tsF(".github/workflows/ci.yml", ".github/workflows/standalone-build.yml")},
		// kernelprint
		tsScan{"internal/diag/kernelprint", "TestCompute_reachesCensus", tsJoin(tsTreeNT, tsF("docs/hardware-coverage.json"))},
		tsScan{"internal/diag/kernelprint", "TestCompute_table", tsF("testdata/kernel_fingerprints.json", "go.mod", "go.sum")},
	}
}

var tsScans = tsBuildScans()

var tsExcluded = map[string]string{
	"TestKV0_prefillInvariance_real1p5B":                             "prompt corpus, heavy-gated",
	"TestKV0_continuationEffect_real1p5B":                            "prompt corpus, heavy-gated",
	"TestKV3_prefillDigest":                                          "prompt corpus, heavy-gated",
	"TestWebGPUThetaAB":                                              "prompt corpus, env-gated measurement",
	"TestMetalThetaAB":                                               "prompt corpus, env-gated measurement",
	"TestThetaAB":                                                    "prompt corpus, env-gated measurement",
	"TestSpecNgram_copyOnStepVerify":                                 "prompt corpus, env-gated",
	"TestMetalSpecPrefillRegression":                                 "prompt corpus, env-gated",
	"TestSpecResidentPrefillRegression":                              "prompt corpus, env-gated",
	"TestSuffixProbe_step1":                                          "prompt corpus, env-gated",
	"TestKV3_admissionPricesTheChunk":                                "prompt corpus (kv0TextTokens)",
	"TestSP2_foldCost":                                               "prompt corpus, heavy- and env-gated measurement",
	"TestKV3_batchedPrefillPastTheSpanBound_real1p5B":                "prompt corpus, heavy-gated",
	"TestKV3Tiled_forcedRouteOnGemma3":                               "prompt corpus (kv0TextTokens), real-checkpoint gated",
	"TestKV3Tiled_batchedEqualsPerToken_real":                        "prompt corpus (kv0TextTokens), real-checkpoint gated",
	"TestG46_gemma3GEMMFidelityLadder":                               "prompt corpus (kv0TextTokens), real-checkpoint gated",
	"TestWindowedKV_offsetsFastClass_real1p5B":                       "prompt corpus, heavy-gated",
	"TestParityManifest_fresh":                                       "the parity refresh's job",
	"TestParityManifest_merge":                                       "the parity refresh's job (skips without -merge-rows)",
	"TestQuick_neverDropsAGoListDependent":                           "whole-tree go list, cmd/gate's own suite",
	"TestQuick_realLeafMutation":                                     "whole-tree mutation build",
	"TestQuick_realCoreMutationFailsTheGoldens":                      "whole-tree mutation build",
	"TestIdentity_commentOnlyChangeIsIdentical":                      "git clone of the tree",
	"TestIdentity_oneULPChangeFlagsExactlyTheFamiliesThatExecuteIt":  "git clone of the tree",
	"TestIdentity_determinismCatchesANondeterministicDumper":         "git clone of the tree",
	"TestIdentityGiw_bytesCommentOnlyChangeIsIdentical":              "git clone of the tree",
	"TestIdentityGiw_headerChangeIsDifferentBytesAndIdenticalLogits": "git clone of the tree",
}

func tsMatches(kind, arg, p string) bool {
	d, base := path.Split(p)
	d = strings.TrimSuffix(d, "/")
	switch kind {
	case "file":
		return tdFnmatch(arg, p)
	case "nt":
		return d == arg && strings.HasSuffix(base, ".go") && !strings.HasSuffix(base, "_test.go")
	case "t":
		return d == arg && strings.HasSuffix(base, "_test.go")
	case "cu":
		return d == arg && strings.HasSuffix(base, ".cu")
	}
	skipped := false
	for _, s := range tsSkipDirs {
		if strings.HasPrefix(p, s) || strings.Contains(p, "/"+s) {
			skipped = true
			break
		}
	}
	switch kind {
	case "under_nt":
		return !skipped && strings.HasPrefix(p, arg+"/") && strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, "_test.go")
	case "tree_nt":
		return !skipped && strings.HasSuffix(p, ".go") && !strings.HasSuffix(p, "_test.go")
	case "tree_t":
		return !skipped && strings.HasSuffix(p, "_test.go")
	}
	return false
}

type tsWorkflowPat struct {
	neg bool
	rx  *regexp.Regexp
}

func tsWorkflowPaths(root, workflow string) []tsWorkflowPat {
	raw, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(workflow)))
	if err != nil {
		return nil
	}
	type keyFrame struct {
		indent int
		key    string
	}
	var keys []keyFrame
	var out []tsWorkflowPat
	for _, line := range strings.Split(strings.ReplaceAll(string(raw), "\r\n", "\n"), "\n") {
		text := strings.TrimSpace(line)
		if text == "" || strings.HasPrefix(text, "#") {
			continue
		}
		if item := tsWorkflowItem.FindStringSubmatch(text); item != nil {
			if len(keys) == 3 && keys[0].key == "on" && keys[1].key == "pull_request" && keys[2].key == "paths" {
				pat := item[1]
				if pat == "" {
					pat = item[2]
				}
				if pat == "" {
					pat = item[3]
				}
				neg := strings.HasPrefix(pat, "!")
				if neg {
					pat = pat[1:]
				}
				var rxB strings.Builder
				rxB.WriteString("^")
				for i := 0; i < len(pat); {
					if strings.HasPrefix(pat[i:], "**") {
						rxB.WriteString(".*")
						i += 2
					} else if pat[i] == '*' {
						rxB.WriteString("[^/]*")
						i++
					} else {
						rxB.WriteString(regexp.QuoteMeta(pat[i : i+1]))
						i++
					}
				}
				rxB.WriteString("$")
				if rx, err := regexp.Compile(rxB.String()); err == nil {
					out = append(out, tsWorkflowPat{neg: neg, rx: rx})
				}
				continue
			}
		}
		if km := tsWorkflowKey.FindStringSubmatch(text); km != nil {
			indent := len(line) - len(strings.TrimLeft(line, " "))
			for len(keys) > 0 && keys[len(keys)-1].indent >= indent {
				keys = keys[:len(keys)-1]
			}
			keys = append(keys, keyFrame{indent: indent, key: km[1]})
		}
	}
	return out
}

func tsPathFilter(patterns []tsWorkflowPat, p string) bool {
	hit := false
	for _, pat := range patterns {
		if pat.rx.MatchString(p) {
			hit = !pat.neg
		}
	}
	return hit
}

func tsNamedPaths(root, pattern string) map[string]bool {
	d, glob := path.Split(pattern)
	d = strings.TrimSuffix(d, "/")
	entries, err := os.ReadDir(filepath.Join(root, filepath.FromSlash(d)))
	if err != nil {
		return nil
	}
	out := make(map[string]bool)
	for _, ent := range entries {
		if !tdFnmatch(glob, ent.Name()) {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(d), ent.Name()))
		if err != nil {
			continue
		}
		for _, run := range tsPathRunRe.FindAllString(string(raw), -1) {
			run = strings.TrimRight(run, "./")
			if run == "" {
				continue
			}
			out[run] = true
			for idx := strings.IndexByte(run, '/'); idx >= 0; {
				tail := run[idx+1:]
				if tail != "" {
					out[tail] = true
				}
				next := strings.IndexByte(tail, '/')
				if next < 0 {
					break
				}
				idx += 1 + next
			}
		}
	}
	return out
}

type tsMemo struct {
	workflows map[string][]tsWorkflowPat
	named     map[string]map[string]bool
}

func tsReads(sc tsScope, p, root string, memo *tsMemo) bool {
	if sc.kind != "workflow_paths" && sc.kind != "named_in" {
		return tsMatches(sc.kind, sc.arg, p)
	}
	if sc.kind == "workflow_paths" {
		pats, ok := memo.workflows[sc.arg]
		if !ok {
			pats = tsWorkflowPaths(root, sc.arg)
			memo.workflows[sc.arg] = pats
		}
		return tsPathFilter(pats, p)
	}
	named, ok := memo.named[sc.arg]
	if !ok {
		named = tsNamedPaths(root, sc.arg)
		memo.named[sc.arg] = named
	}
	if named[p] {
		return true
	}
	d := path.Dir(p)
	for d != "" && d != "." {
		if _, err := os.Lstat(filepath.Join(root, filepath.FromSlash(d))); err == nil {
			break
		}
		if named[d] {
			return true
		}
		d = path.Dir(d)
	}
	return false
}

func tsNotesChanges(root string) map[string]bool {
	absRoot, err := filepath.Abs(root)
	if err != nil {
		absRoot = root
	}
	notes := filepath.Join(filepath.Dir(absRoot), "goinfer-notes")
	if !isDir(filepath.Join(notes, ".git")) {
		return map[string]bool{}
	}
	diffOut, err := tdRunGit(notes, "diff", "--name-only", "origin/main")
	if err != nil {
		diffOut, _ = tdRunGit(notes, "diff", "--name-only", "HEAD")
	}
	untrackedOut, _ := tdRunGit(notes, "ls-files", "--others", "--exclude-standard")
	names := make(map[string]bool)
	for _, n := range strings.Fields(diffOut + "\n" + untrackedOut) {
		names[n] = true
	}
	out := make(map[string]bool)
	for n := range names {
		for _, pair := range tsNotesAsDocs {
			if strings.HasPrefix(n, pair[0]) {
				out[pair[1]+strings.TrimPrefix(n, pair[0])] = true
				break
			}
		}
	}
	return out
}

func tsSelectsAFile(sc tsScope, files []string, byDir map[string][]string, root string) bool {
	switch sc.kind {
	case "workflow_paths":
		pats := tsWorkflowPaths(root, sc.arg)
		for _, p := range files {
			if tsPathFilter(pats, p) {
				return true
			}
		}
		return false
	case "named_in":
		d, glob := path.Split(sc.arg)
		d = strings.TrimSuffix(d, "/")
		for _, b := range byDir[d] {
			if tdFnmatch(glob, b) {
				return true
			}
		}
		return false
	case "nt", "t", "cu":
		for _, b := range byDir[sc.arg] {
			if tsMatches(sc.kind, sc.arg, path.Join(sc.arg, b)) {
				return true
			}
		}
		return false
	case "file":
		head := sc.arg
		if loc := tsGlobMetaRe.FindStringIndex(sc.arg); loc != nil {
			head = sc.arg[:loc[0]]
		}
		for _, p := range files {
			if strings.HasPrefix(p, head) && tdFnmatch(sc.arg, p) {
				return true
			}
		}
		return false
	default:
		for _, p := range files {
			if tsMatches(sc.kind, sc.arg, p) {
				return true
			}
		}
		return false
	}
}

func tsProblems(root string, scans []tsScan) []string {
	cmd := exec.Command("git", "-C", root, "ls-files", "--cached", "--others", "--exclude-standard")
	outBytes, err := cmd.CombinedOutput()
	if err != nil {
		msg := strings.TrimSpace(string(outBytes))
		if len(msg) > 200 {
			msg = msg[:200]
		}
		return []string{fmt.Sprintf("cannot list the files at %s: %s", root, msg)}
	}
	fileSet := make(map[string]bool)
	for _, f := range strings.Split(string(outBytes), "\n") {
		f = strings.TrimSpace(f)
		if f != "" {
			if _, err := os.Stat(filepath.Join(root, filepath.FromSlash(f))); err == nil {
				fileSet[f] = true
			}
		}
	}
	files := sortedKeys(fileSet)
	byDir := make(map[string][]string)
	for _, f := range files {
		d, b := path.Split(f)
		d = strings.TrimSuffix(d, "/")
		byDir[d] = append(byDir[d], b)
	}
	pkgSet := make(map[string]bool, len(scans))
	for _, s := range scans {
		pkgSet[s.pkg] = true
	}
	pkgList := sortedKeys(pkgSet)
	pkgTests := make([]map[string]bool, len(pkgList))
	var wg sync.WaitGroup
	for i, pkg := range pkgList {
		wg.Go(func() {
			m := make(map[string]bool)
			for _, b := range byDir[pkg] {
				if strings.HasSuffix(b, "_test.go") {
					raw, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(pkg), b))
					if err == nil {
						for _, sm := range tsTestFuzzDecl.FindAllStringSubmatch(string(raw), -1) {
							m[sm[1]] = true
						}
					}
				}
			}
			pkgTests[i] = m
		})
	}
	wg.Wait()
	declared := make(map[string]map[string]bool, len(pkgList))
	for i, pkg := range pkgList {
		declared[pkg] = pkgTests[i]
	}
	testsOf := func(pkg string) map[string]bool {
		return declared[pkg]
	}

	live := make(map[tsScope]bool)
	var out []string
	for _, s := range scans {
		what := s.pkg + " " + s.test
		if s.test == tsWhole {
			what = s.pkg + " (whole package)"
			if len(testsOf(s.pkg)) == 0 {
				out = append(out, fmt.Sprintf("%s: %s declares no test", what, s.pkg))
			}
		} else if !testsOf(s.pkg)[s.test] {
			out = append(out, fmt.Sprintf("%s: not declared in %s (moved, renamed or deleted)", what, s.pkg))
		}
		for _, sc := range s.scopes {
			ok, seen := live[sc]
			if !seen {
				ok = tsSelectsAFile(sc, files, byDir, root)
				live[sc] = ok
			}
			if !ok {
				out = append(out, fmt.Sprintf("%s: its scope %s %q selects no file (moved, renamed or deleted)", what, sc.kind, sc.arg))
			}
		}
	}
	return out
}

func tsSelect(changed map[string]bool, root string, scans []tsScan) map[string][]string {
	memo := &tsMemo{
		workflows: make(map[string][]tsWorkflowPat),
		named:     make(map[string]map[string]bool),
	}
	outSet := make(map[string]map[string]bool)
	for _, s := range scans {
		hit := false
		for _, sc := range s.scopes {
			for p := range changed {
				if tsReads(sc, p, root, memo) {
					hit = true
					break
				}
			}
			if hit {
				break
			}
		}
		if hit {
			if outSet[s.pkg] == nil {
				outSet[s.pkg] = make(map[string]bool)
			}
			outSet[s.pkg][s.test] = true
		}
	}
	out := make(map[string][]string, len(outSet))
	for pkg, set := range outSet {
		out[pkg] = sortedKeys(set)
	}
	return out
}
