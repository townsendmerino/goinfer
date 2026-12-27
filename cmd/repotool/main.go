// Command repotool consolidates goinfer's repository CI, book, changelog, and
// site-build utilities in pure Go.
package main

import (
	"fmt"
	"os"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(2)
	}
	sub := os.Args[1]
	args := os.Args[2:]
	var code int
	switch sub {
	case "asset-registry":
		code = runAssetRegistry(args)
	case "bench-peer":
		code = runBenchPeer(args)
	case "bench-peer-audio":
		code = runBenchPeerAudio(args)
	case "bench-peer-embed":
		code = runBenchPeerEmbed(args)
	case "bench-peer-grade":
		code = runBenchPeerGrade(args)
	case "bench-peer-prefill":
		code = runBenchPeerPrefill(args)
	case "bench-peer-suite":
		code = runBenchPeerSuite(args)
	case "bench-peer-vision":
		code = runBenchPeerVision(args)
	case "bench-prompts-calibrate":
		code = runBenchPromptsCalibrate(args)
	case "benchmarks-tldr":
		code = runBenchmarksTLDR(args)
	case "book-link-lint":
		code = runBookLinkLint(args)
	case "book-pager":
		code = runBookPager(args)
	case "build-search-index":
		code = runBuildSearchIndex(args)
	case "changelog":
		code = runChangelog(args)
	case "ci-checks":
		code = runCIChecks(args)
	case "ci-flakes":
		code = runCIFlakes(args)
	case "ci-pr-covered":
		code = runCIPRCovered(args)
	case "ci-test-summary":
		code = runCITestSummary(args)
	case "citation-lint":
		code = runCitationLint(args)
	case "comment-census":
		code = runCommentCensus(args)
	case "comment-diet":
		code = runCommentDiet(args)
	case "cuda-device-suite":
		code = runCUDADeviceSuite(args)
	case "cuda-device-suite-issue":
		code = runCUDADeviceSuiteIssue(args)
	case "device-suite-heartbeat":
		code = runDeviceSuiteHeartbeat(args)
	case "doc-id-collisions":
		code = runDocIDCollisions(args)
	case "doc-review-staleness":
		code = runDocReviewStaleness(args)
	case "gguf-same-weights":
		code = runGGUFSameWeights(args)
	case "mem-darwin":
		code = runMemDarwin(args)
	case "migrate-citations":
		code = runMigrateCitations(args)
	case "night":
		code = runNight(args)
	case "packaging":
		code = runPackaging(args)
	case "power":
		code = runPower(args)
	case "shard-checkpoint":
		code = runShardCheckpoint(args)
	case "site-release-data":
		code = runSiteReleaseData(args)
	case "slice-checkpoint-layers":
		code = runSliceCheckpointLayers(args)
	case "slice-gguf-layers":
		code = runSliceGGUFLayers(args)
	case "task-docs":
		code = runTaskDocs(args)
	case "timing-lock":
		code = runTimingLock(args)
	case "tool-call-probe":
		code = runToolCallProbe(args)
	case "touched":
		code = runTouched(args)
	case "void-rule":
		code = runVoidRule(args)
	default:
		fmt.Fprintf(os.Stderr, "repotool: unknown subcommand %q\n", sub)
		usage()
		code = 2
	}
	os.Exit(code)
}

func usage() {
	fmt.Fprintln(os.Stderr, "usage: repotool <asset-registry|bench-peer|bench-peer-audio|bench-peer-embed|bench-peer-grade|bench-peer-prefill|bench-peer-suite|bench-peer-vision|bench-prompts-calibrate|benchmarks-tldr|book-link-lint|book-pager|build-search-index|changelog|ci-checks|ci-flakes|ci-pr-covered|ci-test-summary|citation-lint|comment-census|comment-diet|cuda-device-suite|cuda-device-suite-issue|device-suite-heartbeat|doc-id-collisions|doc-review-staleness|gguf-same-weights|mem-darwin|migrate-citations|night|packaging|power|shard-checkpoint|site-release-data|slice-checkpoint-layers|slice-gguf-layers|task-docs|timing-lock|tool-call-probe|touched|void-rule> [args...]")
}
