package decoder

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
)

// B6, the DISPATCH half of sibling drift — a census, deliberately not a verdict.
//
// The class: a dispatch that names one member of a set instead of dispatching on the property it
// means. P7 was the instance — `matmulInto` special-cased `isW8A8(w)` and sent everything else to a
// path that allocates per call, so W4A8 never reached the per-stream Workspace its six call sites
// already passed in. Nothing failed; one quantization silently got a different implementation.
//
// WHY THIS IS NOT A VERDICT, measured rather than assumed. `if isW8A8(w)` is syntactically
// indistinguishable from a legitimate special case, and on this tree 4 of the 5 non-definition sites
// ARE legitimate — W8A8 genuinely has its own fused batched kernel. Only the 5th was the defect.
// Separating them requires knowing the intended set, which no lint has.
//
// So this detects CHANGE, not correctness. A green result means "the dispatch surface is what it was
// when a person last reviewed it" — it does NOT mean "no dispatch drift exists". Anyone reading a
// pass as the second thing has made the class's own mistake one level up.
//
// When this goes red: look at the new site and decide whether it dispatches on the MEMBER or on the
// PROPERTY. If the property, rewrite it. If it is a genuine special case, add it below with a
// one-line reason. Adding it without a reason defeats the census.

// declaredIdentityDispatch is every use of an identity predicate in a dispatch position, with why it is legitimate.
// Definition sites and comments are excluded by the scanner.
//
// KEYED ON CONTENT, NOT POSITION: a key keyed on file:line trips on any mechanical edit above a declared site, and a
// census that cries wolf on every reformat is a census someone disables. What it is supposed to notice, a member being
// named in a dispatch, is a property of the CODE, not of where the code sits.
var declaredIdentityDispatch = map[string]string{
	"internal/runtime/cpuengine/cpu_batch.go|if !IsW4A8(w) || (!canon && !row4) || w.Cols() != ws[0].Cols() || w.ActQuantGroup() != ws[0].ActQuantGroup() {": "W4A8FusedOps fused-call qualification: a capability guard — linalg.MatmulBTBatchInto fuses canonical and quad-aligned group-32 row4 int4 ops sharing K and activation-quant group across any M; anything else keeps the per-projection calls",
	"internal/runtime/cpuengine/mlp.go|} else if IsW8A8(&lw.GateProj) && IsW8A8(&lw.UpProj) {":                                                               "fused gate+up on the decode path — same capability guard (now an else-if: the CPU fused gate+up+SwiGLU branch, cpu_gateup_fused.go, is tried first)",
	"internal/runtime/cpuengine/cpu_gateup_fused.go|if act != darch.ActSiLU || !IsW4A8(&lw.GateProj) || !IsW4A8(&lw.UpProj) {":                               "CPU fused gate+up+SwiGLU fork/join — a capability guard, same as the W4A8 batch site: it needs both projections W4A8 (the serial MatmulBTW4A8Into kernel it calls is W4A8-only) and SiLU (the activation it folds in); anything else declines and takes the unfused path",
	"internal/runtime/cpuengine/mlp.go|} else if activeHooks().W4A8BatchEnabled && IsW4A8(&lw.GateProj) && IsW4A8(&lw.UpProj) {":                             "fused gate+up batched W4A8 kernel (audit R-06) — same capability guard as the W8A8 site above, one precision over; gated on w4a8BatchEnabled (default off — measured 1.08x, ambiguous per S-02's own ship/park bar)",
	"internal/runtime/cpuengine/program_cpu.go|if IsW8A8(&lw.QProj) && IsW8A8(&lw.KProj) && IsW8A8(&lw.VProj) {":                                             "the per-token program walker's proj-qkv (projQKVToken): fused QKV batched W8A8 kernel — a real fused kernel exists only for W8A8, so the guard selects a capability, not a member",
	"internal/runtime/cpuengine/program_cpu.go|} else if activeHooks().W4A8BatchEnabled && IsW4A8(&lw.QProj) && IsW4A8(&lw.KProj) && IsW4A8(&lw.VProj) {":    "the per-token program walker's proj-qkv: fused QKV batched W4A8 kernel (audit R-06) — the same capability guard one precision over; gated on w4a8BatchEnabled (default off — measured 1.08x, ambiguous per S-02's own ship/park bar)",
	"internal/runtime/cpuengine/program_cpu_n.go|if IsW8A8(&lw.QProj) && IsW8A8(&lw.KProj) && IsW8A8(&lw.VProj) {":                                           "the batched and multi-sequence program walkers' proj-qkv: the same fused QKV W8A8 capability guard as projQKVToken's",
	"internal/runtime/cpuengine/program_cpu_n.go|if IsW8A8(&lw.GateProj) && IsW8A8(&lw.UpProj) {":                                                            "the batched and multi-sequence program walkers' gated FFN: the fused gate+up W8A8 capability guard, as on the decode path (mlp.go)",
	"internal/runtime/cpuengine/program_cpu.go|} else if IsCPUKQuant(&lw.QProj) && IsCPUKQuant(&lw.KProj) && IsCPUKQuant(&lw.VProj) {":                       "projQKVToken's fused QKV K-quant/Q8_0 batch capability guard: selects projections linalg.MatmulBTBatchInto fuses under one per-32 activation quantization and one column fan-out",
	"internal/runtime/cpuengine/mlp.go|} else if IsCPUKQuant(&lw.GateProj) && IsCPUKQuant(&lw.UpProj) {":                                                     "GatedMLPAct's fused gate+up K-quant/Q8_0 batch capability guard, mirroring the W8A8 and W4A8 batch sites above",
	"internal/runtime/cpuengine/program_cpu_n.go|} else if IsCPUKQuant(&lw.QProj) && IsCPUKQuant(&lw.KProj) && IsCPUKQuant(&lw.VProj) {":                     "the batched and multi-sequence program walkers' fused QKV K-quant/Q8_0 batch capability guard, matching projQKVToken",
	"internal/runtime/cpuengine/program_cpu_n.go|} else if IsCPUKQuant(&lw.GateProj) && IsCPUKQuant(&lw.UpProj) {":                                           "the batched and multi-sequence program walkers' fused gate+up K-quant/Q8_0 batch capability guard, matching GatedMLPAct",
	"internal/runtime/cpuengine/matmul.go|if IsW8A8(w) {": "matmulInto's W8A8 branch. Legitimate SINCE P7 (91f359f): it now selects the " +
		"W8A8-specific QuantBackend kernel, and the int4 branch beside it reaches the same Workspace. " +
		"Before P7 this was the defect — the else-path silently excluded every other quantization",
}

// declaredTypeSwitches are type switches over a value whose dynamic type carries an identity, each with why it is
// legitimate. None is left in decoder: the GGUF metadata decoding that held them, where the switch is the parse, is
// internal/runtime/ggufconfig's. A new one here goes red until it is declared.
var declaredTypeSwitches = map[string]string{}

// The predicate set is DERIVED, not listed: a definition `func isX(... *linalg.WeightMat ...) bool`
// is a quantization-identity predicate; `func isT3Method(string) bool` is not. Scanning for every
// `is*(` call instead swept in a dozen architecture predicates from arch.go that have nothing to do
// with this class — a scanner whose noise would have got it disabled.
//
// A NEW identity predicate therefore enters the census automatically, which is the property that
// matters: the census must notice a member being named, including by a predicate that did not exist
// when it was written.
var (
	identityDef = regexp.MustCompile(`(?m)^func ([iI]s[A-Z][A-Za-z0-9]*)\([^)]*\*linalg\.WeightMat[^)]*\) bool`)
	typeSwitch  = regexp.MustCompile(`\.\(type\)`) // any type switch; the subject can be an index expr, a call, anything
)

func scanDispatchSites(t *testing.T) (ident, tsw []string) {
	t.Helper()
	var nScanned, nSkipped int
	files, err := filepath.Glob("*.go")
	if err != nil {
		t.Fatalf("glob: %v", err)
	}
	ceFiles, err := filepath.Glob("../internal/runtime/cpuengine/*.go")
	if err != nil {
		t.Fatalf("glob cpuengine: %v", err)
	}
	files = append(files, ceFiles...)
	slices.Sort(files)

	// Pass 1: which predicates are quantization-identity predicates at all.
	names := map[string]bool{}
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			nSkipped++
			continue
		}
		nScanned++
		raw, _ := os.ReadFile(f)
		for _, m := range identityDef.FindAllStringSubmatch(string(raw), -1) {
			names[m[1]] = true
		}
	}
	if len(names) == 0 {
		t.Fatal("no quantization-identity predicate found — the definition pattern no longer matches, " +
			"so the census would report an empty surface rather than a changed one")
	}
	var alts []string
	for n := range names {
		alts = append(alts, n)
	}
	slices.Sort(alts)
	identityCall := regexp.MustCompile(`\b(` + strings.Join(alts, "|") + `)\(`)

	// Pass 2: their call sites.
	for _, f := range files {
		if strings.HasSuffix(f, "_test.go") {
			continue
		}
		raw, err := os.ReadFile(f)
		if err != nil {
			t.Fatalf("read %s: %v", f, err)
		}
		for line := range strings.SplitSeq(string(raw), "\n") {
			trimmed := strings.TrimSpace(line)
			if strings.HasPrefix(trimmed, "//") || (strings.HasPrefix(trimmed, "func is") || strings.HasPrefix(trimmed, "func Is")) {
				continue
			}
			sf := filepath.ToSlash(f)
			rel := "decoder/" + sf
			if strings.HasPrefix(sf, "../") {
				rel = strings.TrimPrefix(sf, "../")
			}
			loc := fmt.Sprintf("%s|%s", rel, trimmed)
			if identityCall.MatchString(line) {
				ident = append(ident, loc)
			}
			if typeSwitch.MatchString(line) {
				tsw = append(tsw, loc)
			}
		}
	}
	// DENOMINATOR. A census that reports only its numerator hides its own shrinkage: if the glob
	// stops matching, or the package is split, the count drops to a smaller green number and reads
	// exactly like a clean tree. So state the universe examined, every run.
	t.Logf("EXAMINED: %d non-test .go file(s) in package decoder/ (glob \"*.go\"; %d skipped as "+
		"_test.go). That is the whole denominator — dispatch outside decoder/ is NOT scanned here.",
		nScanned, nSkipped)
	return
}

func TestDispatchCensus(t *testing.T) {
	ident, tsw := scanDispatchSites(t)

	check := func(kind string, found []string, declared map[string]string) {
		fs := map[string]bool{}
		for _, f := range found {
			fs[f] = true
		}
		for _, f := range found {
			if _, ok := declared[f]; !ok {
				t.Errorf("%s: NEW site %s is not declared.\n"+
					"  Does it dispatch on the MEMBER or on the PROPERTY?\n"+
					"  If the property: rewrite it (see matmulInto, P7/91f359f).\n"+
					"  If a genuine special case: add it to the declared map WITH A REASON.\n"+
					"  This census detects change, not correctness — a person has to look.", kind, f)
			}
		}
		for d := range declared {
			if !fs[d] {
				t.Errorf("%s: declared site %s no longer exists — the declaration is stale.\n"+
					"  Remove it, or find where the dispatch moved to.", kind, d)
			}
		}
	}
	check("identity-predicate dispatch", ident, declaredIdentityDispatch)
	check("type switch", tsw, declaredTypeSwitches)

	// A scan that finds nothing is indistinguishable from a broken scanner.
	if len(ident) == 0 && len(tsw) == 0 {
		t.Fatal("the scanner found ZERO dispatch sites — it is broken, not the tree clean")
	}
	t.Logf("dispatch census: %d identity-predicate site(s), %d type switch(es), all declared "+
		"(keyed on content, so line moves do not trip it). "+
		"GREEN MEANS UNCHANGED, NOT CORRECT.", len(ident), len(tsw))
}
