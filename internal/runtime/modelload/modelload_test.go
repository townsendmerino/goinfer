package modelload

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/decoder/fit"
	"github.com/townsendmerino/goinfer/internal/runtime/prequant"
	"github.com/townsendmerino/goinfer/internal/testassets"
	"github.com/townsendmerino/goinfer/internal/testpath"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestTokenizerFromTok_reportsBothErrors (N-25): this is the one place all three apps read a .giw's tok half; when the
// bytes are neither a GGUF nor a tokenizer.json, the error names BOTH attempts, since a JSON-only error points at the
// wrong half of a corrupt GGUF-sourced bundle.
func TestTokenizerFromTok_reportsBothErrors(t *testing.T) {
	_, err := TokenizerFromTok([]byte("neither a GGUF nor JSON"))
	if err == nil {
		t.Fatal("garbage tok half parsed")
	}
	msg := err.Error()
	if !strings.Contains(msg, "not a GGUF") || !strings.Contains(msg, "not tokenizer.json") {
		t.Errorf("error must name both the GGUF and the JSON attempt, got: %v", err)
	}
}

// A plain path is returned untouched — the property that lets fit, serve and chat all resolve every
// --model value without changing what an existing path means.
func TestResolve_plainPathUntouched(t *testing.T) {
	for _, p := range []string{"/models/x.gguf", "rel/dir", "x.giw", "hfdir/hf:not-a-prefix"} {
		got, err := Resolve(context.Background(), p)
		if err != nil || got != p {
			t.Errorf("Resolve(%q) = %q, %v; want the path unchanged", p, got, err)
		}
	}
}

// --lora with a .gguf (or .giw) is refused, and refused BEFORE a sidecar is built. A merged LoRA needs a
// safetensors base; the direct .gguf load always said so, but the sidecar default turned the .gguf into a.
// giw first, and the .giw path ignored LoRA — the adapter was dropped without a word.
func TestLoad_loraOnAQuantizedFileIsRefusedBeforeTranscoding(t *testing.T) {
	raw, err := os.ReadFile(filepath.Join("../../../testdata/glm-tiny.gguf"))
	if err != nil {
		t.Skipf("tiny fixture: %v", err)
	}
	dir := t.TempDir()
	src := filepath.Join(dir, "tiny.gguf")
	if err := os.WriteFile(src, raw, 0o644); err != nil {
		t.Fatal(err)
	}
	for _, spec := range []string{src, filepath.Join(dir, "tiny.int4.canonical.giw")} {
		_, err := Load(context.Background(), Request{Spec: spec, Opts: decoder.Options{Quant: "int4", LoRA: "/some/adapter"}})
		if err == nil || !strings.Contains(err.Error(), "safetensors base") {
			t.Errorf("Load(%s, LoRA): err = %v, want a refusal naming the safetensors base", filepath.Base(spec), err)
		}
	}
	ents, _ := os.ReadDir(dir)
	for _, e := range ents {
		if strings.HasSuffix(e.Name(), ".giw") {
			t.Errorf("a sidecar %s was built for a load that was going to be refused", e.Name())
		}
	}
}

// TestLoad_safetensorsDirGoesThroughSidecar is G-S18d's load half: where
// the sidecar default holds, a safetensors directory loads through a sidecar built beside it once; the second load
// reuses it without a rebuild; the tokenizer, chat template included, is still the directory's; and -direct-load keeps
// the directory.
func TestLoad_safetensorsDirGoesThroughSidecar(t *testing.T) {
	if !prequant.DefaultToSidecar(false) {
		t.Skip("the sidecar default does not hold on this platform")
	}
	fix := testpath.Testdata(t, "tiny-qwen2-moe")
	ents, err := os.ReadDir(fix)
	if err != nil {
		t.Skipf("tiny fixture: %v", err)
	}
	src := filepath.Join(t.TempDir(), "tiny-qwen2.5-moe") // a dotted name: the sidecar must keep it whole
	if err := os.Mkdir(src, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, e := range ents {
		if e.Type().IsRegular() {
			raw, err := os.ReadFile(filepath.Join(fix, e.Name()))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(src, e.Name()), raw, 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	const tmpl = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
	if err := os.WriteFile(filepath.Join(src, "tokenizer_config.json"), []byte(`{"chat_template": "`+tmpl+`"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	opts := decoder.Options{Quant: "int4", EmbedInt4: true, Backend: "metal"}
	load := func(direct bool) *Result {
		t.Helper()
		res, err := Load(context.Background(), Request{Spec: src, Opts: opts, DirectLoad: direct})
		if err != nil {
			t.Fatalf("Load(direct=%v): %v", direct, err)
		}
		t.Cleanup(func() { res.Model.Close() })
		return res
	}
	first := load(false)
	want := src + fmt.Sprintf(".int4.e4h.metal.v%d.giw", decoder.GIWFormatVersion)
	if first.LoadPath != want {
		t.Fatalf("LoadPath = %q, want the sidecar %q", first.LoadPath, want)
	}
	if first.Source != src {
		t.Errorf("Source = %q, want the directory %q (serve finds the vision tower and the name from it)", first.Source, src)
	}
	if got := first.Tokenizer.ChatTemplate(); got != tmpl {
		t.Errorf("chat template through the sidecar = %q, want the directory's %q", got, tmpl)
	}
	fi1, err := os.Stat(want)
	if err != nil {
		t.Fatal(err)
	}
	if second := load(false); second.LoadPath != want {
		t.Errorf("second LoadPath = %q, want %q", second.LoadPath, want)
	}
	if fi2, _ := os.Stat(want); !fi2.ModTime().Equal(fi1.ModTime()) {
		t.Error("the second load rebuilt a fresh sidecar")
	}
	if d := load(true); d.LoadPath != src {
		t.Errorf("-direct-load LoadPath = %q, want the directory", d.LoadPath)
	}
	// The fixture is a MoE, whose routers stay float32: an explicit --quant int4 must be accepted against the sidecar this
	// load built at int4, and the sidecar must report int4.
	ex, err := Load(context.Background(), Request{Spec: src, Opts: opts, ExplicitQuant: "int4"})
	if err != nil {
		t.Fatalf("an explicit --quant int4 through the sidecar: %v", err)
	}
	t.Cleanup(func() { ex.Model.Close() })
	if ex.LoadPath != want || ex.Model.Quant() != "int4" {
		t.Errorf("explicit int4: LoadPath %q, Quant() %q; want the sidecar and int4", ex.LoadPath, ex.Model.Quant())
	}
	for _, o := range []decoder.Options{{Quant: "int4", LoRA: "/an/adapter"}, {Quant: "q4k"}, {Quant: "bf16"}, {Quant: "f16"}, {Quant: "int4", StreamWeights: true}} {
		if decoder.DirSidecarApplies(src, o) {
			t.Errorf("DirSidecarApplies(%+v) = true, want false", o)
		}
	}
}

// TestNativeGGUFDefault_onlyAQ4KGGUFOnAGPUAtTheDefaultQuant pins the default: a .gguf with Q4_K layers loads directly at
// q4k on CUDA where Q4_K's blocks fit its rows, and on Metal where the default quant already is q4k, when nothing asked otherwise.
// Every other load keeps its route. The asset's hidden width is 896, which the blocks do not divide.
func TestNativeGGUFDefault_onlyAQ4KGGUFOnAGPUAtTheDefaultQuant(t *testing.T) {
	noQ4K := testpath.Testdata(t, "gemma1-tiny.gguf")
	keep := []struct {
		name     string
		src      string
		opts     decoder.Options
		explicit string
		direct   bool
	}{
		{"cpu", "m.gguf", decoder.Options{Backend: "cpu", Quant: "int4"}, "", false},
		{"webgpu", "m.gguf", decoder.Options{Backend: "webgpu", Quant: "int4"}, "", false},
		{"explicit quant", "m.gguf", decoder.Options{Backend: "cuda", Quant: "int4"}, "int4", false},
		{"other default quant", "m.gguf", decoder.Options{Backend: "cuda", Quant: "int8int8"}, "", false},
		{"a directory", "dir", decoder.Options{Backend: "cuda", Quant: "int4"}, "", false},
		{"a .giw", "m.giw", decoder.Options{Backend: "metal", Quant: "int4"}, "", false},
		{"stream-weights", "m.gguf", decoder.Options{Backend: "cuda", Quant: "int4", StreamWeights: true}, "", false},
		{"native-dense", "m.gguf", decoder.Options{Backend: "cuda", Quant: "int4", NativeDense: true}, "", false},
		{"native-experts", "m.gguf", decoder.Options{Backend: "cuda", Quant: "int4", NativeExperts: true}, "", false},
		{"already direct", "m.gguf", decoder.Options{Backend: "cuda", Quant: "int4"}, "", true},
		{"no Q4_K tensors", noQ4K, decoder.Options{Backend: "cuda", Quant: "int4"}, "", false},
	}
	for _, c := range keep {
		q, direct, msg := nativeGGUFDefault(c.src, c.opts, c.explicit, c.direct)
		if q != c.opts.Quant || direct != c.direct || msg != "" {
			t.Errorf("%s: got (%q, %v, %q), want the load unchanged", c.name, q, direct, msg)
		}
	}
	src, err := testassets.Lookup("GOINFER_PREQUANT_GGUF")
	if err != nil {
		t.Skipf("no Q4_K_M .gguf for the positive case: %v", err)
	}
	for _, c := range []struct {
		backend, quant string
		direct         bool
	}{
		{"metal", "q4k", true},
		{"cuda", "q4k", true}, // the family's activation-safe default: int4 is not an option
		{"cuda", "int4", false},
	} {
		q, direct, msg := nativeGGUFDefault(src, decoder.Options{Backend: c.backend, Quant: c.quant}, "", false)
		if q != c.quant || direct != c.direct || msg == "" {
			t.Errorf("%s, Q4_K_M .gguf at the default quant %s: got (%q, %v, %q), want %s, direct %v, a note", c.backend, c.quant, q, direct, msg, c.quant, c.direct)
		}
	}
}

// TestRouteFor_q4kTakesTheSidecar is D8B-G2's app half: a
// q4k .gguf takes its sidecar where the platform defaults to one, refuses -stream-weights, and a directory at q4k stays
// direct.
func TestRouteFor_q4kTakesTheSidecar(t *testing.T) {
	if !prequant.DefaultToSidecar(false) {
		t.Skip("the sidecar default is darwin and linux only")
	}
	if r, err := routeFor("m.gguf", decoder.Options{Quant: "q4k"}, false); err != nil || r != routeSidecar {
		t.Errorf("q4k .gguf: route %v, err %v; want the sidecar", r, err)
	}
	if r, err := routeFor("m.gguf", decoder.Options{Quant: "q4k"}, true); err != nil || r != routeDirect {
		t.Errorf("q4k .gguf with -direct-load: route %v, err %v; want direct", r, err)
	}
	if _, err := routeFor("m.gguf", decoder.Options{Quant: "q4k", StreamWeights: true}, false); err == nil {
		t.Error("q4k .gguf with -stream-weights: no refusal")
	}
	// No pager reads f32 weights (decoder's TestStreamedGIW_pagesOnlyTheQuantsTheFitGuardOffers): streaming would bound nothing.
	for _, q := range []string{"f32", ""} {
		if _, err := routeFor("m.gguf", decoder.Options{Quant: q, StreamWeights: true}, false); err == nil {
			t.Errorf("quant %q .gguf with -stream-weights: no refusal", q)
		}
	}
	for _, q := range []string{"int8", "int8int8", "int4", "int4mix"} {
		if r, err := routeFor("m.gguf", decoder.Options{Quant: q, StreamWeights: true}, false); err != nil || r != routeStreamSidecar {
			t.Errorf("%s .gguf with -stream-weights: route %v, err %v; want the streaming sidecar", q, r, err)
		}
	}
	if r, _ := routeFor(t.TempDir(), decoder.Options{Quant: "q4k"}, false); r != routeDirect {
		t.Errorf("a directory at q4k: route %v, want direct", r)
	}
}

// TestLoad_retriesOnlyAStreamableRefusal is Load's half of the weight-streaming retry: a refused .gguf takes it exactly
// when the refusal says it is streamable, and a refusal that is not keeps its own error with no sidecar begun. The flag's
// other half, which refusals carry it, is decoder's TestFitRefusal_streamableOnlyWhereItPages.
func TestLoad_retriesOnlyAStreamableRefusal(t *testing.T) {
	oldTok, oldLoad := tokenizerFor, firstLoad
	t.Cleanup(func() { tokenizerFor, firstLoad = oldTok, oldLoad })
	tokenizerFor = func(string) (*tokenizer.Tokenizer, error) { return nil, nil }
	const retried = "auto weight-streaming retry"
	for _, streamable := range []bool{false, true} {
		firstLoad = func(string, decoder.Options, string) (*decoder.Model, error) {
			return nil, &fit.FitDeclineError{DenseStreamable: streamable}
		}
		src := filepath.Join(t.TempDir(), "m.gguf")
		if err := os.WriteFile(src, []byte("not a gguf"), 0o644); err != nil {
			t.Fatal(err)
		}
		_, err := Load(context.Background(), Request{Spec: src, DirectLoad: true, Opts: decoder.Options{Backend: "cpu", Quant: "int8"}})
		if err == nil {
			t.Fatalf("streamable=%v: loaded under a refusal", streamable)
		}
		if got := strings.Contains(err.Error(), retried); got != streamable {
			t.Errorf("streamable=%v: retry taken = %v: %v", streamable, got, err)
		}
	}
}

// TestLoad_refusesStreamingABundleThatCannotPage: -stream-weights on a .giw whose weights no pager reads is refused by name, as on
// a .gguf at that quant, before the load; on a bundle a pager reads, the flag stands. firstLoad fails the test if a refused bundle
// reaches it. The reading of a bundle's quant is decoder's TestGIWWeightsQuant; the q4k case names its reading, since a q4k
// bundle takes raw Q4_K tensors no committed fixture here holds.
func TestLoad_refusesStreamingABundleThatCannotPage(t *testing.T) {
	oldTok, oldLoad, oldQuant := tokenizerFor, firstLoad, giwWeightsQuant
	t.Cleanup(func() { tokenizerFor, firstLoad, giwWeightsQuant = oldTok, oldLoad, oldQuant })
	tokenizerFor = func(string) (*tokenizer.Tokenizer, error) { return nil, nil }
	const reason = "weight paging"
	bundle := func(quant string) string {
		out := filepath.Join(t.TempDir(), "m.giw")
		if err := decoder.TranscodeGIW(context.Background(), filepath.Join("../../../testdata/llama-tiny"), out, quant, false, decoder.GIWTargetForBackend("cpu")); err != nil {
			t.Fatal(err)
		}
		return out
	}
	for _, c := range []struct {
		name, spec, read string // read overrides the bundle's reading
		pages            bool
	}{
		{name: "f32", spec: bundle("")},
		{name: "q4k", spec: bundle("int8"), read: "q4k"},
		{name: "int8", spec: bundle("int8"), pages: true},
	} {
		t.Run(c.name, func(t *testing.T) {
			giwWeightsQuant = oldQuant
			if c.read != "" {
				giwWeightsQuant = func(string) (string, error) { return c.read, nil }
			}
			loaded := false
			firstLoad = func(p string, o decoder.Options, a string) (*decoder.Model, error) {
				loaded = true
				return oldLoad(p, o, a)
			}
			res, err := Load(context.Background(), Request{Spec: c.spec, Opts: decoder.Options{Backend: "cpu", StreamWeights: true}})
			if err == nil {
				res.Model.Close()
			}
			if c.pages {
				if err != nil {
					t.Errorf("refused: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), reason) {
				t.Errorf("err %v, want a refusal naming %q", err, reason)
			}
			if loaded {
				t.Error("the bundle was loaded before it was refused, copying a kind-1 bundle onto the heap")
			}
		})
	}
}

// TestLoad_explicitInt4AcceptsItsMoESidecar: an explicit --quant int4 on a MoE safetensors directory is accepted against the
// sidecar the same load builds, and the model reports int4. A MoE's routers stay float32 at every quant, and a float32 body
// weight beside int4 is not a mix (decoder's quantLabel); counted as one, the bundle reads int4mix and CheckGiwQuantMatch
// refuses the load. Built from the committed testdata/mixtral-tiny, so it runs wherever the sidecar default holds.
func TestLoad_explicitInt4AcceptsItsMoESidecar(t *testing.T) {
	if !prequant.DefaultToSidecar(false) {
		t.Skip("the sidecar default does not hold on this platform")
	}
	fix := testpath.Testdata(t, "mixtral-tiny")
	src := filepath.Join(t.TempDir(), "mixtral-tiny")
	if err := os.Mkdir(src, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"config.json", "generation_config.json", "model.safetensors"} {
		raw, err := os.ReadFile(filepath.Join(fix, name))
		if err != nil {
			t.Fatalf("committed fixture %s: %v", name, err)
		}
		if err := os.WriteFile(filepath.Join(src, name), raw, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	vocab := map[string]int{"Ġ": 0, "Ċ": 1, "h": 2, "i": 3, "hi": 4}
	tok, err := json.Marshal(map[string]any{
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{"h i"}},
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false},
		"decoder":       map[string]any{"type": "ByteLevel"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(src, "tokenizer.json"), tok, 0o644); err != nil {
		t.Fatal(err)
	}
	opts := decoder.Options{Quant: "int4", Backend: "cpu"}
	res, err := Load(context.Background(), Request{Spec: src, Opts: opts, ExplicitQuant: "int4"})
	if err != nil {
		t.Fatalf("an explicit --quant int4 on a MoE safetensors directory: %v", err)
	}
	t.Cleanup(func() { res.Model.Close() })
	if !strings.HasSuffix(res.LoadPath, ".giw") {
		t.Fatalf("LoadPath = %q, want the sidecar .giw", res.LoadPath)
	}
	if q := res.Model.Quant(); q != "int4" {
		t.Errorf("the sidecar reports %q, want int4", q)
	}
}

// A sidecar that cannot be built names the way out that works on its route: -direct-load for the default sidecar, and,
// under -stream-weights (which ignores -direct-load), dropping -stream-weights as well.
func TestSidecarBuildError_advisesWhatWorksOnTheRoute(t *testing.T) {
	cause := fmt.Errorf("projected sidecar size ~14.1 GB exceeds 5.2 GB free on this disk")
	stream := sidecarBuildError(routeStreamSidecar, "m.gguf", cause).Error()
	if !strings.Contains(stream, "drop -stream-weights and pass -direct-load") {
		t.Errorf("-stream-weights refusal %q does not say to drop -stream-weights", stream)
	}
	if strings.Contains(stream, "pass -direct-load (or") {
		t.Errorf("-stream-weights refusal %q advises -direct-load alone, which -stream-weights ignores", stream)
	}
	def := sidecarBuildError(routeSidecar, "m.gguf", cause).Error()
	if !strings.Contains(def, "pass -direct-load") || strings.Contains(def, "stream-weights") {
		t.Errorf("default-sidecar refusal %q should advise -direct-load alone", def)
	}
}
