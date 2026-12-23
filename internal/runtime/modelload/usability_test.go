package modelload

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/prequant"
	"github.com/townsendmerino/goinfer/internal/testpath"
	"github.com/townsendmerino/goinfer/pull"
)

func TestResolveAndLoad_shortNameAndBareRefHint(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("XDG_CACHE_HOME", filepath.Join(home, ".cache"))
	t.Setenv("LocalAppData", filepath.Join(home, "AppData", "Local"))

	// Missing owner/repo:quant without hf: includes a "did you mean hf:<spec>?" hint on Load.
	spec := "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF:q4_k_m"
	_, err := Load(context.Background(), Request{Spec: spec, Opts: decoder.Options{Backend: "cpu", Quant: "int4"}})
	if err == nil || !strings.Contains(err.Error(), "did you mean hf:"+spec) {
		t.Errorf("Load(%q) err = %v; want 'did you mean hf:%s'", spec, err, spec)
	}

	// Curated directory short name resolves when cached.
	short := "qwen3-vl-2b"
	c, ok := pull.Recommended(short)
	if !ok || !c.IsDirectory() {
		t.Fatalf("%s missing in registry", short)
	}
	dir, err := pull.CacheDir(c.Repo)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := []byte(`{"model_type":"qwen3_vl"}`)
	if err := os.WriteFile(filepath.Join(dir, "config.json"), cfg, 0o644); err != nil {
		t.Fatal(err)
	}
	marker, _ := json.Marshal(map[string]any{
		"repo":  c.Repo,
		"files": []map[string]any{{"Path": "config.json", "Size": len(cfg), "SHA256": ""}},
	})
	if err := os.WriteFile(filepath.Join(dir, ".goinfer-checkpoint.json"), marker, 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := Resolve(context.Background(), short)
	if err != nil || got != dir {
		t.Errorf("Resolve(%q) = (%q, %v), want (%q, nil)", short, got, err, dir)
	}
}

func TestRouteFor_streamWeightsSafetensorsDirUsesDirSidecar(t *testing.T) {
	if !prequant.DefaultToSidecar(false) {
		t.Skip("sidecar default does not hold on this platform")
	}
	fix := testpath.Testdata(t, "tiny-qwen2-moe")
	ents, err := os.ReadDir(fix)
	if err != nil {
		t.Skipf("tiny fixture: %v", err)
	}
	src := filepath.Join(t.TempDir(), "tiny-stream-dir")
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

	r, err := routeFor(src, decoder.Options{Quant: "int4", StreamWeights: true}, false)
	if err != nil || r != routeDirSidecar {
		t.Fatalf("routeFor(safetensors dir, StreamWeights=true, int4) = (%v, %v), want routeDirSidecar", r, err)
	}
	for _, badQ := range []string{"", "f32", "q4k", "bf16", "f16"} {
		if _, err := routeFor(src, decoder.Options{Quant: badQ, StreamWeights: true}, false); err == nil {
			t.Errorf("routeFor(safetensors dir, StreamWeights=true, Quant=%q) succeeded, want error", badQ)
		}
	}

	res, err := Load(context.Background(), Request{
		Spec: src,
		Opts: decoder.Options{Backend: "cpu", Quant: "int4", StreamWeights: true, AcceptSlowMoE: true},
	})
	if err != nil {
		t.Fatalf("Load(safetensors dir, StreamWeights=true): %v", err)
	}
	defer res.Model.Close()
	if !strings.HasSuffix(res.LoadPath, ".giw") {
		t.Errorf("LoadPath = %q, want .giw sidecar", res.LoadPath)
	}
	if !res.Opts.StreamWeights {
		t.Error("Result.Opts.StreamWeights = false, want true")
	}
}
