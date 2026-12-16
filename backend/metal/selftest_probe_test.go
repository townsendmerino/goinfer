//go:build darwin && goinfer_testhooks

package metal

import (
	"bytes"
	"regexp"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
)

// H2 on Metal: the resident self-test on a real Apple GPU. A green probe
// on healthy code, and the same probe going RED when the resident's inputs are wrong, which is what makes the green mean
// something. A fixture that does not go resident at a quant is not compared, and the probe's note names it.

// probeQuants are the quants the Metal probe runs: int4 (every fixture goes resident at int4) and int8int8 (native on
// the dense fixtures, llama-tiny and gemma3-vl-tiny; Metal declines the DeltaNet ones, qwen35vl-tiny and qwen35-tiny, at
// int8 (buildDeltaNet), so the probe skips those). int4mix is not probed: it is GGUF-only and every fixture is
// safetensors, so none loads (a real int4mix model's probe records "skipped", nothing checked).
var probeQuants = []string{"int4", "int8int8"}

// notResident are the fixtures Metal does not run resident at each quant, which the probe must name as not probed.
var notResident = map[string][]string{"int8int8": {"qwen35vl-tiny", "qwen35-tiny"}}

// probeFixtures are the decoder's self-test fixtures (decoder/selftestdata), loaded as the probe writes them.
var probeFixtures = []string{"qwen35vl-tiny", "llama-tiny", "gemma3-vl-tiny", "qwen35-tiny", "llama-fastprefill-tiny"}

func requireMetal(t *testing.T) {
	t.Helper()
	d, err := CreateSystemDefaultDevice()
	if err != nil {
		t.Skip("no Metal device: " + err.Error())
	}
	d.ReleaseObjects()
}

// TestResidentSelfTest_fixturePathsOnMetal logs, for every probe fixture and quant, the decode path Metal gives it, so a
// reader sees which fixtures the probe compares at each quant and which ones Metal re-quantizes or keeps off the GPU.
func TestResidentSelfTest_fixturePathsOnMetal(t *testing.T) {
	requireMetal(t)
	for _, quant := range []string{"int4", "int8int8", "int4mix"} {
		for _, fx := range probeFixtures {
			dir := t.TempDir()
			if err := decoder.WriteSelfTestFixtureForTest(dir, fx); err != nil {
				t.Fatal(err)
			}
			m, err := decoder.Load(dir, decoder.Options{Backend: "metal", Quant: quant})
			if err != nil {
				t.Logf("%-8s %-15s load: %v", quant, fx, err)
				continue
			}
			t.Logf("%-8s %-15s %s", quant, fx, m.DecodePath())
			m.Close()
		}
	}
}

func TestResidentSelfTest_passesOnHealthyMetal(t *testing.T) {
	requireMetal(t)
	// A model holding the device, as the real model does when the probe runs after its resident is built.
	hold, err := decoder.Load("../../testdata/llama-tiny", decoder.Options{Backend: "metal", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer hold.Close()
	for _, quant := range probeQuants {
		t0 := time.Now()
		r := decoder.ProbeBackendForTest("metal", quant)
		t.Logf("%s: %s (wall %v)", quant, r.Summary(), time.Since(t0))
		if r.Status != decoder.SelfTestPass {
			t.Errorf("%s: status %s on healthy code: %s", quant, r.Status, r.Summary())
		}
		for _, fx := range notResident[quant] {
			if !bytes.Contains([]byte(r.Note), []byte(fx+": did not go resident on metal")) {
				t.Errorf("%s: %s does not go resident on Metal, and the note does not say it was not probed: %s", quant, fx, r.Note)
			}
		}
	}
}

// TestResidentSelfTest_nativeIsNotProbedOnMetal: Metal takes no f32 weights resident, so an unquantized load's probe
// compares nothing, is skipped (not passed), and names every fixture as not resident.
func TestResidentSelfTest_nativeIsNotProbedOnMetal(t *testing.T) {
	requireMetal(t)
	r := decoder.ProbeBackendForTest("metal", "native")
	t.Logf("native: %s", r.Summary())
	if r.Status != decoder.SelfTestSkipped {
		t.Errorf("native: status %s; want skipped, since no f32 fixture goes resident on Metal: %s", r.Status, r.Summary())
	}
	for _, fx := range probeFixtures {
		if !bytes.Contains([]byte(r.Note), []byte(fx+": did not go resident on metal")) {
			t.Errorf("native: the note does not say %s did not go resident: %s", fx, r.Note)
		}
	}
}

// Each mutation changes ONE input the resident consumes, on the GPU copy of one fixture only. The test also requires that
// the regex changed the config and that the mutated fixture really went resident on Metal: a first CUDA version passed
// vacuously because its mutated fixture (Phi-3) never went resident and the other fixtures carried the pass.
func TestResidentSelfTest_goesRedOnWrongResidentInputs(t *testing.T) {
	requireMetal(t)
	const target = "qwen35vl-tiny"
	if m, err := decoder.Load("../../testdata/"+target, decoder.Options{Backend: "metal", Quant: "int4"}); err != nil {
		t.Fatalf("load %s: %v", target, err)
	} else {
		ok := m.ResidentForwardForTest() != nil
		dp := m.DecodePath()
		m.Close()
		if !ok {
			t.Fatalf("%s does not go resident on Metal at int4 (%s): mutating it would prove nothing", target, dp)
		}
	}
	muts := []struct{ name, re, to string }{
		{"rms epsilon", `"rms_norm_eps":\s*[0-9.eE+-]+`, `"rms_norm_eps": 0.5`},
		{"rope base", `"rope_theta":\s*[0-9.eE+-]+`, `"rope_theta": 3.0`},
	}
	for _, mu := range muts {
		t.Run(mu.name, func(t *testing.T) {
			re := regexp.MustCompile(mu.re)
			changed := 0
			restore := decoder.SetProbeGPUConfigMutatorForTest(func(fixture string, cfg []byte) []byte {
				if fixture != target {
					return cfg
				}
				out := re.ReplaceAll(cfg, []byte(mu.to))
				if !bytes.Equal(out, cfg) {
					changed++
				}
				return out
			})
			defer restore()
			r := decoder.ProbeBackendForTest("metal", "int4")
			t.Logf("%s", r.Summary())
			if changed == 0 {
				t.Fatalf("the mutation %q matched nothing in %s's config, so this proves nothing", mu.name, target)
			}
			if r.Status != decoder.SelfTestDeclined {
				t.Errorf("a wrong %s on the GPU copy left the probe at %s; it must decline", mu.name, r.Status)
			}
			named := false
			for _, mm := range r.Mismatches {
				if bytes.Contains([]byte(mm), []byte(target)) {
					named = true
				}
			}
			if !named {
				t.Errorf("the decline does not name the mutated fixture %s: %v", target, r.Mismatches)
			}
		})
	}
}

// TestResidentSelfTest_q4kIsProbedOnMetal: a q4k load's probe runs its Q4_K fixture on the device and compares it. The
// summary carries the margins against the bars. A skip (the fixture did not go resident) is a failure here: it would
// mean q4k is unchecked on this backend.
func TestResidentSelfTest_q4kIsProbedOnMetal(t *testing.T) {
	requireMetal(t)
	hold, err := decoder.Load("../../testdata/llama-tiny", decoder.Options{Backend: "metal", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer hold.Close()
	r := decoder.ProbeBackendForTest("metal", "q4k")
	t.Logf("q4k: %s", r.Summary())
	if r.Status != decoder.SelfTestPass {
		t.Errorf("q4k: status %s on healthy code: %s", r.Status, r.Summary())
	}
}
