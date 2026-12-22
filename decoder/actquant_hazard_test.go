package decoder

import (
	"strings"
	"testing"
)

// TestActivationQuantHazard_declinesGPUResidency: a Phi-3 model must not be admitted as resident on any
// GPU backend, because every resident projection quantizes activations to int8 per row and Phi-3's
// activation outliers do not survive that (queue-engineering.md H2). Checked through ResidentEligible,
// the one gate both the runtime (Admit) and the generated hardware matrix use, on a real
// load of the committed tiny Phi-3 fixture.
func TestActivationQuantHazard_declinesGPUResidency(t *testing.T) {
	m, err := Load("../testdata/phi3-tiny", Options{})
	if err != nil {
		t.Fatalf("Load phi3-tiny: %v", err)
	}
	defer m.Close()
	if m.w.Arch.Name != "phi3" {
		t.Fatalf("arch = %q, want phi3", m.w.Arch.Name)
	}
	for _, be := range []string{"cuda", "metal", "webgpu"} {
		if ResidentEligible(m.w.Arch, be) {
			t.Errorf("phi3 admitted as resident on %s; its activation outliers break int8 activations (H2)", be)
		}
		if why := residentGateReason(m.w.Arch, be); !strings.Contains(why, "Phi-3's activation outliers") {
			t.Errorf("%s decline reason %q does not name the activation-quantization hazard", be, why)
		}
	}
	if QuantizesActivations("int8") || QuantizesActivations("f32") || !QuantizesActivations("int4") {
		t.Error("QuantizesActivations: int8/f32 keep f32 activations; int4 does not")
	}
	if ActivationQuantHazard("qwen2") != "" {
		t.Error("a family with no measured hazard must not be flagged")
	}
}

// TestActivationQuantHazard_metalQ4KLane: the one Metal configuration that clears the hazard is the q4k lane, which
// quantizes no activation at all. residentGateReasonAct admits Phi-3 on Metal
// with actSafe, and on WebGPU, whose actSafe is per-32 activation scales over int8 weights; the default (actSafe false)
// still declines both.
func TestActivationQuantHazard_metalQ4KLane(t *testing.T) {
	m, err := Load("../testdata/phi3-tiny", Options{})
	if err != nil {
		t.Fatalf("Load phi3-tiny: %v", err)
	}
	defer m.Close()
	if why := residentGateReasonAct(m.w.Arch, "metal", true); strings.Contains(why, "Phi-3's activation outliers") {
		t.Errorf("the q4k lane (actSafe) on metal still declined for the hazard: %q", why)
	}
	if why := residentGateReasonAct(m.w.Arch, "metal", false); !strings.Contains(why, "Phi-3's activation outliers") {
		t.Errorf("metal without the q4k lane must keep the hazard decline, got %q", why)
	}
	if why := residentGateReasonAct(m.w.Arch, "webgpu", true); strings.Contains(why, "Phi-3's activation outliers") {
		t.Errorf("webgpu with per-32 activation scales (actSafe) still declined for the hazard: %q", why)
	}
	if why := residentGateReasonAct(m.w.Arch, "webgpu", false); !strings.Contains(why, "Phi-3's activation outliers") {
		t.Errorf("webgpu with per-vector scales must keep the hazard decline, got %q", why)
	}
}

// TestActivationQuantHazard_metalW4F16LiftOnly verifies that the Metal W4F16 H2 lift applies strictly
// to Metal int4 loads when GOINFER_METAL_DECODE_LANE is not "w4a8", while w4a8, non-int4 Metal quants,
// CUDA, and WebGPU stay blocked by H2.
func TestActivationQuantHazard_metalW4F16LiftOnly(t *testing.T) {
	for _, tc := range []struct {
		name     string
		quant    string
		backend  string
		lane     string
		wantPass bool
	}{
		{"metal int4 default w4f16", "int4", "metal", "", true},
		{"metal int4 explicit w4f16", "int4", "metal", "w4f16", true},
		{"metal int4 opt-out w4a8", "int4", "metal", "w4a8", false},
		{"metal int4 trimmed uppercase W4A8", "int4", "metal", " W4A8 ", false},
		{"metal int8int8", "int8int8", "metal", "", false},
		{"metal int8", "int8", "metal", "", false},
		{"cuda int4", "int4", "cuda", "", false},
		{"webgpu int4", "int4", "webgpu", "", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			knobs := Knobs{"GOINFER_METAL_DECODE_LANE": tc.lane}
			m, err := Load("../testdata/phi3-tiny", Options{Backend: "cpu", Quant: tc.quant, Knobs: &knobs})
			if err != nil {
				t.Fatalf("Load phi3-tiny (%s): %v", tc.quant, err)
			}
			defer m.Close()
			f := m.admitFacts()
			f.Backend = tc.backend
			f.Residency = true
			got := Admit(f).Why
			if tc.wantPass {
				if got != "" {
					t.Errorf("Admit = %q, want admitted on Metal W4F16", got)
				}
			} else if !strings.Contains(got, "Phi-3's activation outliers") {
				t.Errorf("Admit = %q, want H2 activation-outlier decline", got)
			}
		})
	}
}
