package modelload

import (
	"github.com/townsendmerino/goinfer/decoder"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/internal/runtime/families"
	"github.com/townsendmerino/goinfer/internal/runtime/ggufconfig"
)

// q4kSourceDecline is why the .gguf at src would not run resident on backend at --quant q4k, "" when it would. It reads the
// file's header alone, so it answers before the load chooses its quant; what the build decides from the weights or the device's
// memory is not in it. A header that does not read, or a family no adapter knows, answers "": the load reports that itself.
func q4kSourceDecline(src, backend string) string {
	g, err := decoder.OpenGGUFMmap(src)
	if err != nil {
		return ""
	}
	defer g.Close()
	cfg, err := ggufconfig.Read(g)
	if err != nil {
		return ""
	}
	a, _, err := families.Resolve(cfg)
	if err != nil {
		return ""
	}
	return q4kDecline(a, backend)
}

// q4kDecline is q4kSourceDecline for a resolved architecture. SSMResident stays false whatever GOINFER_SSM_RESIDENT says: that
// knob admits Nemotron-H at int8, and CUDA's build then declines every quant but int4.
func q4kDecline(a *darch.Architecture, backend string) string {
	why := decoder.Admit(decoder.AdmitFacts{Arch: a, Backend: backend, Residency: true, QuantLabel: "q4k", ActGroup: 32}).Why
	if why == "" && backend == "cuda" {
		why = a.CUDAPer32Decline()
	}
	return why
}
