// Package metal registers the cgo-free native-Metal resident decoder backend on darwin.
//
// Blank-import this package from a Go program:
//
//	import _ "github.com/townsendmerino/goinfer/backend/metal"
//
// No build tag is required. Every implementation file in this module is gated by `//go:build darwin`, so importing it
// registers `"metal"` with decoder.RegisterBackend on macOS and compiles as a no-op on Linux and Windows, keeping
// cross-compilation working unchanged.
//
// On Apple silicon, `decoder.DefaultOptions()` and `infer.Open` pick `"metal"` automatically once linked. Admitted
// dense and MoE models run resident on unified memory; a model the resident runner declines falls back to the CPU path
// (or fails with decoder.ErrBackendDeclined when decoder.Options.RequireBackend is set).
package metal
