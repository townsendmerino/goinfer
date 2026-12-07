package wbuild

import (
	"fmt"
	"strings"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/aikit/v2/linalg"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
)

// nativeExperts is a 3-D expert tensor stored in one of linalg's native GGUF kinds (linalg.WrapGGML), kept as the file's
// blocks: mat slices one expert's rows out of raw without a copy, so raw aliases the mapping and the load keeps the
// mapping open for the model's life (darch.Weights.GGUF).
type nativeExperts struct {
	name    string
	kind    linalg.Kind
	raw     []byte
	rb      int       // bytes per row
	out, in int       // one expert's rows and columns
	scale   []float32 // the tensor's per-expert weight scale, applied to the matmul output; nil when it has none
}

// NativeExpertPricer is the fit guard's price for the expert tensors a native build of arch keeps as stored (openNativeExperts):
// it reports such a tensor's stored bytes, adding them to *sum, and false for any other tensor. It is nil when arch's loader
// keeps none. LowBitRaw only slices the mapping.
func NativeExpertPricer(g *gguf.GGUFFile, arch string, sum *int64) func(name string, dims []int) (float64, bool) {
	if arch != "inkling2_loop" { // the families whose builders call openNativeExperts
		return nil
	}
	return func(name string, dims []int) (float64, bool) {
		if len(dims) != 3 || !strings.Contains(name, "_exps") {
			return 0, false
		}
		_, typ, raw, ok, err := g.LowBitRaw(name)
		if err != nil || !ok {
			return 0, false
		}
		if _, ok := linalg.GGMLRowBytes(linalg.Kind(strings.ToLower(typ)), dims[0]); !ok {
			return 0, false
		}
		*sum += int64(len(raw))
		return float64(len(raw)), true
	}
}

// NativeExpertsFor resolves whether NativeExperts stays enabled for src: an explicit choice (!isDefault) stays as given,
// while the caller's default stays on only for a .gguf on cpu/cuda (not Quant q4k) that carries supported native low-bit
// expert tensors.
func NativeExpertsFor(src, backend, quant string, on, isDefault bool, open func(string) (*gguf.GGUFFile, error)) bool {
	if !on {
		return false
	}
	if !isDefault {
		return true
	}
	if !strings.HasSuffix(src, ".gguf") || quant == "q4k" {
		return false
	}
	if backend != "" && backend != "cpu" && backend != "cuda" && backend != "metal" {
		return false
	}
	g, err := open(src)
	if err != nil {
		return false
	}
	defer g.Close()
	arch, _ := g.Str("general.architecture")
	var native int64
	k := NativeExpertPricer(g, arch, &native)
	if k == nil {
		return false
	}
	for _, name := range g.Names() {
		if dims, ok := g.Dims(name); ok {
			if _, kept := k(name, dims); kept {
				return true
			}
		}
	}
	return false
}

// CheckNativeExpertsLoad refuses NativeExperts where its weights could not run: non-.gguf sources, unsupported backends,
// or Quant q4k.
func CheckNativeExpertsLoad(src, backend, quant string, on bool) error {
	switch {
	case !on:
		return nil
	case !strings.HasSuffix(src, ".gguf"):
		return fmt.Errorf("decoder: NativeExperts keeps a GGUF's low-bit expert blocks, so it needs a .gguf (got %s)", src)
	case backend != "" && backend != "cpu" && backend != "cuda" && backend != "metal":
		return fmt.Errorf("decoder: NativeExperts runs on the cpu, cuda and metal backends only (got Backend %q)", backend)
	case quant == "q4k":
		return fmt.Errorf("decoder: NativeExperts does not combine with Quant q4k; use int8, int4 or f32 for the other tensors")
	}
	return nil
}

// openNativeExperts returns name as native experts when the build takes them (ggufBuild.native) and the file stores the
// tensor in a native kind, or nil when it does not, and the caller then reads it as before. Taking the tensor consumes its
// weight scale (ggufScales.mark): it is applied to each expert's output, as llama.cpp applies it, not to the weights.
func (b *ggufBuild) openNativeExperts(name string, in, out, nExpert int) (*nativeExperts, error) {
	if !b.native {
		return nil, nil
	}
	if b.sink != nil {
		return nil, fmt.Errorf("decoder(gguf): %q: native experts alias the GGUF mapping, which a .giw does not carry", name)
	}
	defer b.release(name) // the bytes are aliased, not copied: a released page faults back in when the forward reads it
	dims, typ, raw, ok, err := b.g.LowBitRaw(name)
	if err != nil || !ok {
		return nil, err
	}
	if len(dims) != 3 || dims[0] != in || dims[1] != out || dims[2] != nExpert {
		return nil, fmt.Errorf("decoder(gguf): %q dims %v, want [in=%d, out=%d, experts=%d]", name, dims, in, out, nExpert)
	}
	kind := linalg.Kind(strings.ToLower(typ)) // LowBitRaw names ggml's type; the kind is that name lower-cased
	rb, ok := linalg.GGMLRowBytes(kind, in)
	if !ok || len(raw) != nExpert*out*rb {
		return nil, fmt.Errorf("decoder(gguf): %q is %s with %d bytes, not %d rows of %d columns", name, typ, len(raw), nExpert*out, in)
	}
	n := &nativeExperts{name: name, kind: kind, raw: raw, rb: rb, out: out, in: in}
	if s, has := b.scales.byWeight[name]; has {
		if err := b.scales.mark(s, "applied"); err != nil {
			return nil, err
		}
		if _, n.scale, err = b.g.Tensor(s); err != nil {
			return nil, fmt.Errorf("decoder(gguf): %q: %w", s, err)
		}
		if len(n.scale) != nExpert {
			return nil, fmt.Errorf("decoder(gguf): %q has %d values for %d experts", s, len(n.scale), nExpert)
		}
	}
	return n, nil
}

// mat is rows [r0, r0+rows) of expert e, with the expert's scale on its output.
func (n *nativeExperts) mat(e, r0, rows int) (linalg.WeightMat, error) {
	off := (e*n.out + r0) * n.rb
	end := off + rows*n.rb
	s := float32(1)
	if n.scale != nil {
		s = n.scale[e]
	}
	m, err := linalg.WrapGGML(n.kind, n.raw[off:end:end], rows, n.in, s)
	if err != nil {
		return linalg.WeightMat{}, fmt.Errorf("decoder(gguf): %q expert %d: %w", n.name, e, err)
	}
	return m, nil
}

// CountNativeGGML counts w's expert matrices held in a native GGUF kind (openNativeExperts).
func CountNativeGGML(w *darch.Weights) int {
	n := 0
	for i := range w.Layers {
		for _, ex := range w.Layers[i].Experts {
			for _, m := range []*linalg.WeightMat{&ex.Gate, &ex.Up, &ex.Down} {
				if linalg.IsGGMLKind(m.Kind()) {
					n++
				}
			}
		}
	}
	return n
}
