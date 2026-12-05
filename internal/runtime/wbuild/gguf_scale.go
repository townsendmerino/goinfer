package wbuild

import (
	"fmt"
	"slices"
	"strings"
	"sync"

	"github.com/townsendmerino/aikit/embed"
)

// ggufScales is a GGUF's weight scales and what one build did with each. A weight scale is an F32 tensor named
// "<base>.scale" beside a weight "<base>.weight" (llama.cpp's name, read by its llama_model w_scales map) or
// "<name>.scale" beside a weight "<name>", holding one value for a 2-D weight or one per expert ({n_expert}) for a 3-D
// expert tensor; the weight's true value is its stored value times the scale. A ".scale" tensor of any other shape (Gemma 4's
// {hidden} router scale) is a model parameter, not a weight scale, as llama.cpp also reads it.
//
// Each weight scale must be consumed exactly once per build: applied by scaledRowDequantizer, or claimed by a family that
// applies it itself (claim). unconsumed reports any left over, which BuildWeightsFromGGUF turns into a load error, so a
// family or tensor path that reads a scaled weight some other way refuses the file instead of loading the weight unscaled.
// Safe for concurrent use: experts load in parallel.
type ggufScales struct {
	g        *embed.GGUFFile
	arch     string            // the file's general.architecture, which familyClaimsScale keys on
	byWeight map[string]string // weight tensor name -> its scale tensor name
	err      error             // a weight with two scales; the build refuses the file before loading (ggufBuild.load)

	mu   sync.Mutex
	used map[string]string // scale tensor name -> "applied" or "claimed"
}

// newGGUFScales finds g's weight scales. Two scales for one weight (both naming forms present) sets err: which one the
// file means cannot be told.
func newGGUFScales(g *embed.GGUFFile) *ggufScales {
	arch, _ := g.Str("general.architecture")
	sc := &ggufScales{g: g, arch: arch, byWeight: map[string]string{}, used: map[string]string{}}
	for _, s := range g.Names() {
		base, ok := strings.CutSuffix(s, ".scale")
		if !ok {
			continue
		}
		for _, w := range []string{base + ".weight", base} {
			if w == s || !g.Has(w) || !isWeightScale(g, w, s) {
				continue
			}
			if prev, dup := sc.byWeight[w]; dup && sc.err == nil {
				sc.err = fmt.Errorf("decoder(gguf): %q has two scales, %q and %q", w, prev, s)
			}
			sc.byWeight[w] = s
		}
	}
	return sc
}

// isWeightScale reports whether tensor s has a weight scale's shape for weight w: one element for a 2-D weight, and for a
// 3-D one an element per slice of the outermost dimension (llama.cpp's check: nelements(s) == ne[2] == s.ne[0]).
func isWeightScale(g *embed.GGUFFile, w, s string) bool {
	wd, ok1 := g.Dims(w)
	sd, ok2 := g.Dims(s)
	if !ok1 || !ok2 || len(sd) != 1 || len(wd) < 2 || len(wd) > 3 {
		return false
	}
	want := 1
	if len(wd) == 3 {
		want = wd[2]
	}
	return sd[0] == want
}

// has reports whether weight name carries a scale. A K-quant fast path that aliases the file's bytes cannot apply one.
func (sc *ggufScales) has(name string) bool {
	_, ok := sc.byWeight[name]
	return ok
}

// mark records that the scale s was consumed as how, refusing a second consumption.
func (sc *ggufScales) mark(s, how string) error {
	sc.mu.Lock()
	defer sc.mu.Unlock()
	if prev, ok := sc.used[s]; ok {
		return fmt.Errorf("decoder(gguf): scale %q %s twice (already %s)", s, how, prev)
	}
	sc.used[s] = how
	return nil
}

// familyClaimsScale reports whether arch's forward applies weight's scale itself, so the load reads the weight unscaled and
// hands the family the scale (claim). It is the one list of such scales: AppliedWeightScales reads it to tell, from the header
// alone, which scales a load multiplies into the weights.
func familyClaimsScale(ggufArch, weight string) bool {
	// Gemma 4's per-expert scale on the renormalized top-k weights (Gemma4MoEWeights.PerExpertScale).
	return ggufArch == "gemma4" && strings.HasSuffix(weight, ".ffn_down_exps.weight")
}

// claim reads weight's scale for a family that applies it in its own forward pass (familyClaimsScale), so the weight itself
// is read unscaled. It returns the scale's values, or nil and no error when weight has none.
func (sc *ggufScales) claim(weight string) ([]float32, error) {
	s, ok := sc.byWeight[weight]
	if !ok {
		return nil, nil
	}
	if !familyClaimsScale(sc.arch, weight) {
		return nil, fmt.Errorf("decoder(gguf): %q: claimed by a family that familyClaimsScale does not list", s)
	}
	if err := sc.mark(s, "claimed"); err != nil {
		return nil, err
	}
	_, data, err := sc.g.Tensor(s)
	return data, err
}

// unconsumed returns an error naming every weight scale this build neither applied nor claimed.
func (sc *ggufScales) unconsumed() error {
	sc.mu.Lock()
	defer sc.mu.Unlock()
	var left []string
	for w, s := range sc.byWeight {
		if _, ok := sc.used[s]; !ok {
			left = append(left, fmt.Sprintf("%q (scales %q)", s, w))
		}
	}
	if len(left) == 0 {
		return nil
	}
	slices.Sort(left)
	return fmt.Errorf("decoder(gguf): this family's loader does not apply %d weight scale(s): %s; refusing to load the weights unscaled", len(left), strings.Join(left, ", "))
}

// AppliedWeightScales lists, sorted, the weight scales a load of g multiplies into its weights: every weight scale but
// those the family claims. It reads the header and tensor directory only. A .giw built from g before the loader applied
// them holds those weights unscaled, so the sidecar cache keys freshness on this list (sidecar.AppliedWeightScales).
func AppliedWeightScales(g *embed.GGUFFile) ([]string, error) {
	sc := newGGUFScales(g)
	if sc.err != nil {
		return nil, sc.err
	}
	var out []string
	for w, s := range sc.byWeight {
		if !familyClaimsScale(sc.arch, w) {
			out = append(out, s)
		}
	}
	slices.Sort(out)
	return out, nil
}

// scaledRowDequantizer is g.RowDequantizer(name), with the weight's scale, when it has one, multiplied into every
// dequantized value before quantization: one factor for a 2-D weight, the expert's own for a 3-D expert tensor (expert e
// holds elements [e*rows*cols, (e+1)*rows*cols)). A scale claimed by the family is not applied here; claiming one this
// path has applied, or applying one twice, is an error.
func scaledRowDequantizer(sc *ggufScales, name string) ([]int, func(offset int, dst []float32) error, error) {
	dims, into, err := sc.g.RowDequantizer(name)
	s, ok := sc.byWeight[name]
	if err != nil || !ok {
		return dims, into, err
	}
	sc.mu.Lock()
	claimed := sc.used[s] == "claimed"
	sc.mu.Unlock()
	if claimed {
		return dims, into, nil
	}
	if err := sc.mark(s, "applied"); err != nil {
		return nil, nil, err
	}
	_, scale, err := sc.g.Tensor(s)
	if err != nil {
		return nil, nil, fmt.Errorf("decoder(gguf): %q: %w", s, err)
	}
	per := dims[0] * dims[1] // elements per expert; a 2-D weight's offsets all fall in "expert" 0, its one scale
	return dims, func(offset int, dst []float32) error {
		if err := into(offset, dst); err != nil {
			return err
		}
		for i := 0; i < len(dst); {
			e := (offset + i) / per
			end := min(len(dst), (e+1)*per-offset)
			f := scale[e]
			for j := i; j < end; j++ {
				dst[j] *= f
			}
			i = end
		}
		return nil
	}, nil
}

// scaleNames is the companion scale's tensor name in both naming forms, for releasing its pages beside its weight's.
func scaleNames(name string) [2]string {
	return [2]string{name + ".scale", strings.TrimSuffix(name, ".weight") + ".scale"}
}
