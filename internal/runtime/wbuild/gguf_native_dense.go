package wbuild

import (
	"cmp"
	"errors"
	"fmt"
	"regexp"
	"strings"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/aikit/v2/linalg"
)

// denseProj matches the layer projections a direct GGUF load can keep as the file's blocks (q4kMat, nativeDenseMat). The
// embedding, the head, the routers and the expert stacks are not among them.
var denseProj = regexp.MustCompile(`^blk\.\d+\.(attn_q|attn_k|attn_v|attn_qkv|attn_output|ffn_gate|ffn_up|ffn_down)\.weight$`)

// IsDenseProj reports whether a GGUF tensor name is one of those projections.
func IsDenseProj(name string) bool { return denseProj.MatchString(name) }

var errNoNativeDense = errors.New("decoder: NativeDense: the file has no dense projection in a native GGUF kind (Q2_0, MXFP4, NVFP4, IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS); load it without NativeDense")

// lowBitRows is tensor name's stored blocks when it is a dense projection in one of linalg's native GGUF kinds: rows of rb
// bytes, as many as dims[1]. It only slices the mapping.
func lowBitRows(g *gguf.GGUFFile, name string) (kind linalg.Kind, dims []int, raw []byte, rb int, ok bool, err error) {
	if !IsDenseProj(name) {
		return "", nil, nil, 0, false, nil
	}
	dims, typ, raw, ok, err := g.LowBitRaw(name)
	if err != nil || !ok || len(dims) != 2 {
		return "", nil, nil, 0, false, err
	}
	kind = linalg.Kind(strings.ToLower(typ)) // LowBitRaw names ggml's type; the kind is that name lower-cased
	if rb, ok = linalg.GGMLRowBytes(kind, dims[0]); !ok {
		return "", nil, nil, 0, false, fmt.Errorf("decoder(gguf): %q: %d columns do not divide into %s blocks", name, dims[0], typ)
	}
	return kind, dims, raw, rb, true, nil
}

// storedMats builds the projections a load keeps as the file's blocks.
type storedMats struct {
	alias  *ggufAlias
	scales *ggufScales
	dense  bool // Options.NativeDense
	keep   q4kKeeps
}

// storedMat is tensor name's output rows [0, out) as stored, with ok set, or ok false when the caller is to quantize them at mode.
// kquant then reports a K-quant tensor widened to int8, whose blocks the caller records for a GPU build (NoteKQuant).
func (s *storedMats) storedMat(name string, out, in int, m QuantMode, rowSrc func(r int) int) (wm linalg.WeightMat, mode QuantMode, kquant, ok bool, err error) {
	if wm, ok, err = nativeDenseMat(s.dense, s.alias, s.scales, name, out, in, rowSrc); ok || err != nil {
		return wm, m, false, ok, err
	}
	if s.scales.has(name) || m != QuantQ4K {
		return wm, m, false, false, nil
	}
	wm, ok, err = q4kMat(s.alias, name, out, in, rowSrc, s.keep)
	return wm, QuantInt8I8, true, ok, err
}

// tryStored checks tensor name's 2-D [in, outTotal] shape and attempts storedMat before the caller opens
// scaledRowDequantizer, so nativeDenseMat can consume a .scale companion without a double mark.
func (s *storedMats) tryStored(name string, outTotal, out, in int, mode QuantMode, rowSrc func(r int) int, errTag string) (wm linalg.WeightMat, newMode QuantMode, kquant, ok bool, err error) {
	dims, has := s.alias.g.Dims(name)
	if !has {
		return wm, mode, false, false, nil
	}
	if len(dims) != 2 || dims[0] != in || dims[1] != outTotal {
		return wm, mode, false, false, fmt.Errorf("%s: %q dims %v, want [in=%d, out=%d]", errTag, name, dims, in, outTotal)
	}
	return s.storedMat(name, out, in, mode, rowSrc)
}

// nativeDenseMat is q4kMat for the low-bit kinds under Options.NativeDense: the file's own blocks, whatever the load's
// quant. A 1-element F32 .scale companion tensor not claimed by the family is consumed here and passed to WrapGGML as
// outScale. ok is false, with a nil error, for a tensor of any other type or with a family-claimed scale.
func nativeDenseMat(on bool, alias *ggufAlias, scales *ggufScales, name string, out, in int, rowSrc func(r int) int) (wm linalg.WeightMat, ok bool, err error) {
	if !on {
		return linalg.WeightMat{}, false, nil
	}
	kind, dims, raw, rb, ok, err := lowBitRows(alias.g, name)
	if err != nil || !ok {
		return linalg.WeightMat{}, false, err
	}
	if dims[0] != in {
		return linalg.WeightMat{}, false, fmt.Errorf("decoder(gguf): %q dims %v, want %d columns", name, dims, in)
	}
	outScale := float32(1)
	if scales != nil {
		if scName, has := scales.byWeight[name]; has {
			if familyClaimsScale(scales.arch, name) {
				return linalg.WeightMat{}, false, nil
			}
			// A fused tensor (e.g. attn_qkv or ffn_up split across Q/K/V or gate/up) calls storedMat once per slice;
			// mark the scale on the full matrix or first slice and read its scalar for every slice.
			if out == dims[1] || rowSrc(0) == 0 {
				if err := scales.mark(scName, "applied"); err != nil {
					return linalg.WeightMat{}, false, err
				}
			}
			_, sv, err := alias.g.Tensor(scName)
			_ = alias.g.ReleaseTensors(scName) //nolint:errcheck // advisory; scalar value is copied below
			if err != nil {
				return linalg.WeightMat{}, false, fmt.Errorf("decoder(gguf): %q: %w", scName, err)
			}
			if len(sv) != 1 {
				return linalg.WeightMat{}, false, fmt.Errorf("decoder(gguf): %q has %d values for 2-D weight %q, want 1", scName, len(sv), name)
			}
			outScale = sv[0]
		}
	}
	wm, err = wrapGGUFRows(alias, name, raw, dims[1], rb, out, in, rowSrc, func(raw []byte, rows, cols int) (linalg.WeightMat, error) {
		return linalg.WrapGGML(kind, raw, rows, cols, outScale)
	})
	if err == nil {
		alias.lowBit.Add(1)
	}
	return wm, err == nil, err
}

// NativeDensePricer is the fit guard's price for a projection a NativeDense build keeps as stored: its stored bytes, and false
// for any other tensor, unless rest (nil for none) prices it.
func NativeDensePricer(g *gguf.GGUFFile, rest func(name string, dims []int) (float64, bool)) func(name string, dims []int) (float64, bool) {
	sc := newGGUFScales(g)
	return func(name string, dims []int) (float64, bool) {
		if !sc.has(name) || !familyClaimsScale(sc.arch, name) {
			if _, _, raw, _, ok, err := lowBitRows(g, name); ok && err == nil {
				return float64(len(raw)), true
			}
		}
		if rest == nil {
			return 0, false
		}
		return rest(name, dims)
	}
}

// CheckNativeLoad is CheckNativeExpertsLoad and checkNativeDenseLoad.
func CheckNativeLoad(src, backend, quant string, stream, experts, dense bool) error {
	return cmp.Or(CheckNativeExpertsLoad(src, backend, quant, experts), checkNativeDenseLoad(src, backend, stream, dense))
}

// checkNativeDenseLoad refuses NativeDense where its weights could not run: a source that is not a .gguf, an unsupported
// GPU backend, or weight streaming, which pages a .giw.
func checkNativeDenseLoad(src, backend string, stream, on bool) error {
	switch {
	case !on:
		return nil
	case !strings.HasSuffix(src, ".gguf"):
		return fmt.Errorf("decoder: NativeDense keeps a GGUF's low-bit blocks, so it needs a .gguf (got %s)", src)
	case backend != "" && backend != "auto" && backend != "cpu" && backend != "metal" && backend != "cuda":
		return fmt.Errorf("decoder: NativeDense runs on the cpu, metal and cuda backends only (got Backend %q)", backend)
	case stream:
		return errors.New("decoder: NativeDense does not combine with StreamWeights, which pages a .giw's int8 and int4 weights")
	}
	return nil
}

// Q4KKeptBytes is a dense projection's resident bytes under q4k when the GGUF stores it as Q4_K, or as Q8_0 and the load
// keeps that (q80): its blocks as they are. ok is false for any other tensor. It only slices the mapping, so no tensor data is read.
func Q4KKeptBytes(g *gguf.GGUFFile, name string, dims []int, q80 bool) (float64, bool) {
	if len(dims) != 2 || dims[0]%32 != 0 || !IsDenseProj(name) {
		return 0, false
	}
	_, raw, ok, err := g.Q4KRaw(name)
	if err == nil && !ok && q80 {
		_, raw, ok, err = g.Q8_0Raw(name)
	}
	if err != nil || !ok {
		return 0, false
	}
	return float64(len(raw)), true
}
