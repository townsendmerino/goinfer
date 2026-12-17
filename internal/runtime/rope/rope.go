package rope

import (
	"fmt"
	"math"
)

// Apply rotates a single position's projected heads in place. vec is
// [heads, headDim] flattened row-major (a query or key vector for ONE token at
// absolute position pos). invFreq is the precomputed inverse-frequency table
// (arch.ropeInvFreq, with base, scaling, and rotary dim already resolved), so
// the rotated span is rotaryDim = 2*len(invFreq).
//
// NeoX / HF convention (rotate_half, non-interleaved), matching encoder/rope.go
// and HF's apply_rotary_pos_emb:
//
//	x1 = x[:half]; x2 = x[half:rot]
//	out[:half]    = x1*cos - x2*sin
//	out[half:rot] = x2*cos + x1*sin
//
// where θ_d = pos * invFreq[d] for d ∈ [0, rotaryDim/2). When rotaryDim <
// headDim (Phi's partial_rotary_factor), the trailing headDim-rotaryDim dims
// pass through unrotated.
//
// scale is YaRN's attention_factor (mscale), folded into cos/sin so the rotated
// q/k are scaled by it — matching HF, which multiplies cos/sin by
// attention_scaling. Pass 1.0 for non-YaRN families (no scaling).
func Apply(vec []float32, heads, headDim, pos int, invFreq []float64, scale float64) {
	half := len(invFreq) // == rotaryDim/2
	if half == 0 || heads == 0 {
		return
	}
	posF := float64(pos)
	var cosTable, sinTable [128]float64
	var cosBuf, sinBuf []float64
	if half <= len(cosTable) {
		cosBuf, sinBuf = cosTable[:half], sinTable[:half]
	} else {
		cosBuf, sinBuf = make([]float64, half), make([]float64, half)
	}
	for d := range half {
		theta := posF * invFreq[d]
		cosBuf[d] = math.Cos(theta) * scale
		sinBuf[d] = math.Sin(theta) * scale
	}
	_ = cosBuf[half-1]
	_ = sinBuf[half-1]
	for h := range heads {
		off := h * headDim
		hVec := vec[off : off+headDim]
		hVec1 := hVec[:half]
		hVec2 := hVec[half : 2*half]
		_ = hVec1[half-1]
		_ = hVec2[half-1]
		for d := range half {
			c := cosBuf[d]
			s := sinBuf[d]
			x1 := float64(hVec1[d])
			x2 := float64(hVec2[d])
			hVec1[d] = float32(x1*c - x2*s)
			hVec2[d] = float32(x2*c + x1*s)
		}
	}
}

// ApplyInterleaved is the GPT-J / rope_gptj rotation: consecutive dims form
// the rotated pairs (2d, 2d+1) — Cohere/Command-R, Falcon, GPT-J, StableLM. HF's
// CohereRotaryEmbedding does exactly this (rotate_half over x[..., ::2] / x[...,
// 1::2] with repeat_interleave'd cos/sin), which is DIFFERENT from Llama's NeoX
// split-half Apply above. Same θ_d = pos·invFreq[d]; only the pairing differs.
// Partial rotary (rotaryDim < headDim) rotates the first rotaryDim dims and passes
// the tail through, matching Apply.
func ApplyInterleaved(vec []float32, heads, headDim, pos int, invFreq []float64, scale float64) {
	half := len(invFreq) // == rotaryDim/2
	if half == 0 || heads == 0 {
		return
	}
	posF := float64(pos)
	var cosTable, sinTable [128]float64
	var cosBuf, sinBuf []float64
	if half <= len(cosTable) {
		cosBuf, sinBuf = cosTable[:half], sinTable[:half]
	} else {
		cosBuf, sinBuf = make([]float64, half), make([]float64, half)
	}
	for d := range half {
		theta := posF * invFreq[d]
		cosBuf[d] = math.Cos(theta) * scale
		sinBuf[d] = math.Sin(theta) * scale
	}
	_ = cosBuf[half-1]
	_ = sinBuf[half-1]
	for h := range heads {
		off := h * headDim
		hVec := vec[off : off+2*half]
		_ = hVec[2*half-1]
		d := 0
		for ; d+3 < half; d += 4 {
			cb := cosBuf[d : d+4]
			sb := sinBuf[d : d+4]
			hv := hVec[2*d : 2*d+8]
			_ = cb[3]
			_ = sb[3]
			_ = hv[7]
			c0, c1, c2, c3 := cb[0], cb[1], cb[2], cb[3]
			s0, s1, s2, s3 := sb[0], sb[1], sb[2], sb[3]
			x1_0, x2_0 := float64(hv[0]), float64(hv[1])
			x1_1, x2_1 := float64(hv[2]), float64(hv[3])
			x1_2, x2_2 := float64(hv[4]), float64(hv[5])
			x1_3, x2_3 := float64(hv[6]), float64(hv[7])
			hv[0] = float32(x1_0*c0 - x2_0*s0)
			hv[1] = float32(x2_0*c0 + x1_0*s0)
			hv[2] = float32(x1_1*c1 - x2_1*s1)
			hv[3] = float32(x2_1*c1 + x1_1*s1)
			hv[4] = float32(x1_2*c2 - x2_2*s2)
			hv[5] = float32(x2_2*c2 + x1_2*s2)
			hv[6] = float32(x1_3*c3 - x2_3*s3)
			hv[7] = float32(x2_3*c3 + x1_3*s3)
		}
		for ; d < half; d++ {
			c := cosBuf[d]
			s := sinBuf[d]
			x1 := float64(hVec[2*d])
			x2 := float64(hVec[2*d+1])
			hVec[2*d] = float32(x1*c - x2*s)
			hVec[2*d+1] = float32(x2*c + x1*s)
		}
	}
}

// At rotates the token at absolute sequence position seqPos, choosing m-RoPE vs plain scalar RoPE. It is the single seam both
// the batched (forwardN) and per-token (applyRope) RoPE sites call, so the two cannot fork.
//
//   - Not VL (mropePos nil): scalar RoPE at seqPos, for every non-Qwen2.5-VL model.
//   - VL prefill (seqPos within the prefilled m-RoPE positions): m-RoPE 3D.
//   - VL decode (seqPos past the prefill): text positions resume at the block max + 1, i.e. scalar RoPE at seqPos+MRoPEDelta (the
//     image-token grid compressed the position count, so MRoPEDelta is typically negative).
//
// interleave selects GPT-J pairwise rotation (adjacent dims 2d,2d+1) over the NeoX rotate_half layout (dims d, d+half):
// Cohere/Falcon/GPT-J/GLM-OCR vs Llama/Qwen. It applies to the scalar path and, with the contiguous-section layout
// (mropeInterleaved false), to the m-RoPE block: GLM-OCR rotates pairwise with Qwen2.5-VL's contiguous t/h/w sections, which is
// ApplyMRoPEPairwise. Qwen2.5-VL and Qwen3-VL are NeoX m-RoPE (interleave false) and go to ApplyMRoPE. The one combination nothing
// registers, pairwise rotation with Qwen3-VL's strided section layout, falls through to ApplyMRoPE (NeoX) rather than inventing a
// rotation no checkpoint has been checked against.
//
// mropeInterleaved is a separate, unrelated flag: Qwen3-VL's per-frequency-index m-RoPE component layout vs Qwen2.5-VL's
// contiguous-block one (MRoPEComponentInterleaved vs MRoPEComponent). Never confuse the two "interleaved" concepts: one is GPT-J's
// pairwise rotation ordering, the other is which of 3 position components a frequency index maps to under m-RoPE. It is only
// meaningful when mropePos != nil.
func At(vec []float32, heads, headDim, seqPos int, invFreq []float64, scale float64, section []int, mropePos [][3]int, mropeDelta int, interleave, mropeInterleaved bool) {
	rope := Apply
	if interleave {
		rope = ApplyInterleaved
	}
	switch {
	case mropePos == nil:
		rope(vec, heads, headDim, seqPos, invFreq, scale)
	case seqPos < len(mropePos) && interleave && !mropeInterleaved:
		ApplyMRoPEPairwise(vec, heads, headDim, mropePos[seqPos], section, invFreq, scale)
	case seqPos < len(mropePos):
		ApplyMRoPE(vec, heads, headDim, mropePos[seqPos], section, invFreq, scale, mropeInterleaved)
	default:
		rope(vec, heads, headDim, seqPos+mropeDelta, invFreq, scale)
	}
}

// MRoPEDelta returns the m-RoPE position delta for decode: max(any position
// component) + 1 - seqLen, so a token appended at sequence index s decodes at the
// scalar position s + delta (matching HF get_rope_index's mrope_position_delta).
func MRoPEDelta(pos [][3]int, seqLen int) int {
	maxP := 0
	for _, p := range pos {
		for _, c := range p {
			if c > maxP {
				maxP = c
			}
		}
	}
	return maxP + 1 - seqLen
}

// ApplyMRoPE is Qwen2.5-VL's (and, via interleaved, Qwen3-VL's) multimodal RoPE: same rotate_half
// rotation as Apply, but the len(invFreq) frequencies are partitioned across the (temporal,
// height, width) position components, so each frequency d rotates by pos[comp(d)]·invFreq[d].
// section sums to len(invFreq). For a TEXT token the three positions are equal, so this reduces
// EXACTLY to Apply(pos[0]) — the basis for keeping the text path bit-identical, for EITHER
// layout.
//
// NeoX (split-half) rotation only. GLM-OCR's pairwise rotation over contiguous sections is
// ApplyMRoPEPairwise, a separate function so this one stays byte-for-byte what Qwen runs.
//
// interleaved selects which component-lookup formula d maps through: false = MRoPEComponent
// (Qwen2.5-VL's contiguous-block layout, matching HF apply_multimodal_rotary_pos_emb's
// mrope_section*2=[t,h,w,t,h,w] split); true = MRoPEComponentInterleaved (Qwen3-VL's per-index
// strided layout — see that function's own doc comment). Frequency d and its pair half+d always
// fall in the same component under both formulas, so one component index per d suffices either way.
func ApplyMRoPE(vec []float32, heads, headDim int, pos [3]int, section []int, invFreq []float64, scale float64, interleaved bool) {
	half := len(invFreq) // == rotaryDim/2; section sums to this
	if half == 0 || heads == 0 {
		return
	}
	comp := MRoPEComponent
	if interleaved {
		comp = MRoPEComponentInterleaved
	}
	var cosTable, sinTable [128]float64
	var cosBuf, sinBuf []float64
	if half <= len(cosTable) {
		cosBuf, sinBuf = cosTable[:half], sinTable[:half]
	} else {
		cosBuf, sinBuf = make([]float64, half), make([]float64, half)
	}
	for d := range half {
		theta := float64(pos[comp(d, section)]) * invFreq[d]
		cosBuf[d] = math.Cos(theta) * scale
		sinBuf[d] = math.Sin(theta) * scale
	}
	_ = cosBuf[half-1]
	_ = sinBuf[half-1]
	for h := range heads {
		off := h * headDim
		hVec := vec[off : off+headDim]
		hVec1 := hVec[:half]
		hVec2 := hVec[half : 2*half]
		_ = hVec1[half-1]
		_ = hVec2[half-1]
		for d := range half {
			c := cosBuf[d]
			s := sinBuf[d]
			x1 := float64(hVec1[d])
			x2 := float64(hVec2[d])
			hVec1[d] = float32(x1*c - x2*s)
			hVec2[d] = float32(x2*c + x1*s)
		}
	}
}

// ApplyMRoPEPairwise is GLM-OCR's (GLM-4.1V's) multimodal RoPE: the GPT-J pairwise rotation of
// ApplyInterleaved (pair (2d, 2d+1) shares frequency d) with the m-RoPE position component
// for frequency index d taken from the CONTIGUOUS section blocks of MRoPEComponent (d < section[0]
// temporal, the next section[1] height, the rest width). It is not ApplyMRoPE with a flag and not
// ApplyInterleaved with a flag: the two existing functions each fix one of the two axes, and
// no other family needs both, so this is the one place the combination lives.
//
// HF (modeling_glm_ocr.py): GlmOcrTextRotaryEmbedding.apply_mrope builds freqs as
// cat(chunk[i%3] for i, chunk in enumerate(freqs.split(mrope_section))) — contiguous t/h/w blocks —
// emb = cat(freqs, freqs); apply_rotary_pos_emb then keeps the first half of cos/sin,
// repeat_interleave(2)s it, and applies rotate_half_llm (x[..., 0::2] / x[..., 1::2]).
//
// For a TEXT token the three positions are equal, so this reduces EXACTLY (bit-identically) to
// ApplyInterleaved(pos[0]); only image-block positions differ. section sums to len(invFreq).
func ApplyMRoPEPairwise(vec []float32, heads, headDim int, pos [3]int, section []int, invFreq []float64, scale float64) {
	half := len(invFreq) // == rotaryDim/2; section sums to this
	if half == 0 || heads == 0 {
		return
	}
	var cosTable, sinTable [128]float64
	var cosBuf, sinBuf []float64
	if half <= len(cosTable) {
		cosBuf, sinBuf = cosTable[:half], sinTable[:half]
	} else {
		cosBuf, sinBuf = make([]float64, half), make([]float64, half)
	}
	for d := range half {
		theta := float64(pos[MRoPEComponent(d, section)]) * invFreq[d]
		cosBuf[d] = math.Cos(theta) * scale
		sinBuf[d] = math.Sin(theta) * scale
	}
	_ = cosBuf[half-1]
	_ = sinBuf[half-1]
	for h := range heads {
		off := h * headDim
		hVec := vec[off : off+2*half]
		_ = hVec[2*half-1]
		for d := range half {
			c := cosBuf[d]
			s := sinBuf[d]
			x1 := float64(hVec[2*d])
			x2 := float64(hVec[2*d+1])
			hVec[2*d] = float32(x1*c - x2*s)
			hVec[2*d+1] = float32(x2*c + x1*s)
		}
	}
}

// MRoPEComponent returns which position component (0=temporal, 1=height, 2=width)
// frequency index d belongs to, given the cumulative section boundaries.
func MRoPEComponent(d int, section []int) int {
	acc := 0
	for i, n := range section {
		acc += n
		if d < acc {
			return i
		}
	}
	return len(section) - 1 // d == sum(section) shouldn't occur; clamp to width
}

// MRoPEComponentInterleaved is Qwen3-VL's replacement for MRoPEComponent: the SAME 3-way split
// (temporal/height/width) but laid out per-frequency-index instead of as 3 contiguous blocks.
// Qwen2.5-VL's MRoPEComponent partitions [0,half) into 3 CONTIGUOUS runs (chunked: [TTT…HHH…WWW]).
// Qwen3-VL's transformers source (modeling_qwen3_vl.py, Qwen3VLTextRotaryEmbedding.
// recomposition_frequencies) instead starts every index as temporal, then punches a STRIDED hole
// into it for height (every 3rd index starting at 1, up to section[1]*3) and width (every 3rd
// index starting at 2, up to section[2]*3) — transcribed exactly, not paraphrased:
//
//	freqs_thw = freq[0]  # T fills every index by default
//	idx = slice(1, section[1]*3, 3); freqs_thw[idx] = freq[1]  # H overwrites a strided subset
//	idx = slice(2, section[2]*3, 3); freqs_thw[idx] = freq[2]  # W overwrites a strided subset
//
// A DIFFERENT, incompatible formula from MRoPEComponent — not a parameter tweak on it. section
// still sums to half (len(invFreq)); section[0] (temporal) is never referenced directly here
// because temporal is the "everything else" default.
func MRoPEComponentInterleaved(d int, section []int) int {
	switch {
	case d%3 == 1 && d < section[1]*3:
		return 1 // height
	case d%3 == 2 && d < section[2]*3:
		return 2 // width
	default:
		return 0 // temporal — fills everywhere else, including the tail beyond section[1]/[2]*3
	}
}

// MRoPEPositions computes Qwen2.5-VL m-RoPE 3D positions [seq][3] = (temporal,
// height, width) for the token sequence — a port of HF Qwen2_5_VLModel.get_rope_index.
// Text tokens get scalar positions (all three equal); each run of imageToken (one
// image per grid in order, grid = [t,h,w] in patch units) gets the spatial_merge'd
// grid coordinates offset by the running scalar position, after which scalar
// position resumes from that block's max + 1. mismatched image-token / grid counts
// return an error (the caller passes grids that match the placeholder runs).
func MRoPEPositions(ids []int, imageToken int, grids [][3]int, merge int) ([][3]int, error) {
	pos := make([][3]int, len(ids))
	st, img, i := 0, 0, 0
	for i < len(ids) {
		if ids[i] != imageToken {
			pos[i] = [3]int{st, st, st}
			st++
			i++
			continue
		}
		if img >= len(grids) {
			return nil, fmt.Errorf("decoder(mrope): image token at %d but only %d grid(s) given", i, len(grids))
		}
		t, hm, wm := grids[img][0], grids[img][1]/merge, grids[img][2]/merge
		img++
		n := t * hm * wm
		if i+n > len(ids) {
			return nil, fmt.Errorf("decoder(mrope): grid %v needs %d image tokens at %d, sequence too short", grids[img-1], n, i)
		}
		base := st
		for tt := range t {
			for hh := range hm {
				for ww := range wm {
					pos[i] = [3]int{base + tt, base + hh, base + ww}
					i++
				}
			}
		}
		st = base + max(t, max(hm, wm)) // resume scalar from the block's max position + 1
	}
	return pos, nil
}

// MRoPESpan is one placeholder run for MRoPESpanPositions: its place in the prompt, its grid (t, h, w in patch units),
// and, for a video, the temporal step between its frame groups.
type MRoPESpan struct {
	Pos, Len int
	Grid     [3]int
	Video    bool
	TimeStep int
}

// MRoPESpanPositions is MRoPEPositions for a prompt whose placeholder runs are given by position rather than found by
// token, so images and videos can share it. An image span is laid out as MRoPEPositions lays one out. A video span
// follows transformers' get_rope_index for a video: frame group tt takes temporal position base + tt*TimeStep, and the
// text after it resumes at base + max(h, w)/merge, whatever the temporal extent (so a video's temporal positions can run
// past the text that follows it, as in transformers). Spans must be in order, disjoint, and each Len must equal its
// grid's merged token count.
func MRoPESpanPositions(n int, spans []MRoPESpan, merge int) ([][3]int, error) {
	pos := make([][3]int, n)
	st, i := 0, 0
	for k, s := range spans {
		t, hm, wm := s.Grid[0], s.Grid[1]/merge, s.Grid[2]/merge
		if s.Pos < i || s.Len != t*hm*wm || s.Pos+s.Len > n || t <= 0 || hm <= 0 || wm <= 0 {
			return nil, fmt.Errorf("decoder(mrope): span %d at %d (%d tokens, grid %v) does not fit a %d-token prompt after %d", k, s.Pos, s.Len, s.Grid, n, i)
		}
		for ; i < s.Pos; i++ {
			pos[i] = [3]int{st, st, st}
			st++
		}
		step, next := 1, st+max(t, hm, wm)
		if s.Video {
			step, next = s.TimeStep, st+max(hm, wm)
		}
		for tt := range t {
			for hh := range hm {
				for ww := range wm {
					pos[i] = [3]int{st + tt*step, st + hh, st + ww}
					i++
				}
			}
		}
		st = next
	}
	for ; i < n; i++ {
		pos[i] = [3]int{st, st, st}
		st++
	}
	return pos, nil
}
