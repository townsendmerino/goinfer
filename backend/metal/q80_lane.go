//go:build darwin

package metal

import (
	"fmt"
	"unsafe"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/metal/kernels"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/nativetab"
)

// q8_0GemvRows is the rows a simdgroup of the q4k lane's native Q8_0 GEMV (gemv_q8_0_f32_rows<R>).
const q8_0GemvRows = 4

// usesQ4KLane reports whether m runs on the f32-activation q4k lane: either --quant q4k or a dense model carrying
// native Q8_0, NVFP4, or MXFP4 body projections.
func usesQ4KLane(m residentModel) bool {
	return m.Quant() == "q4k" || hasNativeDenseProj(m)
}

// hasNativeDenseProj reports whether any dense body projection in m carries native Q8_0, NVFP4, or MXFP4 blocks.
func hasNativeDenseProj(m residentModel) bool {
	w := m.Weights()
	if w == nil {
		return false
	}
	for l := range w.Layers {
		lw := &w.Layers[l]
		for _, wm := range []*linalg.WeightMat{&lw.QProj, &lw.KProj, &lw.VProj, &lw.OProj, &lw.GateProj, &lw.UpProj, &lw.DownProj} {
			switch wm.Kind() {
			case linalg.KindQ8_0, linalg.KindNVFP4, linalg.KindMXFP4:
				return true
			}
		}
	}
	return false
}

// hasNativeFP4Proj reports whether any dense body projection in m carries native NVFP4 or MXFP4 blocks.
func hasNativeFP4Proj(m residentModel) bool {
	w := m.Weights()
	if w == nil {
		return false
	}
	for l := range w.Layers {
		lw := &w.Layers[l]
		for _, wm := range []*linalg.WeightMat{&lw.QProj, &lw.KProj, &lw.VProj, &lw.OProj, &lw.GateProj, &lw.UpProj, &lw.DownProj} {
			switch wm.Kind() {
			case linalg.KindNVFP4, linalg.KindMXFP4:
				return true
			}
		}
	}
	return false
}

// unsupportedNativeDenseProj names the first dense body projection held in a native low-bit GGUF kind without a Metal
// dense kernel (anything other than NVFP4 or MXFP4, e.g. Q2_0, IQ1_S, IQ2_XXS/XS/S), or "" when none exists.
func unsupportedNativeDenseProj(m residentModel) string {
	w := m.Weights()
	if w == nil {
		return ""
	}
	for l := range w.Layers {
		lw := &w.Layers[l]
		for _, p := range []struct {
			name string
			wm   *linalg.WeightMat
		}{
			{"q_proj", &lw.QProj}, {"k_proj", &lw.KProj}, {"v_proj", &lw.VProj}, {"o_proj", &lw.OProj},
			{"gate_proj", &lw.GateProj}, {"up_proj", &lw.UpProj}, {"down_proj", &lw.DownProj},
		} {
			if p.wm.Rows() == 0 {
				continue
			}
			k := p.wm.Kind()
			if linalg.IsGGMLKind(k) && k != linalg.KindNVFP4 && k != linalg.KindMXFP4 {
				return fmt.Sprintf("layer %d %s (%s)", l, p.name, k)
			}
		}
	}
	return ""
}

// q4kLaneUnsupportedProj names the first dense body projection on the q4k lane whose kind cannot be uploaded by
// q4kLaneBufOn (such as int4 in a mixed --native-dense load under -quant int4), skipping f32 for f32Projection.
func q4kLaneUnsupportedProj(m residentModel, kq *decoder.KQuantReader) string {
	w := m.Weights()
	if w == nil {
		return ""
	}
	for l := range w.Layers {
		lw := &w.Layers[l]
		for _, p := range []struct {
			name string
			wm   *linalg.WeightMat
		}{
			{"q_proj", &lw.QProj}, {"k_proj", &lw.KProj}, {"v_proj", &lw.VProj}, {"o_proj", &lw.OProj},
			{"gate_proj", &lw.GateProj}, {"up_proj", &lw.UpProj}, {"down_proj", &lw.DownProj},
		} {
			if p.wm.Rows() == 0 {
				continue
			}
			switch p.wm.Kind() {
			case linalg.KindQ4K, linalg.KindQ8_0, linalg.KindNVFP4, linalg.KindMXFP4, "int8", "f32":
				continue
			}
			if kq != nil && kq.Kind(p.wm) != "" && !q4kNativeOffForTest {
				continue
			}
			return fmt.Sprintf("layer %d %s is %s", l, p.name, p.wm.Kind())
		}
	}
	return ""
}

// checkNativeDenseLane declines models carrying native low-bit dense kinds without Metal kernels or q4k-lane models
// with non-int8 non-native projections, and compiles Metal's dense NVFP4/MXFP4 pipelines when needed.
func (b *residentBuild) checkNativeDenseLane() error {
	if why := unsupportedNativeDenseProj(b.m); why != "" {
		return fmt.Errorf("native dense projection %s has no Metal kernel (Metal supports NVFP4 and MXFP4 dense blocks only)", why)
	}
	if !b.r.q4kLane {
		return nil
	}
	if why := q4kLaneUnsupportedProj(b.m, b.kq); why != "" {
		return fmt.Errorf("q4k/native-dense lane requires int8 for non-native projections (%s); load with -quant int8int8", why)
	}
	if hasNativeFP4Proj(b.m) {
		return b.r.bindNativeDense(b.d)
	}
	return nil
}

// bindQ4KLanePipelines binds the q4k lane's decode and batched-step pipelines (Q4_K, Q5_K, Q6_K, Q8_0, and int8).
func (b *residentBuild) bindQ4KLanePipelines() {
	r, pipe := b.r, b.pipe
	r.decodeLaneW4F16 = false
	r.q4kR, r.w8F32R = q4kGemvRows, w8F32GemvRows
	qr, wr := fmt.Sprint(q4kGemvRows), fmt.Sprint(w8F32GemvRows)
	r.pQ4K, r.pQ4KResid, r.pQ4KBias = pipe("gemv_q4k_f32_rows"+qr), pipe("gemv_q4k_f32_resid_rows"+qr), pipe("gemv_q4k_f32_bias_rows"+qr)
	r.pW8F32, r.pW8F32Resid, r.pW8F32Bias = pipe("gemv_w8_f32_rows"+wr), pipe("gemv_w8_f32_resid_rows"+wr), pipe("gemv_w8_f32_bias_rows"+wr)
	r.pRmsF32Out, r.pSwF32 = pipe("rmsnorm_f32_out"), pipe("swiglu_f32")
	r.pRmsF32OutRows, r.pSwF32Rows = pipe("mc3_rmsnorm_f32_out_rows"), pipe("mc3_swiglu_f32_rows")
	for _, spec := range []struct {
		kind string
		dst  *[3]Pipeline
		R    int
	}{
		{"q5k", &r.pQ5K, q5kGemvRows},
		{"q6k", &r.pQ6K, q6kGemvRows},
		{"q8_0", &r.pQ8_0, q8_0GemvRows},
	} {
		*spec.dst = [3]Pipeline{
			pipe(fmt.Sprintf("gemv_%s_f32_rows%d", spec.kind, spec.R)),
			pipe(fmt.Sprintf("gemv_%s_f32_resid_rows%d", spec.kind, spec.R)),
			pipe(fmt.Sprintf("gemv_%s_f32_bias_rows%d", spec.kind, spec.R)),
		}
	}
	for B := 1; B <= batchMaxSeqs; B++ {
		r.pQ4KRows[B], r.pW8F32Rows[B] = pipe(fmt.Sprintf("mc3_gemv_q4k_f32_rows%d", B)), pipe(fmt.Sprintf("mc3_gemv_w8_f32_rows%d", B))
		r.pQ5KRows[B], r.pQ6KRows[B] = pipe(fmt.Sprintf("mc3_gemv_q5k_f32_rows%d", B)), pipe(fmt.Sprintf("mc3_gemv_q6k_f32_rows%d", B))
		r.pQ8_0Rows[B] = pipe(fmt.Sprintf("mc3_gemv_q8_0_f32_rows%d", B))
	}
}

// bindNativeDense compiles NativeMoEMSL's dense NVFP4 and MXFP4 GEMV pipelines and uploads the shared nativetab blob.
func (r *resident) bindNativeDense(d *Device) error {
	if r.nativeTabs != (Buffer{}) {
		return nil
	}
	blob, err := nativetab.Blob()
	if err != nil {
		return fmt.Errorf("metal: native dense tables: %w", err)
	}
	lib, err := d.CompileLibrary(kernels.NativeMoEMSL, MSL3_1)
	if err != nil {
		return fmt.Errorf("metal: compile NativeMoEMSL for dense lane: %w", err)
	}
	arch := d.OpenLibraryArchive(kernels.NativeMoEMSL, MSL3_1, false)
	defer arch.Close()
	for _, spec := range []struct {
		stem string
		dst  *[3]Pipeline
	}{
		{"nvfp4", &r.pNVFP4},
		{"mxfp4", &r.pMXFP4},
	} {
		for i, suffix := range []string{"_f32", "_f32_resid", "_f32_bias"} {
			if spec.dst[i], err = d.NewComputePipelineCached(lib, "gemv_"+spec.stem+suffix, arch); err != nil {
				return fmt.Errorf("metal: native dense kernel gemv_%s%s: %w", spec.stem, suffix, err)
			}
		}
	}
	_ = arch.Flush()
	r.nativeTabs = gpu.NewBufferOfOn(d, mem.LineScratch, blob)
	return nil
}

// q4kNativeDenseDispatch encodes one dense NVFP4 or MXFP4 GEMV segment (plain, residual, or bias) over f32 activation ax.
func (r *resident) q4kNativeDenseDispatch(e *Encoder, sg q4kSeg, resid bool, bias, ax, out, uK Buffer) {
	var pipes [3]Pipeline
	var kind linalg.Kind
	if sg.kind == "nvfp4" {
		pipes, kind = r.pNVFP4, linalg.KindNVFP4
	} else {
		pipes, kind = r.pMXFP4, linalg.KindMXFP4
	}
	tgMem := (nativetab.Kernels[kind].SharedBytes + 15) &^ 15
	grid := ((sg.rows + 31) / 32) * 256
	switch {
	case resid:
		e.DispatchTG(pipes[1], grid, 256, tgMem, sg.w, ax, r.nativeTabs, out, uK, sg.uN, sg.uScale)
	case bias != (Buffer{}):
		e.DispatchTG(pipes[2], grid, 256, tgMem, sg.w, ax, r.nativeTabs, out, uK, sg.uN, sg.uScale, bias.Add(sg.off*4))
	default:
		e.DispatchTG(pipes[0], grid, 256, tgMem, sg.w, ax, r.nativeTabs, out, uK, sg.uN, sg.uScale)
	}
}

// q4kSameRun reports whether b can merge into the current q4kSeg run of kind started at a: NVFP4 and MXFP4 segments
// carry one scalar outScale per segment, so parts with differing outScales stay separate segments.
func q4kSameRun(kq *decoder.KQuantReader, a, b *linalg.WeightMat, kind string) bool {
	if q4kPartKind(kq, b) != kind {
		return false
	}
	if kind == "nvfp4" || kind == "mxfp4" {
		_, _, sa, _ := a.GGML()
		_, _, sb, _ := b.GGML()
		return sa == sb
	}
	return true
}

// q4kSegOutScale returns the scalar outScale for an nvfp4 or mxfp4 group (1 for other kinds).
func q4kSegOutScale(kind string, w *linalg.WeightMat) float32 {
	if kind == "nvfp4" || kind == "mxfp4" {
		_, _, sc, ok := w.GGML()
		if ok {
			return sc
		}
	}
	return 1
}

// q80SingleOn binds one Q8_0 WeightMat's raw 34-byte blocks in place from the shared mapping when 16-byte aligned.
func (a *weightAlias) q80SingleOn(line string, d *Device, w *linalg.WeightMat) (Buffer, bool) {
	if a == nil {
		return Buffer{}, false
	}
	raw, ok := w.Q8_0()
	if !ok || len(raw) == 0 {
		return Buffer{}, false
	}
	base, n, off, in := a.aliasWindow(raw, a.page)
	if !in {
		a.copied++
		a.copiedB += int64(len(raw))
		return Buffer{}, false
	}
	if off%16 != 0 {
		a.declined++
		return Buffer{}, false
	}
	a.q80Tensors++
	a.q80Bytes += int64(len(raw))
	return d.NewBufferNoCopyOn(line, base, n).At(off), true
}

// canAliasQ80 reports whether w's Q8_0 bytes sit in the shared mapping at a 16-byte aligned offset, without recording stats.
func (a *weightAlias) canAliasQ80(w *linalg.WeightMat) bool {
	if a == nil {
		return false
	}
	raw, ok := w.Q8_0()
	if !ok || len(raw) == 0 {
		return false
	}
	_, _, off, in := a.aliasWindow(raw, a.page)
	return in && off%16 == 0
}

// concatQ80On binds wms's Q8_0 blocks as ONE no-copy buffer when they form a single contiguous, 16-byte-aligned run in
// the shared mapping.
func (a *weightAlias) concatQ80On(line string, d *Device, wms []*linalg.WeightMat) (Buffer, bool) {
	if a == nil || len(wms) == 0 {
		return Buffer{}, false
	}
	if len(wms) == 1 {
		return a.q80SingleOn(line, d, wms[0])
	}
	parts := make([][]byte, len(wms))
	total := 0
	for i, w := range wms {
		raw, ok := w.Q8_0()
		if !ok || len(raw) == 0 {
			return Buffer{}, false
		}
		if _, in := a.byteOffset(raw); !in {
			return Buffer{}, false
		}
		if i > 0 {
			prev := parts[i-1]
			if uintptr(unsafe.Pointer(&prev[0]))+uintptr(len(prev)) != uintptr(unsafe.Pointer(&raw[0])) {
				return Buffer{}, false
			}
		}
		parts[i] = raw
		total += len(raw)
	}
	run := unsafe.Slice(&parts[0][0], total)
	base, n, off, ok := a.aliasWindow(run, a.page)
	if !ok || off%16 != 0 {
		return Buffer{}, false
	}
	a.q80Tensors += len(wms)
	a.q80Bytes += int64(total)
	return d.NewBufferNoCopyOn(line, base, n).At(off), true
}

// ggmlRawSingleOn binds one native GGML (NVFP4/MXFP4) WeightMat's raw blocks in place from the shared mapping when 16-byte aligned.
func (a *weightAlias) ggmlRawSingleOn(line string, d *Device, w *linalg.WeightMat) (Buffer, bool) {
	if a == nil {
		return Buffer{}, false
	}
	_, raw, _, ok := w.GGML()
	if !ok || len(raw) == 0 {
		return Buffer{}, false
	}
	base, n, off, in := a.aliasWindow(raw, a.page)
	if !in {
		a.copied++
		a.copiedB += int64(len(raw))
		return Buffer{}, false
	}
	if off%16 != 0 {
		a.declined++
		return Buffer{}, false
	}
	a.nativeDenseTensors++
	a.nativeDenseBytes += int64(len(raw))
	return d.NewBufferNoCopyOn(line, base, n).At(off), true
}

// canAliasGGMLRaw reports whether w's native GGML raw bytes sit in the shared mapping at a 16-byte aligned offset.
func (a *weightAlias) canAliasGGMLRaw(w *linalg.WeightMat) bool {
	if a == nil {
		return false
	}
	_, raw, _, ok := w.GGML()
	if !ok || len(raw) == 0 {
		return false
	}
	_, _, off, in := a.aliasWindow(raw, a.page)
	return in && off%16 == 0
}

// concatGGMLRawOn binds wms's native GGML raw blocks as ONE no-copy buffer when they form a single contiguous,
// 16-byte-aligned run in the shared mapping.
func (a *weightAlias) concatGGMLRawOn(line string, d *Device, wms []*linalg.WeightMat) (Buffer, bool) {
	if a == nil || len(wms) == 0 {
		return Buffer{}, false
	}
	if len(wms) == 1 {
		return a.ggmlRawSingleOn(line, d, wms[0])
	}
	parts := make([][]byte, len(wms))
	total := 0
	for i, w := range wms {
		_, raw, _, ok := w.GGML()
		if !ok || len(raw) == 0 {
			return Buffer{}, false
		}
		if _, in := a.byteOffset(raw); !in {
			return Buffer{}, false
		}
		if i > 0 {
			prev := parts[i-1]
			if uintptr(unsafe.Pointer(&prev[0]))+uintptr(len(prev)) != uintptr(unsafe.Pointer(&raw[0])) {
				return Buffer{}, false
			}
		}
		parts[i] = raw
		total += len(raw)
	}
	run := unsafe.Slice(&parts[0][0], total)
	base, n, off, ok := a.aliasWindow(run, a.page)
	if !ok || off%16 != 0 {
		return Buffer{}, false
	}
	a.nativeDenseTensors += len(wms)
	a.nativeDenseBytes += int64(total)
	return d.NewBufferNoCopyOn(line, base, n).At(off), true
}
