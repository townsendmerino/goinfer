//go:build darwin

package metal

import (
	"fmt"
	"slices"

	"github.com/townsendmerino/aikit/v2/linalg"
	gpu "github.com/townsendmerino/goinfer/backend/metal/internal/gpudev"
	"github.com/townsendmerino/goinfer/backend/metal/kernels"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
	"github.com/townsendmerino/goinfer/internal/runtime/mem"
	"github.com/townsendmerino/goinfer/internal/runtime/nativetab"
)

// metalNativeKernels holds the compiled NativeMoEMSL pipelines, the shared lookup-table blob, and cached uint32
// Kblocks uniform buffers.
type metalNativeKernels struct {
	fn      map[linalg.Kind][2]Pipeline // [plain, wacc]
	tabs    Buffer
	kBlocks map[int]Buffer
}

func loadMetalNativeKernels(d *Device) (*metalNativeKernels, error) {
	blob, err := nativetab.MetalBlob()
	if err != nil {
		return nil, fmt.Errorf("metal: native expert tables: %w", err)
	}
	lib, err := d.CompileLibrary(kernels.NativeMoEMSL, MSL3_1)
	if err != nil {
		return nil, fmt.Errorf("metal: compile NativeMoEMSL: %w", err)
	}
	arch := d.OpenLibraryArchive(kernels.NativeMoEMSL, MSL3_1, false)
	defer arch.Close()
	ns := &metalNativeKernels{
		fn:      make(map[linalg.Kind][2]Pipeline, len(nativetab.MetalKernels)),
		tabs:    gpu.NewBufferOfOn(d, mem.LineScratch, blob),
		kBlocks: map[int]Buffer{},
	}
	for kind, k := range nativetab.MetalKernels {
		var p [2]Pipeline
		for i, suffix := range []string{"_moe", "_moe_wacc"} {
			if p[i], err = d.NewComputePipelineCached(lib, "gemv_"+k.Stem+suffix, arch); err != nil {
				return nil, fmt.Errorf("metal: native kernel gemv_%s%s: %w", k.Stem, suffix, err)
			}
		}
		ns.fn[kind] = p
	}
	_ = arch.Flush()
	return ns, nil
}

func (ns *metalNativeKernels) uKBlocks(d *Device, kblocks int) Buffer {
	if b, ok := ns.kBlocks[kblocks]; ok {
		return b
	}
	b := gpu.NewBufferOfOn(d, mem.LineScratch, []uint32{uint32(kblocks)})
	ns.kBlocks[kblocks] = b
	return b
}

func hasMetalNativeKernel(kind linalg.Kind) bool {
	_, has := nativetab.MetalKernels[kind]
	return has
}

func isNativeGGML(wm *linalg.WeightMat) bool {
	kind, _, _, ok := wm.GGML()
	if !ok {
		return false
	}
	return hasMetalNativeKernel(kind)
}

// collectNativeStack validates that ws is a homogeneous native GGUF stack of nE experts and returns its kind, raw
// slices, per-expert byte count, column count, and per-expert output scales. Returns kind == "" if ws[0] is not native.
func collectNativeStack(ws []*linalg.WeightMat, nE int) (kind linalg.Kind, raws [][]byte, expBytes, K int, scales []float32, err error) {
	k0, _, _, ok := ws[0].GGML()
	if !ok {
		return "", nil, 0, 0, nil, nil
	}
	if _, has := nativetab.MetalKernels[k0]; !has {
		return "", nil, 0, 0, nil, fmt.Errorf("metal: no native kernel for %s experts", k0)
	}
	if nE <= 0 || len(ws)%nE != 0 {
		return "", nil, 0, 0, nil, fmt.Errorf("metal: native stack of %d members over %d experts", len(ws), nE)
	}
	per := len(ws) / nE
	K = ws[0].Cols()
	scales = make([]float32, nE)
	raws = make([][]byte, len(ws))
	var totalBytes int
	for i, w := range ws {
		k, raw, s, ok := w.GGML()
		if !ok || k != k0 || w.Cols() != K {
			return "", nil, 0, 0, nil, fmt.Errorf("metal: native stack member %d is %s/%d, want %s/%d", i, w.Kind(), w.Cols(), k0, K)
		}
		e := i / per
		if i%per == 0 {
			scales[e] = s
		} else if s != scales[e] {
			return "", nil, 0, 0, nil, fmt.Errorf("metal: expert %d scales %v != %v", e, scales[e], s)
		}
		if i < per {
			expBytes += len(raw)
		}
		raws[i] = raw
		totalBytes += len(raw)
	}
	if expBytes%4 != 0 || totalBytes != expBytes*nE {
		return "", nil, 0, 0, nil, fmt.Errorf("metal: native %s experts of %d bytes do not stack in words", k0, expBytes)
	}
	return k0, raws, expBytes, K, scales, nil
}

func uploadNativeBytesOn(line string, d *Device, raws [][]byte, total int) Buffer {
	dst := make([]byte, total)
	at := 0
	for _, r := range raws {
		copy(dst[at:], r)
		at += len(r)
	}
	return gpu.NewBufferOfOn(d, line, dst)
}

// uploadPhysNativeExperts handles Inkling 2 physical layers whose gate‖up and/or down stacks are native GGUF low-bit
// blocks (either resident or paged). Returns handled=false if neither stack is native.
func (ik *inkling2Resident) uploadPhysNativeExperts(d *Device, pl *inkling2PhysLayer, experts []archparts.ExpertWeights) (handled bool, err error) {
	nE := len(experts)
	guMats := make([]*linalg.WeightMat, 0, 2*nE)
	downMats := make([]*linalg.WeightMat, 0, nE)
	for e := range experts {
		guMats = append(guMats, &experts[e].Gate, &experts[e].Up)
		downMats = append(downMats, &experts[e].Down)
	}
	guKind, guRaws, guExpB, guK, guSc, err := collectNativeStack(guMats, nE)
	if err != nil {
		return true, err
	}
	dnKind, dnRaws, dnExpB, dnK, dnSc, err := collectNativeStack(downMats, nE)
	if err != nil {
		return true, err
	}
	if guKind == "" && dnKind == "" {
		return false, nil
	}
	if ik.nat == nil {
		if ik.nat, err = loadMetalNativeKernels(d); err != nil {
			return true, err
		}
	}
	pl.guNative, pl.downNative = guKind, dnKind
	if guKind != "" {
		pl.expGuScale = NewBufferFloatsOn(mem.LineExperts, d, guSc)
		pl.uGuKBlocks = ik.nat.uKBlocks(d, guK/nativetab.MetalKernels[guKind].BlockElems)
	}
	if dnKind != "" {
		pl.expDScale = NewBufferFloatsOn(mem.LineExperts, d, dnSc)
		pl.uDownKBlocks = ik.nat.uKBlocks(d, dnK/nativetab.MetalKernels[dnKind].BlockElems)
	}
	if ik.paged {
		return true, ik.uploadPhysNativePaged(d, pl, experts, guKind, guRaws, guExpB, dnKind, dnRaws, dnExpB)
	}
	if guKind != "" {
		pl.expGuW = uploadNativeBytesOn(mem.LineExperts, d, guRaws, guExpB*nE)
	} else if ik.w8 {
		pl.expGuW, pl.expGuS = int8ConcatOn(mem.LineExperts, d, ik.alias, guMats...)
	} else {
		pl.expGuW, pl.expGuS = int4ConcatOn(mem.LineExperts, d, guMats...)
	}
	if dnKind != "" {
		pl.expDW = uploadNativeBytesOn(mem.LineExperts, d, dnRaws, dnExpB*nE)
	} else if ik.w8 {
		pl.expDW, pl.expDS = int8ConcatOn(mem.LineExperts, d, ik.alias, downMats...)
	} else if !ik.narrowDown {
		pl.expDW, pl.expDS = int4ConcatOn(mem.LineExperts, d, downMats...)
	} else {
		pl.expDW, pl.expDS, err = ink2NarrowInt4Concat(mem.LineExperts, d, downMats...)
	}
	return true, err
}

func (ik *inkling2Resident) uploadPhysNativePaged(d *Device, pl *inkling2PhysLayer, experts []archparts.ExpertWeights,
	guKind linalg.Kind, guRaws [][]byte, guExpB int, dnKind linalg.Kind, dnRaws [][]byte, dnExpB int) error {
	var nGuW, nGuS, nDW, nDS int
	if guKind != "" {
		nGuW, nGuS = guExpB/4, 1
	} else {
		gw0, gs0, ok1 := int4DirectWords(&experts[0].Gate)
		uw0, us0, ok2 := int4DirectWords(&experts[0].Up)
		if !ok1 || !ok2 {
			return errPagedExpertsNotInt4
		}
		nGuW, nGuS = len(gw0)+len(uw0), len(gs0)+len(us0)
	}
	if dnKind != "" {
		nDW, nDS = dnExpB/4, 1
	} else {
		dw0, ds0, ok := int4DirectWords(&experts[0].Down)
		if !ok {
			return errPagedExpertsNotInt4
		}
		nDW, nDS = len(dw0), len(ds0)
	}
	dummyS := []uint16{0}
	stage := func(e int) ([]byte, []uint16, []byte, []uint16) {
		var guB, dB []byte
		var guS, dS []uint16
		if guKind != "" {
			guB, guS = slices.Concat(guRaws[2*e], guRaws[2*e+1]), dummyS
		} else {
			gw, _ := int4DirectBytesOnly(&experts[e].Gate)
			uw, _ := int4DirectBytesOnly(&experts[e].Up)
			guB = slices.Concat(gw, uw)
			guS = slices.Concat(experts[e].Gate.Int4ScalesF16(), experts[e].Up.Int4ScalesF16())
		}
		if dnKind != "" {
			dB, dS = dnRaws[e], dummyS
		} else {
			dB, _ = int4DirectBytesOnly(&experts[e].Down)
			dS = experts[e].Down.Int4ScalesF16()
		}
		return guB, guS, dB, dS
	}
	pl.pool = newExpertPool(d, ik.slots, nGuW, nGuS, nDW, nDS, stage)
	return nil
}

func (ik *inkling2Resident) encodeNativeExpert(e *Encoder, kind linalg.Kind, wacc bool, wBuf, actBuf, scaleBuf, idxBuf, eidBuf, wgtBuf, uSlot, uRows, uKBlocks, dstBuf Buffer, rows int) {
	k := nativetab.MetalKernels[kind]
	acc := 0
	if wacc {
		acc = 1
	}
	tgMem := (k.SharedBytes + 15) &^ 15
	grid := ((rows + 31) / 32) * 256
	e.DispatchTG(ik.nat.fn[kind][acc], grid, 256, tgMem,
		wBuf, actBuf, ik.nat.tabs, scaleBuf, idxBuf, eidBuf, wgtBuf,
		uSlot, uRows, uRows, uKBlocks, dstBuf)
}
