// Package nativetab builds the lookup-table blobs that CUDA and Metal native low-bit kernels read (matching NTAB_*
// offsets in native_moe.cu and NativeMoEMSL) and names each native kind's kernel geometry. The tables are read back
// through aikit's public dequantization (linalg.WrapGGML + Row) on blocks crafted so that one value is exactly one
// table entry: aikit holds ggml's tables, and this package copies none.
package nativetab

import (
	"cmp"
	"encoding/binary"
	"errors"
	"fmt"
	"math"

	"github.com/townsendmerino/aikit/v2/linalg"
)

// The CUDA blob's offsets and size, equal to native_moe.cu's NTAB_* (TestNativeMoE_stageKCorrectness reads every table through them).
const (
	IQ2S, IQ2XXS, IQ2XS, IQ1S = 0, 8192, 10240, 14336
	KSigns, E2M1, UE4M3, E8M0 = 30720, 30848, 30912, 31936
	Q20, Bytes                = 32960, 32976
)

// Metal-only table offsets appended after Bytes (each 16-byte aligned for uint4 threadgroup staging).
const (
	IQ3XXS     = Bytes         // 256 four-element int8 grid rows
	IQ3S       = IQ3XXS + 1024 // 512 four-element int8 grid rows
	IQ4NL      = IQ3S + 2048   // 16 float32 levels shared by IQ4_NL and IQ4_XS
	MetalBytes = IQ4NL + 64
)

// Kernel is one native kind's kernels: Stem names gemv_<Stem>_moe and gemv_<Stem>_moe_wacc; SharedBytes is its tables' share of
// the dynamic shared memory, and SharedAct says it also stages the activation there (4·K bytes more); BlockElems is the ggml block.
// Table is the region the kind reads most (offset, bytes, one entry's bytes), which a test shifts to prove the gate sees it.
type Kernel struct {
	Stem        string
	SharedBytes int
	SharedAct   bool
	BlockElems  int
	Table       [3]int
}

// Kernels is every native kind CUDA's compiled native_moe kernels take.
var Kernels = map[linalg.Kind]Kernel{
	linalg.KindIQ2S:   {"iq2s", 8192, true, 256, [3]int{IQ2S, 8192, 8}},
	linalg.KindIQ2XXS: {"iq2xxs", 2176, true, 256, [3]int{IQ2XXS, 2048, 8}},
	linalg.KindIQ2XS:  {"iq2xs", 4224, true, 256, [3]int{IQ2XS, 4096, 8}},
	linalg.KindIQ1S:   {"iq1s", 16384, true, 256, [3]int{IQ1S, 16384, 8}},
	linalg.KindNVFP4:  {"nvfp4", 1088, false, 64, [3]int{E2M1, 64, 4}},
	linalg.KindMXFP4:  {"mxfp4", 1088, false, 32, [3]int{E8M0, 1024, 4}},
	linalg.KindQ2_0:   {"q2_0", 16, false, 64, [3]int{Q20, 16, 4}},
}

// MetalKernels is every native kind Metal's NativeMoEMSL kernels take: the seven in Kernels plus the five GSQ-RCO
// low-bit kinds (IQ1_M, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS).
var MetalKernels = map[linalg.Kind]Kernel{
	linalg.KindIQ2S:   Kernels[linalg.KindIQ2S],
	linalg.KindIQ2XXS: Kernels[linalg.KindIQ2XXS],
	linalg.KindIQ2XS:  Kernels[linalg.KindIQ2XS],
	linalg.KindIQ1S:   Kernels[linalg.KindIQ1S],
	linalg.KindNVFP4:  Kernels[linalg.KindNVFP4],
	linalg.KindMXFP4:  Kernels[linalg.KindMXFP4],
	linalg.KindQ2_0:   Kernels[linalg.KindQ2_0],
	linalg.KindIQ1M:   {"iq1m", 16384, true, 256, [3]int{IQ1S, 16384, 8}},
	linalg.KindIQ3XXS: {"iq3xxs", 1152, true, 256, [3]int{IQ3XXS, 1024, 4}},
	linalg.KindIQ3S:   {"iq3s", 2048, true, 256, [3]int{IQ3S, 2048, 4}},
	linalg.KindIQ4NL:  {"iq4nl", 64, false, 32, [3]int{IQ4NL, 64, 4}},
	linalg.KindIQ4XS:  {"iq4xs", 64, false, 256, [3]int{IQ4NL, 64, 4}},
}

// SharedMem is the dynamic shared memory a launch of k over K columns needs.
func (k Kernel) SharedMem(K int) int {
	if k.SharedAct {
		return k.SharedBytes + 4*K
	}
	return k.SharedBytes
}

// Blob is the CUDA lookup-table blob, Bytes long.
func Blob() ([]byte, error) {
	blob := make([]byte, Bytes)
	if err := fillBaseBlob(blob); err != nil {
		return nil, err
	}
	return blob, nil
}

// MetalBlob is the Metal lookup-table blob, MetalBytes long. Its first Bytes bytes equal Blob; the tail holds the
// IQ3_XXS, IQ3_S, and IQ4_NL/IQ4_XS tables.
func MetalBlob() ([]byte, error) {
	blob := make([]byte, MetalBytes)
	if err := fillBaseBlob(blob); err != nil {
		return nil, err
	}
	if err := fillMetalTail(blob); err != nil {
		return nil, err
	}
	return blob, nil
}

func fillBaseBlob(blob []byte) error {
	var err error
	row := func(kind linalg.Kind, raw []byte, cols int) []float32 {
		dst := make([]float32, cols)
		w, e := linalg.WrapGGML(kind, raw, 1, cols, 1)
		if e != nil {
			err = cmp.Or(err, e)
			return dst
		}
		w.Row(0, dst)
		return dst
	}
	putF := func(off int, v float32) { binary.LittleEndian.PutUint32(blob[off:], math.Float32bits(v)) }
	// grid writes n grid rows read as vals (value i is entry i, plus off) into blob at at, checking they are integers.
	grid := func(name string, at int, vals []float32, off float32, n int) {
		for i := range n * 8 {
			v := vals[i] - off
			if v != float32(int8(v)) {
				err = cmp.Or(err, fmt.Errorf("%s grid value %d reads %v, not an int8", name, i, vals[i]))
			}
			blob[at+i] = byte(int8(v))
		}
	}
	const f16one, f16eight = 0x3C00, 0x4800
	// IQ2_S: d = 8, scales 0 give db = 8·0.5·0.25 = 1; no sign bits.
	raw := make([]byte, 32*82)
	for b := range 32 {
		blk := raw[b*82 : (b+1)*82]
		binary.LittleEndian.PutUint16(blk, f16eight)
		for k := range 32 {
			idx := b*32 + k
			blk[2+k] = byte(idx)
			blk[66+k/4] |= byte((idx>>8)&3) << (2 * (k % 4))
		}
	}
	grid("IQ2_S", IQ2S, row("iq2_s", raw, 32*256), 0, 1024)
	// IQ2_XXS: four grid bytes per sub-block, the u32 after them 0 (sign index 0, scale 0): db = 1.
	raw = make([]byte, 8*66)
	for b := range 8 {
		blk := raw[b*66 : (b+1)*66]
		binary.LittleEndian.PutUint16(blk, f16eight)
		for ib := range 8 {
			for l := range 4 {
				blk[2+8*ib+l] = byte(b*32 + ib*4 + l)
			}
		}
	}
	grid("IQ2_XXS", IQ2XXS, row("iq2_xxs", raw, 8*256), 0, 256)
	// IQ2_XS: a u16 per group holding the grid index, sign index 0; scales 0.
	raw = make([]byte, 16*74)
	for b := range 16 {
		blk := raw[b*74 : (b+1)*74]
		binary.LittleEndian.PutUint16(blk, f16eight)
		for k := range 32 {
			binary.LittleEndian.PutUint16(blk[2+2*k:], uint16(b*32+k))
		}
	}
	grid("IQ2_XS", IQ2XS, row("iq2_xs", raw, 16*256), 0, 512)
	// IQ1_S: d = 1, scale 0 (dl = 1), delta +0.125: each value is grid + 0.125.
	raw = make([]byte, 64*50)
	for b := range 64 {
		blk := raw[b*50 : (b+1)*50]
		binary.LittleEndian.PutUint16(blk, f16one)
		for ib := range 8 {
			var qh uint16
			for l := range 4 {
				idx := b*32 + ib*4 + l
				blk[2+4*ib+l] = byte(idx)
				qh |= uint16((idx>>8)&7) << (3 * l)
			}
			binary.LittleEndian.PutUint16(blk[34+2*ib:], qh)
		}
	}
	grid("IQ1_S", IQ1S, row("iq1_s", raw, 64*256), 0.125, 2048)
	// ksigns: IQ2_XXS groups on a grid row with no zero entry, sign index s on group s.
	g0 := -1
	for r := range 256 {
		nz := true
		for e := range 8 {
			nz = nz && blob[IQ2XXS+8*r+e] != 0
		}
		if nz {
			g0 = r
			break
		}
	}
	if g0 < 0 {
		return errors.New("no IQ2_XXS grid row without a zero")
	}
	raw = make([]byte, 4*66)
	for b := range 4 {
		blk := raw[b*66 : (b+1)*66]
		binary.LittleEndian.PutUint16(blk, f16eight)
		for ib := range 8 {
			var aux uint32
			for l := range 4 {
				blk[2+8*ib+l] = byte(g0)
				aux |= uint32(b*32+ib*4+l) << (7 * l)
			}
			binary.LittleEndian.PutUint32(blk[2+8*ib+4:], aux)
		}
	}
	vals := row("iq2_xxs", raw, 4*256)
	for s := range 128 {
		var sb byte
		for e := range 8 {
			if math.Signbit(float64(vals[8*s+e])) {
				sb |= 1 << e
			}
		}
		blob[KSigns+s] = sb
	}
	// NVFP4 scales: nibble 1 is e2m1 1.0 doubled to 1, so each value is its sub-block's scale.
	raw = make([]byte, 64*36)
	for b := range 64 {
		blk := raw[b*36 : (b+1)*36]
		for s := range 4 {
			blk[s] = byte(4*b + s)
		}
		for j := 4; j < 36; j++ {
			blk[j] = 0x11
		}
	}
	vals = row("nvfp4", raw, 64*64)
	var ue4m3 [256]float32
	for x := range 256 {
		ue4m3[x] = vals[(x/4)*64+(x%4)*16]
		putF(UE4M3+4*x, ue4m3[x])
	}
	// e2m1: under a power-of-two scale, element j of a sub-block is nibble j (low) and j+8 (high).
	x0 := -1
	for x, v := range ue4m3 {
		if m, e := math.Frexp(float64(v)); v > 0 && m == 0.5 && e > -20 {
			x0 = x
			break
		}
	}
	if x0 < 0 {
		return errors.New("no power-of-two ue4m3 scale")
	}
	blk := make([]byte, 36)
	for s := range 4 {
		blk[s] = byte(x0)
	}
	for j := range 8 {
		blk[4+j] = byte(j) | byte(j+8)<<4
	}
	vals = row("nvfp4", blk, 64)
	for q := range 16 {
		v := vals[q] / ue4m3[x0]
		if v != float32(int(v)) {
			err = cmp.Or(err, fmt.Errorf("e2m1 value %d reads %v, not an integer", q, v))
		}
		putF(E2M1+4*q, v)
	}
	// MXFP4 scales: nibble 1 again, one block per scale byte.
	raw = make([]byte, 256*17)
	for x := range 256 {
		raw[x*17] = byte(x)
		for j := 1; j < 17; j++ {
			raw[x*17+j] = 0x11
		}
	}
	vals = row("mxfp4", raw, 256*32)
	for x := range 256 {
		putF(E8M0+4*x, vals[x*32])
	}
	// Q2_0 levels: d = 1, codes 0..3 in the first byte.
	blk = make([]byte, 18)
	binary.LittleEndian.PutUint16(blk, f16one)
	blk[2] = 0b11100100
	vals = row("q2_0", blk, 64)
	for c := range 4 {
		putF(Q20+4*c, vals[c])
	}
	return err
}

func fillMetalTail(blob []byte) error {
	var err error
	row := func(kind linalg.Kind, raw []byte, cols int) []float32 {
		dst := make([]float32, cols)
		w, e := linalg.WrapGGML(kind, raw, 1, cols, 1)
		if e != nil {
			err = cmp.Or(err, e)
			return dst
		}
		w.Row(0, dst)
		return dst
	}
	putF := func(off int, v float32) { binary.LittleEndian.PutUint32(blob[off:], math.Float32bits(v)) }
	grid4 := func(name string, at int, vals []float32, n int) {
		for i := range n * 4 {
			v := vals[i]
			if v != float32(int8(v)) {
				err = cmp.Or(err, fmt.Errorf("%s grid value %d reads %v, not an int8", name, i, v))
			}
			blob[at+i] = byte(int8(v))
		}
	}
	const f16one, f16four = 0x3C00, 0x4400
	// IQ3_XXS: d = 4, aux 0 (sign index 0, scale 0) gives db = 4·0.5·0.5 = 1; 64 4-wide indices per block.
	raw := make([]byte, 4*98)
	for b := range 4 {
		blk := raw[b*98 : (b+1)*98]
		binary.LittleEndian.PutUint16(blk, f16four)
		for k := range 64 {
			blk[2+k] = byte(b*64 + k)
		}
	}
	grid4("IQ3_XXS", IQ3XXS, row(linalg.KindIQ3XXS, raw, 4*256), 256)
	// IQ3_S: d = 1, scales 0 (db = 1), signs 0; 64 4-wide indices per block with high bit in qh[8].
	raw = make([]byte, 8*110)
	for b := range 8 {
		blk := raw[b*110 : (b+1)*110]
		binary.LittleEndian.PutUint16(blk, f16one)
		for k := range 64 {
			idx := b*64 + k
			blk[2+k] = byte(idx)
			blk[66+k/8] |= byte((idx>>8)&1) << (k % 8)
		}
	}
	grid4("IQ3_S", IQ3S, row(linalg.KindIQ3S, raw, 8*256), 512)
	// IQ4_NL: d = 1, low nibbles 0..15 hold the 16 non-linear codebook values shared with IQ4_XS.
	blk := make([]byte, 18)
	binary.LittleEndian.PutUint16(blk, f16one)
	for j := range 16 {
		blk[2+j] = byte(j)
	}
	vals := row(linalg.KindIQ4NL, blk, 32)
	for j := range 16 {
		v := vals[j]
		if v != float32(int8(v)) {
			err = cmp.Or(err, fmt.Errorf("IQ4_NL value %d reads %v, not an int8", j, v))
		}
		putF(IQ4NL+4*j, v)
	}
	return err
}
