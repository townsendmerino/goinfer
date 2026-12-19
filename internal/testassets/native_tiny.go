package testassets

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strings"
)

// NativeTinyKinds is the GGML type each physical layer of WriteNativeTinyInkling2GGUF's fixture stores its gate‖up experts in, by
// layer: Q2_0, MXFP4 and NVFP4, the native kinds whose block fits the fixture's 64-wide rows.
var NativeTinyKinds = []struct {
	Type              uint32
	BlockElems, Bytes int
}{{42, 64, 18}, {39, 32, 17}, {40, 64, 36}}

// WriteNativeTinyInkling2GGUF writes, to dst, the tiny Inkling 2 fixture (src: decoder/testdata/inkling2-loop-tiny's .gguf) with
// every layer's ffn_gate_up_exps re-encoded as random blocks of a native GGUF kind (NativeTinyKinds, by layer) and, on even
// layers, a per-expert weight scale; ffn_down_exps stays F32, its 16-wide rows fitting no native block. The bytes are fixed by a
// seed, so every test that writes it loads the same weights. Written, not committed: random weights are no family's fixture.
func WriteNativeTinyInkling2GGUF(src, dst string) error {
	layer := 0
	return writeNativeGGUF(src, dst, nil, func(name string, _ []uint64) (kind int, scaled bool) {
		if !strings.HasSuffix(name, ".ffn_gate_up_exps.weight") {
			return -1, false
		}
		layer++
		return (layer - 1) % len(NativeTinyKinds), (layer-1)%2 == 0
	})
}

// WriteAllNativeTinyInkling2GGUF is WriteNativeTinyInkling2GGUF with experts 64 wide instead of 16, so their down rows fit a
// native block too and both stacks of every layer are native.
func WriteAllNativeTinyInkling2GGUF(src, dst string) error {
	const inter = 64
	n := 0
	kv := map[string]uint32{"inkling2_loop.feed_forward_length": inter, "inkling2_loop.expert_feed_forward_length": inter}
	return writeNativeGGUF(src, dst, kv, func(name string, dims []uint64) (kind int, scaled bool) {
		switch {
		case strings.HasSuffix(name, ".ffn_gate_up_exps.weight"):
			dims[1] = 2 * inter
		case strings.HasSuffix(name, ".ffn_down_exps.weight"):
			dims[0] = inter
		default:
			return -1, false
		}
		n++
		return n % len(NativeTinyKinds), n%2 == 0
	})
}

// WriteNativeTinyMoEGGUF writes, to dst, the all-F32 MoE fixture src with every routed-expert weight stack re-encoded as random
// blocks of a NativeTinyKinds kind its row width fits, the gate stacks with a per-expert weight scale.
func WriteNativeTinyMoEGGUF(src, dst string) error {
	n := 0
	return writeNativeGGUF(src, dst, nil, func(name string, dims []uint64) (kind int, scaled bool) {
		if !strings.HasSuffix(name, "_exps.weight") {
			return -1, false
		}
		n++
		kind = n % len(NativeTinyKinds)
		for dims[0]%uint64(NativeTinyKinds[kind].BlockElems) != 0 {
			kind = (kind + 1) % len(NativeTinyKinds)
		}
		return kind, strings.HasSuffix(name, ".ffn_gate_exps.weight")
	})
}

// writeNativeGGUF rewrites the all-F32 GGUF src to dst. pick names the NativeTinyKinds index a tensor is re-encoded in, or -1 to
// copy it, and whether it gets a per-expert weight scale; it may change the dims of a tensor it re-encodes. kv replaces the values
// of uint32 metadata keys, every one of which src must hold.
func writeNativeGGUF(src, dst string, kv map[string]uint32, pick func(name string, dims []uint64) (kind int, scaled bool)) error {
	raw, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	le := binary.LittleEndian
	p := 0
	u32 := func() uint32 { v := le.Uint32(raw[p:]); p += 4; return v }
	u64 := func() uint64 { v := le.Uint64(raw[p:]); p += 8; return v }
	str := func() string { n := int(u64()); s := string(raw[p : p+n]); p += n; return s }
	size := map[uint32]int{0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
	var skip func(typ uint32)
	skip = func(typ uint32) {
		switch typ {
		case 8: // string
			str()
		case 9: // array
			et, n := u32(), u64()
			for range n {
				skip(et)
			}
		default:
			p += size[typ]
		}
	}
	if u32() != 0x46554747 || u32() != 3 {
		return fmt.Errorf("not a GGUF v3 file")
	}
	nT, nKV := u64(), u64()
	kvStart := p
	set := 0
	for range nKV {
		key := str()
		if key == "general.alignment" {
			return fmt.Errorf("the fixture sets general.alignment; the rewrite assumes 32")
		}
		typ := u32()
		if v, ok := kv[key]; ok && typ == 4 {
			le.PutUint32(raw[p:], v)
			set++
		}
		skip(typ)
	}
	if set != len(kv) {
		return fmt.Errorf("%s holds %d of the %d metadata keys to replace", src, set, len(kv))
	}
	kvBytes := raw[kvStart:p]
	type tensor struct {
		name string
		dims []uint64
		typ  uint32
		data []byte
	}
	ts := make([]tensor, nT)
	offs := make([]uint64, nT)
	for i := range ts {
		ts[i].name = str()
		ts[i].dims = make([]uint64, u32())
		for d := range ts[i].dims {
			ts[i].dims[d] = u64()
		}
		ts[i].typ, offs[i] = u32(), u64()
		if ts[i].typ != 0 {
			return fmt.Errorf("%q is type %d; the rewrite reads F32 tensors only", ts[i].name, ts[i].typ)
		}
	}
	data := (p + 31) &^ 31
	for i := range ts {
		n := 4
		for _, d := range ts[i].dims {
			n *= int(d)
		}
		ts[i].data = raw[data+int(offs[i]) : data+int(offs[i])+n]
	}

	r := rand.New(rand.NewPCG(3, 9))
	var out []tensor
	rewritten := 0
	for _, tn := range ts {
		kind, scaled := pick(tn.name, tn.dims)
		if kind < 0 {
			out = append(out, tn)
			continue
		}
		k := NativeTinyKinds[kind]
		n := 1
		for _, d := range tn.dims {
			n *= int(d)
		}
		blk := make([]byte, n/k.BlockElems*k.Bytes)
		for i := range blk {
			blk[i] = byte(r.Uint32())
		}
		for b := 0; b < len(blk); b += k.Bytes {
			switch k.Type {
			case 39:
				blk[b] = byte(120 + r.IntN(8))
			case 40:
				for s := range 4 {
					blk[b+s] = byte(0x30 + r.IntN(16))
				}
			default:
				le.PutUint16(blk[b:], []uint16{0x2400, 0x2800, 0x2C00}[r.IntN(3)])
			}
		}
		out = append(out, tensor{tn.name, tn.dims, k.Type, blk})
		if scaled {
			nExp := int(tn.dims[2])
			sb := make([]byte, 4*nExp)
			for e := range nExp {
				le.PutUint32(sb[4*e:], math.Float32bits(0.5+0.25*float32(e)))
			}
			out = append(out, tensor{strings.TrimSuffix(tn.name, ".weight") + ".scale", []uint64{uint64(nExp)}, 0, sb})
		}
		rewritten++
	}
	if rewritten == 0 {
		return fmt.Errorf("no expert tensor to re-encode in %s", src)
	}

	var hdr, body bytes.Buffer
	w32 := func(v uint32) { _ = binary.Write(&hdr, le, v) }
	w64 := func(v uint64) { _ = binary.Write(&hdr, le, v) }
	w32(0x46554747)
	w32(3)
	w64(uint64(len(out)))
	w64(nKV)
	hdr.Write(kvBytes)
	for _, t := range out {
		for body.Len()%32 != 0 {
			body.WriteByte(0)
		}
		w64(uint64(len(t.name)))
		hdr.WriteString(t.name)
		w32(uint32(len(t.dims)))
		for _, d := range t.dims {
			w64(d)
		}
		w32(t.typ)
		w64(uint64(body.Len()))
		body.Write(t.data)
	}
	for hdr.Len()%32 != 0 {
		hdr.WriteByte(0)
	}
	return os.WriteFile(dst, append(hdr.Bytes(), body.Bytes()...), 0o644)
}
