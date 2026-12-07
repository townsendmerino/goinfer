package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"sort"
	"strconv"
	"strings"
)

type ggufKVEntry struct {
	Key  string
	Type uint32
	Val  any
}

func ggufPutString(buf *bytes.Buffer, s string) {
	_ = binary.Write(buf, binary.LittleEndian, uint64(len(s)))
	buf.WriteString(s)
}

func ggufPutValue(buf *bytes.Buffer, t uint32, v any) error {
	switch t {
	case 0:
		return binary.Write(buf, binary.LittleEndian, v.(uint8))
	case 1:
		return binary.Write(buf, binary.LittleEndian, v.(int8))
	case 2:
		return binary.Write(buf, binary.LittleEndian, v.(uint16))
	case 3:
		return binary.Write(buf, binary.LittleEndian, v.(int16))
	case 4:
		return binary.Write(buf, binary.LittleEndian, v.(uint32))
	case 5:
		return binary.Write(buf, binary.LittleEndian, v.(int32))
	case 6:
		return binary.Write(buf, binary.LittleEndian, v.(float32))
	case 7:
		var b uint8
		if v.(bool) {
			b = 1
		}
		return binary.Write(buf, binary.LittleEndian, b)
	case 8:
		ggufPutString(buf, v.(string))
		return nil
	case 9:
		pair := v.([2]any)
		et := pair[0].(uint32)
		items := pair[1].([]any)
		_ = binary.Write(buf, binary.LittleEndian, et)
		_ = binary.Write(buf, binary.LittleEndian, uint64(len(items)))
		for _, item := range items {
			if err := ggufPutValue(buf, et, item); err != nil {
				return err
			}
		}
		return nil
	case 10:
		return binary.Write(buf, binary.LittleEndian, v.(uint64))
	case 11:
		return binary.Write(buf, binary.LittleEndian, v.(int64))
	case 12:
		return binary.Write(buf, binary.LittleEndian, v.(float64))
	default:
		return fmt.Errorf("bad kv type %d", t)
	}
}

func ggufUintFromAny(v any) (uint64, bool) {
	switch x := v.(type) {
	case uint32:
		return uint64(x), true
	case uint64:
		return x, true
	case int32:
		return uint64(x), true
	case int64:
		return uint64(x), true
	}
	return 0, false
}

func ggufParseLayerSpec(src, spec string, total int) ([]int, map[int]int, error) {
	var layers []int
	if strings.Contains(spec, ",") {
		for _, s := range strings.Split(spec, ",") {
			v, err := strconv.Atoi(strings.TrimSpace(s))
			if err != nil {
				return nil, nil, fmt.Errorf("invalid layer %q", s)
			}
			layers = append(layers, v)
		}
	} else {
		cnt, err := strconv.Atoi(strings.TrimSpace(spec))
		if err != nil {
			return nil, nil, fmt.Errorf("invalid layer count %q", spec)
		}
		for i := 0; i < cnt; i++ {
			layers = append(layers, i)
		}
	}
	seenL := map[int]bool{}
	for _, l := range layers {
		if l < 0 || l >= total || seenL[l] {
			return nil, nil, fmt.Errorf("%s: layers %s must be distinct, in 0..%d, and fewer than %d", src, spec, total-1, total)
		}
		seenL[l] = true
	}
	if len(layers) == 0 || len(layers) >= total {
		return nil, nil, fmt.Errorf("%s: layers %s must be distinct, in 0..%d, and fewer than %d", src, spec, total-1, total)
	}
	newIdx := map[int]int{}
	for j, old := range layers {
		newIdx[old] = j
	}
	return layers, newIdx, nil
}

type ggufKeptTensor struct {
	info    ggufTensorInfo
	newName string
	blkRank int
	isBlk   bool
}

func ggufWriteSliced(fsrc *os.File, dst string, version uint32, kvs []ggufKVEntry, kept []ggufKeptTensor, data0, align int64) error {
	var hdr bytes.Buffer
	hdr.WriteString("GGUF")
	_ = binary.Write(&hdr, binary.LittleEndian, version)
	_ = binary.Write(&hdr, binary.LittleEndian, uint64(len(kept)))
	_ = binary.Write(&hdr, binary.LittleEndian, uint64(len(kvs)))
	for _, kv := range kvs {
		ggufPutString(&hdr, kv.Key)
		_ = binary.Write(&hdr, binary.LittleEndian, kv.Type)
		if err := ggufPutValue(&hdr, kv.Type, kv.Val); err != nil {
			return err
		}
	}
	var off int64
	for _, kt := range kept {
		ggufPutString(&hdr, kt.newName)
		_ = binary.Write(&hdr, binary.LittleEndian, uint32(len(kt.info.Dims)))
		for _, d := range kt.info.Dims {
			_ = binary.Write(&hdr, binary.LittleEndian, d)
		}
		_ = binary.Write(&hdr, binary.LittleEndian, kt.info.Type)
		_ = binary.Write(&hdr, binary.LittleEndian, uint64(off))
		off += ((kt.info.Bytes + align - 1) / align) * align
	}
	if pad := (align - int64(hdr.Len())%align) % align; pad > 0 {
		hdr.Write(make([]byte, pad))
	}
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	defer out.Close()
	if _, err := out.Write(hdr.Bytes()); err != nil {
		return err
	}
	for _, kt := range kept {
		if _, err := fsrc.Seek(data0+int64(kt.info.Off), io.SeekStart); err != nil {
			return err
		}
		if _, err := io.CopyN(out, fsrc, kt.info.Bytes); err != nil {
			return err
		}
		if pad := (align - kt.info.Bytes%align) % align; pad > 0 {
			if _, err := out.Write(make([]byte, pad)); err != nil {
				return err
			}
		}
	}
	return nil
}

func sliceGGUFLayers(src, dst, spec string) error {
	fsrc, err := os.Open(src)
	if err != nil {
		return err
	}
	defer fsrc.Close()
	st, err := fsrc.Stat()
	if err != nil {
		return err
	}
	magic := make([]byte, 4)
	if _, err := io.ReadFull(fsrc, magic); err != nil || string(magic) != "GGUF" {
		return fmt.Errorf("%s: not a GGUF file", src)
	}
	var version uint32
	var nTensors, nKV uint64
	if err := binary.Read(fsrc, binary.LittleEndian, &version); err != nil {
		return err
	}
	if version != 2 && version != 3 {
		return fmt.Errorf("%s: GGUF version %d, want 2 or 3", src, version)
	}
	if err := binary.Read(fsrc, binary.LittleEndian, &nTensors); err != nil {
		return err
	}
	if err := binary.Read(fsrc, binary.LittleEndian, &nKV); err != nil {
		return err
	}
	kvs := make([]ggufKVEntry, nKV)
	kvMap := map[string]ggufKVEntry{}
	for i := uint64(0); i < nKV; i++ {
		k, err := ggufReadString(fsrc)
		if err != nil {
			return err
		}
		var t uint32
		if err := binary.Read(fsrc, binary.LittleEndian, &t); err != nil {
			return err
		}
		v, err := ggufReadValue(fsrc, t)
		if err != nil {
			return err
		}
		kvs[i] = ggufKVEntry{Key: k, Type: t, Val: v}
		kvMap[k] = kvs[i]
	}
	arch, _ := kvMap["general.architecture"].Val.(string)
	totalU, ok := ggufUintFromAny(kvMap[arch+".block_count"].Val)
	if !ok {
		return fmt.Errorf("%s: missing %s.block_count", src, arch)
	}
	total := int(totalU)
	layers, newIdx, err := ggufParseLayerSpec(src, spec, total)
	if err != nil {
		return err
	}
	n := len(layers)
	align := int64(32)
	if a, ok := ggufUintFromAny(kvMap["general.alignment"].Val); ok && a > 0 {
		align = int64(a)
	}

	tensors := make([]ggufTensorInfo, nTensors)
	for i := uint64(0); i < nTensors; i++ {
		name, err := ggufReadString(fsrc)
		if err != nil {
			return err
		}
		var nd uint32
		if err := binary.Read(fsrc, binary.LittleEndian, &nd); err != nil {
			return err
		}
		dims := make([]uint64, nd)
		for j := uint32(0); j < nd; j++ {
			if err := binary.Read(fsrc, binary.LittleEndian, &dims[j]); err != nil {
				return err
			}
		}
		var typ uint32
		var off uint64
		if err := binary.Read(fsrc, binary.LittleEndian, &typ); err != nil {
			return err
		}
		if err := binary.Read(fsrc, binary.LittleEndian, &off); err != nil {
			return err
		}
		tensors[i] = ggufTensorInfo{Name: name, Dims: dims, Type: typ, Off: off}
	}
	pos, err := fsrc.Seek(0, io.SeekCurrent)
	if err != nil {
		return err
	}
	data0 := ((pos + align - 1) / align) * align
	order := make([]int, len(tensors))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(i, j int) bool { return tensors[order[i]].Off < tensors[order[j]].Off })
	for i, idx := range order {
		var end int64
		if i+1 < len(order) {
			end = int64(tensors[order[i+1]].Off)
		} else {
			end = st.Size() - data0
		}
		tensors[idx].Bytes = end - int64(tensors[idx].Off)
	}

	var cut []string
	for i := range kvs {
		if kvs[i].Key == arch+".block_count" {
			switch kvs[i].Type {
			case 4:
				kvs[i].Val = uint32(n)
			case 10:
				kvs[i].Val = uint64(n)
			case 5:
				kvs[i].Val = int32(n)
			default:
				kvs[i].Val = uint32(n)
			}
		} else if strings.HasPrefix(kvs[i].Key, arch+".") && kvs[i].Type == 9 {
			pair := kvs[i].Val.([2]any)
			items := pair[1].([]any)
			if len(items) == total {
				sliced := make([]any, n)
				for j, old := range layers {
					sliced[j] = items[old]
				}
				kvs[i].Val = [2]any{pair[0], sliced}
				cut = append(cut, kvs[i].Key)
			}
		}
	}

	var kept []ggufKeptTensor
	for _, t := range tensors {
		nn := t.Name
		kt := ggufKeptTensor{info: t, newName: nn}
		if strings.HasPrefix(t.Name, "blk.") {
			parts := strings.Split(t.Name, ".")
			if len(parts) >= 3 {
				if old, err := strconv.Atoi(parts[1]); err == nil {
					j, ok := newIdx[old]
					if !ok {
						continue
					}
					parts[1] = strconv.Itoa(j)
					kt.newName = strings.Join(parts, ".")
					kt.isBlk = true
					kt.blkRank = j
				}
			}
		}
		kept = append(kept, kt)
	}
	sort.SliceStable(kept, func(i, j int) bool {
		if kept[i].isBlk != kept[j].isBlk {
			return kept[i].isBlk
		}
		return kept[i].blkRank < kept[j].blkRank
	})

	if err := ggufWriteSliced(fsrc, dst, version, kvs, kept, data0, align); err != nil {
		return err
	}
	cutStr := "none"
	if len(cut) > 0 {
		cutStr = strings.Join(cut, ", ")
	}
	fmt.Fprintf(os.Stdout, "%s: %s, layers %v of %d (renumbered 0..%d), %d of %d tensors; per-layer arrays cut: %s\n",
		dst, arch, layers, total, n-1, len(kept), len(tensors), cutStr)
	return nil
}

func runSliceGGUFLayers(args []string) int {
	if len(args) != 3 {
		fmt.Fprintln(os.Stderr, "usage: repotool slice-gguf-layers <src.gguf> <dst.gguf> <N | i,j,k...>")
		return 2
	}
	if err := sliceGGUFLayers(args[0], args[1], args[2]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}
