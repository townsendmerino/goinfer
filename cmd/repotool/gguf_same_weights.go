package main

import (
	"crypto/md5"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"sort"
)

type ggufTensorInfo struct {
	Name  string
	Dims  []uint64
	Type  uint32
	Off   uint64
	Bytes int64
}

type ggufParsed struct {
	Version uint32
	Align   uint64
	DataOff int64
	Tensors []ggufTensorInfo
}

func ggufReadString(r io.Reader) (string, error) {
	var n uint64
	if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
		return "", err
	}
	if n > 64<<20 {
		return "", fmt.Errorf("string length %d too large", n)
	}
	buf := make([]byte, n)
	if _, err := io.ReadFull(r, buf); err != nil {
		return "", err
	}
	return string(buf), nil
}

func ggufReadValue(r io.Reader, t uint32) (any, error) {
	switch t {
	case 0:
		var v uint8
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 1:
		var v int8
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 2:
		var v uint16
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 3:
		var v int16
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 4:
		var v uint32
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 5:
		var v int32
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 6:
		var v float32
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 7:
		var v uint8
		err := binary.Read(r, binary.LittleEndian, &v)
		return v != 0, err
	case 8:
		return ggufReadString(r)
	case 9:
		var et uint32
		var n uint64
		if err := binary.Read(r, binary.LittleEndian, &et); err != nil {
			return nil, err
		}
		if err := binary.Read(r, binary.LittleEndian, &n); err != nil {
			return nil, err
		}
		items := make([]any, n)
		for i := uint64(0); i < n; i++ {
			v, err := ggufReadValue(r, et)
			if err != nil {
				return nil, err
			}
			items[i] = v
		}
		return [2]any{et, items}, nil
	case 10:
		var v uint64
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 11:
		var v int64
		return v, binary.Read(r, binary.LittleEndian, &v)
	case 12:
		var v float64
		return v, binary.Read(r, binary.LittleEndian, &v)
	default:
		return nil, fmt.Errorf("bad kv type %d", t)
	}
}

func ggufParseFile(path string) (*ggufParsed, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return nil, 0, err
	}
	magic := make([]byte, 4)
	if _, err := io.ReadFull(f, magic); err != nil || string(magic) != "GGUF" {
		return nil, 0, fmt.Errorf("%s: not a GGUF", path)
	}
	var ver uint32
	var ntens, nkv uint64
	if err := binary.Read(f, binary.LittleEndian, &ver); err != nil {
		return nil, 0, err
	}
	if err := binary.Read(f, binary.LittleEndian, &ntens); err != nil {
		return nil, 0, err
	}
	if err := binary.Read(f, binary.LittleEndian, &nkv); err != nil {
		return nil, 0, err
	}
	var align uint64 = 32
	for i := uint64(0); i < nkv; i++ {
		k, err := ggufReadString(f)
		if err != nil {
			return nil, 0, err
		}
		var t uint32
		if err := binary.Read(f, binary.LittleEndian, &t); err != nil {
			return nil, 0, err
		}
		v, err := ggufReadValue(f, t)
		if err != nil {
			return nil, 0, err
		}
		if k == "general.alignment" {
			switch a := v.(type) {
			case uint32:
				align = uint64(a)
			case uint64:
				align = a
			}
		}
	}
	tensors := make([]ggufTensorInfo, ntens)
	for i := uint64(0); i < ntens; i++ {
		name, err := ggufReadString(f)
		if err != nil {
			return nil, 0, err
		}
		var nd uint32
		if err := binary.Read(f, binary.LittleEndian, &nd); err != nil {
			return nil, 0, err
		}
		dims := make([]uint64, nd)
		for j := uint32(0); j < nd; j++ {
			if err := binary.Read(f, binary.LittleEndian, &dims[j]); err != nil {
				return nil, 0, err
			}
		}
		var ttype uint32
		var off uint64
		if err := binary.Read(f, binary.LittleEndian, &ttype); err != nil {
			return nil, 0, err
		}
		if err := binary.Read(f, binary.LittleEndian, &off); err != nil {
			return nil, 0, err
		}
		tensors[i] = ggufTensorInfo{Name: name, Dims: dims, Type: ttype, Off: off}
	}
	pos, err := f.Seek(0, io.SeekCurrent)
	if err != nil {
		return nil, 0, err
	}
	a := int64(align)
	if a <= 0 {
		a = 32
	}
	dataOff := ((pos + a - 1) / a) * a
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
			end = st.Size() - dataOff
		}
		tensors[idx].Bytes = end - int64(tensors[idx].Off)
	}
	return &ggufParsed{Version: ver, Align: align, DataOff: dataOff, Tensors: tensors}, st.Size(), nil
}

type ggufTensorHash struct {
	MD5   string
	Bytes int64
	Dims  []uint64
	Type  uint32
}

func ggufPerTensorMD5(path string) (map[string]ggufTensorHash, error) {
	parsed, _, err := ggufParseFile(path)
	if err != nil {
		return nil, err
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	res := make(map[string]ggufTensorHash, len(parsed.Tensors))
	for _, t := range parsed.Tensors {
		if _, err := f.Seek(parsed.DataOff+int64(t.Off), io.SeekStart); err != nil {
			return nil, err
		}
		h := md5.New()
		if _, err := io.CopyN(h, f, t.Bytes); err != nil {
			return nil, err
		}
		res[t.Name] = ggufTensorHash{
			MD5:   hex.EncodeToString(h.Sum(nil)),
			Bytes: t.Bytes,
			Dims:  t.Dims,
			Type:  t.Type,
		}
	}
	return res, nil
}

func runGGUFSameWeights(args []string) int {
	if len(args) != 2 {
		fmt.Fprintln(os.Stderr, "usage: repotool gguf-same-weights <A.gguf> <B.gguf>")
		return 2
	}
	A, err := ggufPerTensorMD5(args[0])
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	B, err := ggufPerTensorMD5(args[1])
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	fmt.Fprintf(os.Stdout, "tensors A=%d B=%d\n", len(A), len(B))
	var names []string
	for n := range A {
		if _, ok := B[n]; ok {
			names = append(names, n)
		}
	}
	sort.Strings(names)
	same := 0
	var diff, sizeMismatch []string
	for _, n := range names {
		if A[n].MD5 == B[n].MD5 {
			same++
		} else {
			diff = append(diff, n)
		}
		if A[n].Bytes != B[n].Bytes {
			sizeMismatch = append(sizeMismatch, n)
		}
	}
	fmt.Fprintf(os.Stdout, "identical tensors : %d/%d\n", same, len(names))
	fmt.Fprintf(os.Stdout, "differing tensors : %d\n", len(diff))
	fmt.Fprintf(os.Stdout, "size mismatches   : %d\n", len(sizeMismatch))
	for i, n := range diff {
		if i >= 6 {
			break
		}
		fmt.Fprintf(os.Stdout, "  DIFF %s: A(md5=%s bytes=%d) B(md5=%s bytes=%d) dims=%v type=%d\n",
			n, A[n].MD5[:12], A[n].Bytes, B[n].MD5[:12], B[n].Bytes, A[n].Dims, A[n].Type)
	}
	verdict := "SAME WEIGHTS (repacked container)"
	if len(diff) > 0 {
		verdict = "WEIGHTS DIFFER"
	}
	fmt.Fprintf(os.Stdout, "\nVERDICT: %s\n", verdict)
	return 0
}
