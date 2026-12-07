package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
)

type stTensorMeta struct {
	DType       string   `json:"dtype"`
	Shape       []int    `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

func stReadHeader(path string) (map[string]stTensorMeta, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 0, err
	}
	defer f.Close()
	var n uint64
	if err := binary.Read(f, binary.LittleEndian, &n); err != nil {
		return nil, 0, err
	}
	hb := make([]byte, n)
	if _, err := io.ReadFull(f, hb); err != nil {
		return nil, 0, err
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(hb, &raw); err != nil {
		return nil, 0, err
	}
	out := make(map[string]stTensorMeta, len(raw))
	for k, v := range raw {
		if k == "__metadata__" {
			continue
		}
		var m stTensorMeta
		if err := json.Unmarshal(v, &m); err != nil {
			return nil, 0, fmt.Errorf("tensor %q: %w", k, err)
		}
		out[k] = m
	}
	return out, 8 + int64(n), nil
}

type stSliceEntry struct {
	Name   string
	DType  string
	Shape  []int
	Src    string
	AbsOff int64
	Len    int64
}

func stWriteSafetensors(outPath string, metadata map[string]string, entries []stSliceEntry) (int64, error) {
	header := map[string]any{}
	if len(metadata) > 0 {
		header["__metadata__"] = metadata
	}
	var off int64
	for _, e := range entries {
		header[e.Name] = map[string]any{
			"dtype":        e.DType,
			"shape":        e.Shape,
			"data_offsets": [2]int64{off, off + e.Len},
		}
		off += e.Len
	}
	hb, err := json.Marshal(header)
	if err != nil {
		return 0, err
	}
	if rem := len(hb) % 8; rem != 0 {
		for i := 0; i < 8-rem; i++ {
			hb = append(hb, ' ')
		}
	}
	tmp := outPath + ".tmp"
	w, err := os.Create(tmp)
	if err != nil {
		return 0, err
	}
	ok := false
	defer func() {
		_ = w.Close()
		if !ok {
			_ = os.Remove(tmp)
		}
	}()
	if err := binary.Write(w, binary.LittleEndian, uint64(len(hb))); err != nil {
		return 0, err
	}
	if _, err := w.Write(hb); err != nil {
		return 0, err
	}
	handles := map[string]*os.File{}
	defer func() {
		for _, f := range handles {
			_ = f.Close()
		}
	}()
	for _, e := range entries {
		f, exists := handles[e.Src]
		if !exists {
			f, err = os.Open(e.Src)
			if err != nil {
				return 0, err
			}
			handles[e.Src] = f
		}
		if _, err := f.Seek(e.AbsOff, io.SeekStart); err != nil {
			return 0, err
		}
		if _, err := io.CopyN(w, f, e.Len); err != nil {
			return 0, fmt.Errorf("short read in %s for %s: %w", e.Src, e.Name, err)
		}
	}
	if err := w.Close(); err != nil {
		return 0, err
	}
	if err := os.Rename(tmp, outPath); err != nil {
		return 0, err
	}
	ok = true
	return off, nil
}

func stCopyFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()
	out, err := os.Create(dst)
	if err != nil {
		return err
	}
	defer out.Close()
	_, err = io.Copy(out, in)
	return err
}

func shardCheckpoint(src, out string, n int) error {
	weights := filepath.Join(src, "model.safetensors")
	if _, err := os.Stat(weights); err != nil {
		return fmt.Errorf("[shard] missing %s", weights)
	}
	hdr, base, err := stReadHeader(weights)
	if err != nil {
		return err
	}
	names := make([]string, 0, len(hdr))
	for k := range hdr {
		names = append(names, k)
	}
	sort.Strings(names)
	groups := make([][]stSliceEntry, n)
	for i, name := range names {
		m := hdr[name]
		groups[i%n] = append(groups[i%n], stSliceEntry{
			Name:   name,
			DType:  m.DType,
			Shape:  m.Shape,
			Src:    weights,
			AbsOff: base + m.DataOffsets[0],
			Len:    m.DataOffsets[1] - m.DataOffsets[0],
		})
	}
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	weightMap := map[string]string{}
	var total int64
	for i, g := range groups {
		fn := fmt.Sprintf("model-%05d-of-%05d.safetensors", i+1, n)
		shardPath := filepath.Join(out, fn)
		if _, err := stWriteSafetensors(shardPath, nil, g); err != nil {
			return err
		}
		for _, e := range g {
			weightMap[e.Name] = fn
		}
		if st, err := os.Stat(shardPath); err == nil {
			total += st.Size()
		}
	}
	idx := map[string]any{
		"metadata":   map[string]any{"total_size": total},
		"weight_map": weightMap,
	}
	b, err := json.MarshalIndent(idx, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(out, "model.safetensors.index.json"), append(b, '\n'), 0o644); err != nil {
		return err
	}
	for _, name := range []string{"config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
		"special_tokens_map.json", "generation_config.json", "added_tokens.json"} {
		p := filepath.Join(src, name)
		if _, err := os.Stat(p); err == nil {
			if err := stCopyFile(p, filepath.Join(out, name)); err != nil {
				return err
			}
		}
	}
	fmt.Fprintf(os.Stderr, "[shard] wrote %d shards + index to %s (%.0f MB), %d tensors\n",
		n, out, float64(total)/1e6, len(weightMap))
	return nil
}

func runShardCheckpoint(args []string) int {
	src := "testdata/gemma-3-270m"
	out := "testdata/gemma-3-270m-sharded"
	n := 3
	if len(args) > 0 {
		src = args[0]
	}
	if len(args) > 1 {
		out = args[1]
	}
	if len(args) > 2 {
		v, err := strconv.Atoi(args[2])
		if err != nil || v <= 0 {
			fmt.Fprintf(os.Stderr, "[shard] invalid shard count %q\n", args[2])
			return 2
		}
		n = v
	}
	if err := shardCheckpoint(src, out, n); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}
