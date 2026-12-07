package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
)

var sclLayerRe = regexp.MustCompile(`^model\.layers\.(\d+)\.`)

var sclCopyFiles = []string{
	"tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
	"generation_config.json", "special_tokens_map.json", "tokenizer.model",
}

func sliceCheckpointLayers(src, dst string, n int) error {
	cfgBytes, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		return err
	}
	var cfg map[string]any
	if err := json.Unmarshal(cfgBytes, &cfg); err != nil {
		return err
	}
	totalF, ok := vrNum(cfg["num_hidden_layers"])
	if !ok {
		return fmt.Errorf("config.json missing num_hidden_layers")
	}
	total := int(totalF)
	if n <= 0 || n >= total {
		return fmt.Errorf("layer count N must be in 1..%d (the checkpoint has %d layers)", total-1, total)
	}

	var files []string
	idxPath := filepath.Join(src, "model.safetensors.index.json")
	if b, err := os.ReadFile(idxPath); err == nil {
		var idx struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(b, &idx); err != nil {
			return err
		}
		seen := map[string]bool{}
		for _, fn := range idx.WeightMap {
			if !seen[fn] {
				seen[fn] = true
				files = append(files, fn)
			}
		}
		sort.Strings(files)
	} else {
		files = []string{"model.safetensors"}
	}

	var keep []stSliceEntry
	for _, fn := range files {
		full := filepath.Join(src, fn)
		hdr, base, err := stReadHeader(full)
		if err != nil {
			return err
		}
		for name, m := range hdr {
			if sub := sclLayerRe.FindStringSubmatch(name); sub != nil {
				idx, _ := strconv.Atoi(sub[1])
				if idx >= n {
					continue
				}
			}
			keep = append(keep, stSliceEntry{
				Name:   name,
				DType:  m.DType,
				Shape:  m.Shape,
				Src:    full,
				AbsOff: base + m.DataOffsets[0],
				Len:    m.DataOffsets[1] - m.DataOffsets[0],
			})
		}
	}
	sort.Slice(keep, func(i, j int) bool { return keep[i].Name < keep[j].Name })

	if err := os.MkdirAll(dst, 0o755); err != nil {
		return err
	}
	outPath := filepath.Join(dst, "model.safetensors")
	meta := map[string]string{
		"format":       "pt",
		"sliced_from":  filepath.Base(filepath.Clean(src)),
		"layers_kept":  strconv.Itoa(n),
		"layers_total": strconv.Itoa(total),
	}
	off, err := stWriteSafetensors(outPath, meta, keep)
	if err != nil {
		return err
	}

	cfg["num_hidden_layers"] = n
	if lt, ok := cfg["layer_types"].([]any); ok && len(lt) > n {
		cfg["layer_types"] = lt[:n]
	}
	if mol, ok := cfg["mlp_only_layers"].([]any); ok {
		var filtered []any
		for _, v := range mol {
			if f, ok := vrNum(v); ok && int(f) < n {
				filtered = append(filtered, v)
			}
		}
		cfg["mlp_only_layers"] = filtered
	}
	cb, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(dst, "config.json"), append(cb, '\n'), 0o644); err != nil {
		return err
	}
	for _, fn := range sclCopyFiles {
		p := filepath.Join(src, fn)
		if _, err := os.Stat(p); err == nil {
			if err := stCopyFile(p, filepath.Join(dst, fn)); err != nil {
				return err
			}
		}
	}
	readme := fmt.Sprintf("Layer slice of %s: decoder layers 0..%d of %d, plus the embeddings, final norm and LM head, bytes unchanged (cmd/repotool slice-checkpoint-layers). A fidelity fixture, not the model: never quote its output or speed as the model's.\n",
		filepath.Base(filepath.Clean(src)), n-1, total)
	if err := os.WriteFile(filepath.Join(dst, "README.md"), []byte(readme), 0o644); err != nil {
		return err
	}
	fmt.Fprintf(os.Stdout, "%d tensors, %.2f GiB -> %s\n", len(keep), float64(off)/float64(1<<30), outPath)
	return nil
}

func runSliceCheckpointLayers(args []string) int {
	if len(args) != 3 {
		fmt.Fprintln(os.Stderr, "usage: repotool slice-checkpoint-layers <src dir> <dst dir> <N>")
		return 2
	}
	n, err := strconv.Atoi(args[2])
	if err != nil {
		fmt.Fprintf(os.Stderr, "invalid layer count %q\n", args[2])
		return 2
	}
	if err := sliceCheckpointLayers(args[0], args[1], n); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	return 0
}
