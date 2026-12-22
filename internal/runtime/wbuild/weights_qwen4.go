package wbuild

import (
	"fmt"
	"regexp"
	"slices"
	"strings"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/safetensors"
	darch "github.com/townsendmerino/goinfer/decoder/arch"
	"github.com/townsendmerino/goinfer/decoder/config"
	"github.com/townsendmerino/goinfer/internal/runtime/archparts"
)

// qwen4InMemoryNgramLimit is the maximum element count for copying a PLE n-gram table into RAM
// (tiny fixtures and small tables). Larger tables stay demand-paged from the mmap'd safetensors file.
const qwen4InMemoryNgramLimit = 4 * 1024 * 1024

func buildQwen4Weights(cfg *config.Config, arch *darch.Architecture, st *safetensors.SafetensorsFile,
	quant QuantMode, embedInt4, needCanonical, skipRow4 bool, sink *StreamWriter, h *Hooks) (*darch.Weights, error) {
	hd := cfg.HiddenDim
	q4 := arch.Qwen4
	hcDim := q4.HCCount * hd

	w := &darch.Weights{Cfg: *cfg, Arch: arch, ST: st, Layers: make([]darch.LayerWeights, cfg.NumLayers)}

	// Detect VL wrapper prefix (model.language_model.*) vs text-only (model.*).
	have := make(map[string]bool)
	for _, name := range st.Names() {
		have[name] = true
	}
	modelPrefix := "model."
	if have["model.language_model.embed_tokens.weight"] {
		modelPrefix = "model.language_model."
	}
	mp := func(suf string) string { return modelPrefix + suf }
	tn := func(l int, suf string) string { return fmt.Sprintf("%slayers.%d.%s", modelPrefix, l, suf) }

	f32 := func(name string, dims ...int) ([]float32, error) {
		return st.TensorF32(name, dims...)
	}
	mkF32 := func(name string, rows, cols int) (linalg.WeightMat, error) {
		v, err := f32(name, rows, cols)
		if err != nil {
			return linalg.WeightMat{}, err
		}
		return linalg.WrapF32(v, rows, cols), nil
	}
	mkQ := func(name string, rows, cols int) (linalg.WeightMat, error) {
		m, err := mkF32(name, rows, cols)
		if err != nil {
			return linalg.WeightMat{}, err
		}
		return h.QuantizeLayerWM(m, quant, needCanonical, skipRow4), nil
	}
	loadHC := func(prefix string, useCombine bool) (archparts.Qwen4GatedResidualWeights, error) {
		var out archparts.Qwen4GatedResidualWeights
		var err error
		if out.HCNorm, err = f32(prefix+"hc_norm.weight", hcDim); err != nil {
			return out, err
		}
		if out.InputMixDown, err = mkQ(prefix+"input_mix_weight_down.weight", q4.HCLowrank, hcDim); err != nil {
			return out, err
		}
		if out.InputMixUp, err = mkQ(prefix+"input_mix_weight_up.weight", hcDim, q4.HCLowrank); err != nil {
			return out, err
		}
		if useCombine {
			if out.BlockInject, err = mkQ(prefix+"block_inject_weight.weight", q4.HCCount, hcDim); err != nil {
				return out, err
			}
		}
		return out, nil
	}

	var err error
	if w.Embed, err = loadEmbedTable(st, mp("embed_tokens.weight"), cfg.VocabSize, hd, quant.EmbeddingWith(embedInt4), needCanonical, sink, h); err != nil {
		return nil, err
	}
	arch.TiedLMHead = true
	if have["lm_head.weight"] {
		if err := loadLMHead(st, "lm_head.weight", w, arch, func(n string) (linalg.WeightMat, error) {
			return loadEmbedTable(st, n, cfg.VocabSize, hd, quant.EmbeddingWith(embedInt4), needCanonical, sink, h)
		}); err != nil {
			return nil, err
		}
	}

	head := &archparts.Qwen4HeadWeights{Layers: make([]*archparts.Qwen4LayerWeights, cfg.NumLayers)}
	if head.FinalMixer, err = loadHC(mp("hyper_connection_mixer."), false); err != nil {
		return nil, err
	}

	expInter := arch.MoE.IntermediateDim
	sharedInter := arch.MoE.SharedIntermediateDim
	for i := range cfg.NumLayers {
		l := &w.Layers[i]
		ql := &archparts.Qwen4LayerWeights{}
		if ql.AttnHC, err = loadHC(tn(i, "attn_hyper_connection."), true); err != nil {
			return nil, err
		}
		if ql.MLPHC, err = loadHC(tn(i, "mlp_hyper_connection."), true); err != nil {
			return nil, err
		}
		// Sequence mixer: GDN (linear_attention) or QSA gated attention (full/indexed attention).
		if err := loadQwen35Attn(i, arch.IsLinearLayer(i), l, arch, hd, tn, mkQ, f32, quant, needCanonical, skipRow4, h); err != nil {
			return nil, err
		}
		if !arch.IsLinearLayer(i) {
			idx := &archparts.Qwen4QSAIndexerWeights{}
			idxOut := (q4.IndexerNHeads + q4.IndexerKVHeads) * q4.IndexerHeadDim
			if idx.IndexQKProj, err = mkQ(tn(i, "self_attn.indexer.index_qk_proj.weight"), idxOut, hd); err != nil {
				return nil, err
			}
			if idx.QLayerNorm, err = f32(tn(i, "self_attn.indexer.q_layernorm.weight"), q4.IndexerHeadDim); err != nil {
				return nil, err
			}
			if idx.KLayerNorm, err = f32(tn(i, "self_attn.indexer.k_layernorm.weight"), q4.IndexerHeadDim); err != nil {
				return nil, err
			}
			ql.Indexer = idx
		}
		// SparseMoE: router + fused stacked experts + sigmoid-gated shared expert.
		if l.Router, err = mkF32(tn(i, "mlp.gate.weight"), arch.MoE.NumExperts, hd); err != nil {
			return nil, err
		}
		if l.Experts, err = LoadFusedExperts(st, tn(i, "mlp.experts.gate_up_proj"), tn(i, "mlp.experts.down_proj"),
			arch.MoE.NumExperts, expInter, hd, quant, needCanonical, skipRow4, sink, h); err != nil {
			return nil, err
		}
		if sharedInter > 0 {
			if l.SharedExpert.Gate, err = mkQ(tn(i, "mlp.shared_expert.gate_proj.weight"), sharedInter, hd); err != nil {
				return nil, err
			}
			if l.SharedExpert.Up, err = mkQ(tn(i, "mlp.shared_expert.up_proj.weight"), sharedInter, hd); err != nil {
				return nil, err
			}
			if l.SharedExpert.Down, err = mkQ(tn(i, "mlp.shared_expert.down_proj.weight"), hd, sharedInter); err != nil {
				return nil, err
			}
			if l.SharedGate, err = mkF32(tn(i, "mlp.shared_expert_gate.weight"), 1, hd); err != nil {
				return nil, err
			}
		}
		// Optional PLE layer (ple_layer_ids is 1-indexed).
		if q4.PLEIndexOf(i) >= 0 {
			ple, err := loadQwen4PLE(st, have, tn(i, "ple."), q4, hd, hcDim, mkQ, f32)
			if err != nil {
				return nil, err
			}
			ql.PLE = ple
		}
		head.Layers[i] = ql
	}
	arch.Qwen4Head = head
	return w, nil
}

func loadQwen4PLE(st *safetensors.SafetensorsFile, have map[string]bool, prefix string, q4 *archparts.Qwen4Params,
	hd, hcDim int, mkQ func(string, int, int) (linalg.WeightMat, error), f32 func(string, ...int) ([]float32, error)) (*archparts.Qwen4PLEWeights, error) {
	p := &archparts.Qwen4PLEWeights{}
	var err error
	if p.KeyProj, err = mkQ(prefix+"key_proj.weight", hcDim, q4.PLEEmbedDim); err != nil {
		return nil, err
	}
	if p.ValueProj, err = mkQ(prefix+"value_proj.weight", hd, q4.PLEEmbedDim); err != nil {
		return nil, err
	}
	if p.NormKey, err = f32(prefix+"norm_key.weight", hcDim); err != nil {
		return nil, err
	}
	if p.NormQuery, err = f32(prefix+"norm_query.weight", hcDim); err != nil {
		return nil, err
	}
	if p.NormConv, err = f32(prefix+"norm_conv.weight", hcDim); err != nil {
		return nil, err
	}
	if p.Conv1D, err = f32(prefix+"conv1d.weight", hcDim, 1, q4.PLEConvKernelSize); err != nil {
		return nil, err
	}

	readI64 := func(name string) ([]int64, error) {
		t, e := st.Tensor(name)
		if e != nil {
			return nil, e
		}
		v, e := t.Int64s()
		if e != nil {
			return nil, e
		}
		return slices.Clone(v), nil
	}
	if p.LayerMultipliers, err = readI64(prefix + "ple_embedding.layer_multipliers"); err != nil {
		return nil, err
	}
	if p.HeadVocabSizes, err = readI64(prefix + "ple_embedding.ngram_heads_vocab_sizes"); err != nil {
		return nil, err
	}
	if p.HeadOffsets, err = readI64(prefix + "ple_embedding.ngram_heads_offsets"); err != nil {
		return nil, err
	}
	ngramHeads := (q4.NgramSize - 1) * q4.HeadsPerNgram
	p.HeadDim = q4.PLEEmbedDim / ngramHeads
	need, err := qwen4NgramRowsIndexed(p.HeadOffsets, p.HeadVocabSizes, ngramHeads)
	if err != nil {
		return nil, fmt.Errorf("decoder(qwen4_moe): %sple_embedding: %w", prefix, err)
	}

	monoName := prefix + "ple_embedding.ngram_embedding.weight"
	if have[monoName] {
		t, err := st.Tensor(monoName)
		if err != nil {
			return nil, err
		}
		if len(t.Shape) != 2 || t.Shape[1] != p.HeadDim {
			return nil, fmt.Errorf("decoder(qwen4_moe): %s shape %v, want [*, %d]", monoName, t.Shape, p.HeadDim)
		}
		if int64(t.Shape[0]) < need {
			return nil, fmt.Errorf("decoder(qwen4_moe): %s has %d rows, the hash heads index %d", monoName, t.Shape[0], need)
		}
		p.NgramRows = t.Shape[0]
		if !Qwen4NgramPaged(monoName, t.Shape) {
			if p.NgramTable, err = st.TensorF32(monoName, t.Shape[0], p.HeadDim); err != nil {
				return nil, err
			}
		} else {
			p.DiskShards = []archparts.Qwen4NgramShard{{Tensor: t, RowStart: 0, Rows: int64(t.Shape[0]), Cols: p.HeadDim}}
		}
		return p, nil
	}

	// Sharded n-gram embedding: row blocks 0..last in order, under one of qwen4NgramShardNames' spellings.
	spell := qwen4NgramShardNames[0]
	for _, s := range qwen4NgramShardNames {
		if have[fmt.Sprintf(s, prefix, 0)] {
			spell = s
			break
		}
	}
	var rowStart int64
	for part := 0; ; part++ {
		name := fmt.Sprintf(spell, prefix, part)
		if !have[name] {
			break
		}
		t, err := st.Tensor(name)
		if err != nil {
			return nil, err
		}
		if len(t.Shape) != 2 || t.Shape[1] != p.HeadDim {
			return nil, fmt.Errorf("decoder(qwen4_moe): %s shape %v, want [*, %d]", name, t.Shape, p.HeadDim)
		}
		p.DiskShards = append(p.DiskShards, archparts.Qwen4NgramShard{
			Tensor: t, RowStart: rowStart, Rows: int64(t.Shape[0]), Cols: p.HeadDim,
		})
		rowStart += int64(t.Shape[0])
	}
	if len(p.DiskShards) == 0 {
		return nil, fmt.Errorf("decoder(qwen4_moe): missing %s (or sharded ngram_embedding_parts.<k> / ngram_embedding.shard_<k>)", monoName)
	}
	// A shard lost from the middle ends the walk early; refuse a table shorter than the rows the hash heads index.
	if rowStart < need {
		return nil, fmt.Errorf("decoder(qwen4_moe): sharded n-gram table under %sple_embedding has %d rows in %d contiguous shards, the hash heads index %d",
			prefix, rowStart, len(p.DiskShards), need)
	}
	p.NgramRows = int(rowStart)
	return p, nil
}

// qwen4NgramRowsIndexed checks the hash-head tables qwen4.pleForward indexes for every one of heads (an offset and a vocab
// size per head, the offset non-negative and the size positive, since the forward reduces the hash modulo it) and returns
// the n-gram table rows they reach: the largest offset plus vocab size.
func qwen4NgramRowsIndexed(offsets, vocabSizes []int64, heads int) (int64, error) {
	if len(offsets) != heads || len(vocabSizes) != heads {
		return 0, fmt.Errorf("ngram_heads_offsets has %d entries and ngram_heads_vocab_sizes %d, want %d, one per hash head",
			len(offsets), len(vocabSizes), heads)
	}
	var need int64
	for h := range heads {
		if offsets[h] < 0 || vocabSizes[h] <= 0 {
			return 0, fmt.Errorf("hash head %d has offset %d and vocab size %d, want an offset >= 0 and a size > 0", h, offsets[h], vocabSizes[h])
		}
		need = max(need, offsets[h]+vocabSizes[h])
	}
	return need, nil
}

// qwen4NgramShardNames are the spellings of a sharded PLE n-gram table's row blocks, as fmt patterns over the PLE prefix and the
// block index: the ngram_embedding_parts ModuleList (split_ngram_parts) and the ngram_embedding.shard_<k> layout the released
// checkpoints use. One checkpoint uses one spelling.
var qwen4NgramShardNames = []string{
	"%sple_embedding.ngram_embedding_parts.%d.weight",
	"%sple_embedding.ngram_embedding.shard_%d.weight",
}

// qwen4NgramShardName matches any spelling in qwen4NgramShardNames, under any PLE prefix.
var qwen4NgramShardName = func() *regexp.Regexp {
	alts := make([]string, len(qwen4NgramShardNames))
	for i, f := range qwen4NgramShardNames {
		q := regexp.QuoteMeta(f)
		alts[i] = strings.NewReplacer("%s", ".*", "%d", `\d+`).Replace(q)
	}
	return regexp.MustCompile("^(?:" + strings.Join(alts, "|") + ")$")
}()

// Qwen4NgramKept is the fit estimate's Kept pricer for a checkpoint of config cfg: a Qwen 4 PLE n-gram tensor the load
// leaves on the mapping is priced at no resident bytes. It is nil for any other family.
func Qwen4NgramKept(cfg *config.Config) func(name string, dims []int) (float64, bool) {
	if cfg == nil || cfg.Qwen4 == nil {
		return nil
	}
	return func(name string, dims []int) (float64, bool) { return 0, Qwen4NgramPaged(name, dims) }
}

// Qwen4NgramPaged reports whether the Qwen 4 loader leaves the tensor name (safetensors or GGUF), of the given shape,
// on the mapping instead of copying it into RAM: every block of a sharded safetensors PLE n-gram table, and a
// single-tensor table (safetensors ple_embedding.ngram_embedding.weight or GGUF per_layer_token_embd.weight) over
// qwen4InMemoryNgramLimit elements. The fit estimate prices such a tensor at no resident bytes, so the two must agree.
func Qwen4NgramPaged(name string, shape []int) bool {
	if qwen4NgramShardName.MatchString(name) {
		return true
	}
	if !strings.HasSuffix(name, "ple_embedding.ngram_embedding.weight") && name != "per_layer_token_embd.weight" {
		return false
	}
	n := int64(1)
	for _, d := range shape {
		n *= int64(d)
	}
	return n > qwen4InMemoryNgramLimit
}

// HasPagedGGUFTensors reports whether w holds any demand-paged GGUF tensor readers (such as Qwen4's
// per_layer_token_embd.weight RowDequantizer) that require the underlying GGUFFile mmap to stay open.
func HasPagedGGUFTensors(w *darch.Weights) bool {
	if w == nil || w.Arch == nil || w.Arch.Qwen4Head == nil {
		return false
	}
	for _, ql := range w.Arch.Qwen4Head.Layers {
		if ql == nil || ql.PLE == nil {
			continue
		}
		for _, sh := range ql.PLE.DiskShards {
			if sh.RowInto != nil {
				return true
			}
		}
	}
	return false
}
