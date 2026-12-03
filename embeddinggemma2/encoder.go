package embeddinggemma2

import (
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/townsendmerino/goinfer/tokenizer"
)

// MaxTokens is the context the model card gives for every modality (8,192). An input longer than an encoder's limit
// (this, or less with SetMaxTokens) is refused unless the caller asks for it to be cut (EncodeTasksTruncated): a
// silently truncated input would embed a different text than the caller sent.
const MaxTokens = 8192

// MatryoshkaWidths are the embedding widths a server offers for OpenAI's `dimensions`. The model card lists 768, 512,
// 256 and 128; Gate 2's pre-registered truncation reading kept 768 and 512 and
// dropped the other two: on 341 sections of this repo's docs, heading-to-section recall@10 fell to 0.888x of 768's at
// 256 and 0.684x at 128, under the rule's 0.90x.
var MatryoshkaWidths = []int{768, 512}

// Encoder is an EmbeddingGemma 2 model with its tokenizer and its named task prompts
// (config_sentence_transformers.json's `prompts`). It implements aikit's encoder.Encoder (Encode, EncodeBatch,
// HiddenDim), where isQuery selects the checkpoint's own "query" prompt and false its "document" prompt, and offers
// EncodeTasks for a caller that names the prompt, or none. It is safe for concurrent use.
type Encoder struct {
	m       *Model
	tok     *tokenizer.Tokenizer
	prompts map[string]string
	bos     int
	eos     int
	accel   Accelerator                                    // nil: the CPU forward (UseAccelerator)
	limit   int                                            // the most tokens a text input may have; 0 = MaxTokens (SetMaxTokens)
	dir     string                                         // the checkpoint directory (EnableVision reads the tower from it)
	vis     *visionTower                                   // nil until EnableVision
	aud     *audioTower                                    // nil until EnableAudio
	resize  ImageResize                                    // "" = the default (ImageResizeMode)
	onTower func(tower, device string, took time.Duration) // OnTowerLoad
}

// LoadEncoder loads the model, tokenizer.json and the prompt table from an HF checkpoint directory.
func LoadEncoder(dir string) (*Encoder, error) {
	m, err := Load(dir)
	if err != nil {
		return nil, err
	}
	tok, err := tokenizer.Load(dir)
	if err != nil {
		return nil, fmt.Errorf("embeddinggemma2: tokenizer: %w", err)
	}
	bos, okB := tok.TokenID("<bos>")
	eos, okE := tok.TokenID("<eos>")
	if !okB || !okE {
		return nil, fmt.Errorf("embeddinggemma2: tokenizer has no <bos>/<eos>")
	}
	prompts := map[string]string{}
	if raw, err := os.ReadFile(filepath.Join(dir, "config_sentence_transformers.json")); err == nil {
		var st struct {
			Prompts map[string]string `json:"prompts"`
		}
		if err := json.Unmarshal(raw, &st); err != nil {
			return nil, fmt.Errorf("embeddinggemma2: config_sentence_transformers.json: %w", err)
		}
		prompts = st.Prompts
	}
	return &Encoder{m: m, tok: tok, prompts: prompts, bos: bos, eos: eos, dir: dir}, nil
}

// Model returns the underlying text encoder.
func (e *Encoder) Model() *Model { return e.m }

// HiddenDim is the embedding width (768).
func (e *Encoder) HiddenDim() int { return e.m.Dim() }

// PromptNames lists the checkpoint's named prompts, sorted.
func (e *Encoder) PromptNames() []string {
	return slices.Sorted(maps.Keys(e.prompts))
}

// PromptText returns the text a named prompt prepends. The empty name is no prompt.
func (e *Encoder) PromptText(name string) (string, error) {
	if name == "" {
		return "", nil
	}
	if p, ok := e.prompts[name]; ok {
		return p, nil
	}
	return "", fmt.Errorf("unknown task %q; this model's tasks are %s, or none", name, strings.Join(e.PromptNames(), ", "))
}

// SetMaxTokens lowers the most tokens a text input may have, <bos> and <eos> included, from MaxTokens to n (3 to
// MaxTokens). A server sets it to keep every text input under a bound of its own, such as an accelerator that runs an
// input longer than the sliding window on the CPU. Image and audio inputs, and their captions, keep the model's own limit.
// Call it before the encoder is shared.
func (e *Encoder) SetMaxTokens(n int) error {
	if n < 3 || n > MaxTokens {
		return fmt.Errorf("a text input's token limit must be 3 to %d (<bos>, at least one token, <eos>), not %d", MaxTokens, n)
	}
	e.limit = n
	return nil
}

// TokenLimit is the most tokens a text input may have, <bos> and <eos> included.
func (e *Encoder) TokenLimit() int {
	if e.limit == 0 {
		return MaxTokens
	}
	return e.limit
}

// Tokenize returns the ids the model sees for text under the named prompt: <bos>, the prompt and the text as one
// string, <eos>, as the checkpoint's tokenizer post-processor writes them. sentence-transformers mean-pools over all of
// them, the prompt and both special tokens included. An input over TokenLimit is an error.
func (e *Encoder) Tokenize(text, prompt string) ([]int, error) {
	return e.tokenize(text, prompt, false)
}

// TokenizeTruncated is Tokenize, with an input over TokenLimit cut to it: the prompt and the text's first tokens are
// kept, then <eos>, as sentence-transformers cuts at its max_seq_length.
func (e *Encoder) TokenizeTruncated(text, prompt string) ([]int, error) {
	return e.tokenize(text, prompt, true)
}

func (e *Encoder) tokenize(text, prompt string, truncate bool) ([]int, error) {
	p, err := e.PromptText(prompt)
	if err != nil {
		return nil, err
	}
	ids, err := e.tok.Encode(p+text, false)
	if err != nil {
		return nil, err
	}
	keep := 0
	if truncate && p != "" {
		alone, err := e.tok.Encode(p, false)
		if err != nil {
			return nil, err
		}
		keep = promptPrefix(ids, alone)
	}
	return fitIDs(ids, keep, e.bos, e.eos, e.TokenLimit(), truncate)
}

// promptPrefix is how many leading ids of a prompt-and-text encoding are the prompt's: the ids it shares with the prompt
// encoded alone. A tokenizer may merge the prompt's trailing space into the text's first word, so the prompt alone can
// end in an id the joint encoding does not have; that id is the text's, not the prompt's.
func promptPrefix(joint, alone []int) int {
	n := 0
	for n < len(joint) && n < len(alone) && joint[n] == alone[n] {
		n++
	}
	return n
}

// fitIDs wraps a text's ids in bos and eos within limit tokens: cut to limit when truncate, else refused when over.
// The first prompt ids are the task prompt's: a cut keeps them and at least one id of the text after them, or the
// input is refused, since a cut that left only the prompt would embed every long input as the same vector.
func fitIDs(ids []int, prompt, bos, eos, limit int, truncate bool) ([]int, error) {
	if n := len(ids) + 2; n > limit {
		if !truncate {
			if limit == MaxTokens {
				return nil, fmt.Errorf("input is %d tokens, over the model's %d-token context", n, MaxTokens)
			}
			return nil, fmt.Errorf("input is %d tokens, over this encoder's %d-token limit", n, limit)
		}
		if limit-2 <= prompt {
			return nil, fmt.Errorf("input is %d tokens: a cut to this encoder's %d-token limit would keep none of the text after the %d-token task prompt", n, limit, prompt)
		}
		ids = ids[:limit-2]
	}
	out := make([]int, 0, len(ids)+2)
	out = append(out, bos)
	out = append(out, ids...)
	return append(out, eos), nil
}

// EmbedText is the sentence embedding of text under the named prompt ("" for none), unit length.
func (e *Encoder) EmbedText(text, prompt string) ([]float32, int, error) {
	return e.embedText(text, prompt, false)
}

func (e *Encoder) embedText(text, prompt string, truncate bool) ([]float32, int, error) {
	ids, err := e.tokenize(text, prompt, truncate)
	if err != nil {
		return nil, 0, err
	}
	v, err := e.embedIDs(ids)
	return v, len(ids), err
}

// EncodeTasks embeds every text under one named prompt ("" for none) and reports each input's token count. An input
// over TokenLimit is an error.
func (e *Encoder) EncodeTasks(texts []string, prompt string) ([][]float32, []int, error) {
	return e.encodeTasks(texts, prompt, false)
}

// EncodeTasksTruncated is EncodeTasks with each input over TokenLimit cut to it (TokenizeTruncated); the counts are
// the tokens embedded.
func (e *Encoder) EncodeTasksTruncated(texts []string, prompt string) ([][]float32, []int, error) {
	return e.encodeTasks(texts, prompt, true)
}

func (e *Encoder) encodeTasks(texts []string, prompt string, truncate bool) ([][]float32, []int, error) {
	vecs := make([][]float32, len(texts))
	counts := make([]int, len(texts))
	for i, t := range texts {
		v, n, err := e.embedText(t, prompt, truncate)
		if err != nil {
			return nil, nil, fmt.Errorf("input %d: %w", i, err)
		}
		vecs[i], counts[i] = v, n
	}
	return vecs, counts, nil
}

// queryDoc maps aikit's isQuery flag onto the checkpoint's own query and document prompts.
func queryDoc(isQuery bool) string {
	if isQuery {
		return "query"
	}
	return "document"
}

// Encode implements aikit's encoder.Encoder: the "query" prompt when isQuery, else the "document" prompt.
func (e *Encoder) Encode(text string, isQuery bool) ([]float32, error) {
	v, _, err := e.EmbedText(text, queryDoc(isQuery))
	return v, err
}

// EncodeBatch implements aikit's encoder.Encoder. concurrency is ignored: the matmuls parallelise internally.
func (e *Encoder) EncodeBatch(texts []string, isQueries []bool, concurrency int) ([][]float32, error) {
	vecs, _, err := e.EncodeBatchCounted(texts, isQueries, concurrency)
	return vecs, err
}

// EncodeBatchCounted is EncodeBatch with each input's token count.
func (e *Encoder) EncodeBatchCounted(texts []string, isQueries []bool, _ int) ([][]float32, []int, error) {
	vecs := make([][]float32, len(texts))
	counts := make([]int, len(texts))
	for i, t := range texts {
		q := i < len(isQueries) && isQueries[i]
		v, n, err := e.EmbedText(t, queryDoc(q))
		if err != nil {
			return nil, nil, fmt.Errorf("input %d: %w", i, err)
		}
		vecs[i], counts[i] = v, n
	}
	return vecs, counts, nil
}

// CountTokens is the token count Encode would see.
func (e *Encoder) CountTokens(text string, isQuery bool) int {
	ids, err := e.Tokenize(text, queryDoc(isQuery))
	if err != nil {
		return 0
	}
	return len(ids)
}
