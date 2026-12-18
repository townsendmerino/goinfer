package decide

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/townsendmerino/goinfer/decoder"
)

// RerankTemplate names the prompt a Reranker renders.
const RerankTemplate = "rerank-v1"

// rerankBatch bounds how many prompts' logits ModelScoreEach holds at once on a model that answers prompts together.
const rerankBatch = 16

// RerankTokenizer is what a Reranker needs from a tokenizer: Tokenizer's plain encoding, and the chat rendering with a system
// message.
type RerankTokenizer interface {
	EncodePlain(text string) ([]int, error)
	EncodeChatSystem(system, user string) ([]int, error)
}

// ScoreEach runs the prompts and calls each with the logits at each one's last position, in order. logits is valid only during
// the call.
type ScoreEach func(ctx context.Context, prompts [][]int, each func(i int, logits []float32)) error

// Reranker scores how well documents answer a query on a generative model: one prefill per document, and the model's
// probability of "yes" against "no" as its next token. Nothing is decoded.
type Reranker struct {
	tok     RerankTokenizer
	score   ScoreEach
	yes, no string
	yesID   int
	noID    int
}

// NewReranker resolves the answer words: "yes"/"no", or "true"/"false" where those are not single tokens. It fails when neither
// pair is.
func NewReranker(tok RerankTokenizer, score ScoreEach) (*Reranker, error) {
	for _, w := range [][2]string{{"yes", "no"}, {"true", "false"}} {
		yes, err := tok.EncodePlain(w[0])
		if err != nil {
			return nil, err
		}
		no, err := tok.EncodePlain(w[1])
		if err != nil {
			return nil, err
		}
		if len(yes) == 1 && len(no) == 1 && yes[0] != no[0] {
			return &Reranker{tok: tok, score: score, yes: w[0], no: w[1], yesID: yes[0], noID: no[0]}, nil
		}
	}
	return nil, errors.New("decide: neither yes/no nor true/false are single tokens in this tokenizer, so it cannot score documents")
}

// Answers returns the two words whose probabilities are compared.
func (r *Reranker) Answers() (yes, no string) { return r.yes, r.no }

// Prompt renders and tokenizes one (query, document) pair. The wording is the one Qwen3-Reranker is trained on, so that model
// reads what it expects; the document comes last, so the prompts of one query share everything before it.
func (r *Reranker) Prompt(query, document string) ([]int, error) {
	ids, err := r.tok.EncodeChatSystem(
		fmt.Sprintf("Judge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be %q or %q.", r.yes, r.no),
		"<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: "+query+"\n<Document>: "+document)
	if err == nil && len(ids) == 0 {
		err = errors.New("decide: empty prompt")
	}
	return ids, err
}

// LogOdds returns log P(yes) - log P(no) for each prompt. It is finite or the call fails.
func (r *Reranker) LogOdds(ctx context.Context, prompts [][]int) ([]float64, error) {
	out := make([]float64, len(prompts))
	scored := 0
	err := r.score(ctx, prompts, func(i int, logits []float32) {
		scored++
		if max(r.yesID, r.noID) >= len(logits) {
			out[i] = math.NaN()
			return
		}
		out[i] = float64(logits[r.yesID]) - float64(logits[r.noID])
	})
	if err != nil {
		return nil, err
	}
	if scored != len(prompts) {
		return nil, fmt.Errorf("decide: the model scored %d of %d prompts", scored, len(prompts))
	}
	for i, z := range out {
		if math.IsNaN(z) || math.IsInf(z, 0) {
			return nil, fmt.Errorf("decide: the model's answer logits for prompt %d are not finite", i)
		}
	}
	return out, nil
}

// Relevance is P(yes) given yes or no, strictly inside (0, 1): log odds too large for a float64 to tell from certainty give the
// nearest value that is not 0 or 1.
func Relevance(logOdds float64) float64 {
	p := 1 / (1 + math.Exp(-logOdds))
	return min(max(p, math.SmallestNonzeroFloat64), math.Nextafter(1, 0))
}

// Rank returns the indices of logOdds from the most relevant to the least, equal ones in their given order.
func Rank(logOdds []float64) []int {
	order := make([]int, len(logOdds))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(logOdds[b], logOdds[a]) })
	return order
}

// ModelScoreEach is ScoreEach over a loaded model. What the prompts share is prefilled once wherever the model can keep it: a
// GPU-resident model through its KV slots, a CPU Qwen3.5 model through a prefix checkpoint (decoder.Model.PromptLogitsMany), any
// other through one session of its own, so a server's conversations keep theirs.
func ModelScoreEach(m *decoder.Model) ScoreEach {
	return func(ctx context.Context, prompts [][]int, each func(i int, logits []float32)) error {
		if m.CanSharePrefix() {
			for at := 0; at < len(prompts); at += rerankBatch {
				outs, err := m.PromptLogitsMany(ctx, prompts[at:min(at+rerankBatch, len(prompts))])
				if err != nil {
					return err
				}
				for k, l := range outs {
					each(at+k, l)
				}
			}
			return nil
		}
		generate := m.Generate
		if !m.ResidentActive() {
			generate = m.NewSession(0).Generate
		}
		scope := decoder.KVScope{ReadOnly: true}
		for i, ids := range prompts {
			seen := false
			ch, g := generate(decoder.WithKVScope(ctx, scope), ids, 1, decoder.SamplingParams{LogitProcessor: func(_ []int, logits []float32) {
				if !seen {
					seen = true
					each(i, logits)
				}
			}})
			for range ch {
			}
			if err := g.Err(); err != nil {
				return err
			}
			if !seen {
				return errors.New("decide: the model produced no logits for the prompt")
			}
		}
		return nil
	}
}
