// Package infer is the short path from a model file to an answer: Open loads the weights, the tokenizer and the chat
// template together, Chat and StreamChat run one turn, a Session holds a conversation, GenerateStruct fills in a Go
// struct, Embed returns vectors and Rerank orders documents by a query.
//
// It composes decoder, tokenizer, chat and constrain the way goinfer-serve and goinfer-chat do, and holds nothing they
// do not: Decoder, Tokenizer and Template hand out the parts for anything this package does not cover (tools, images,
// logprobs). docs/use-from-go.md shows both levels.
package infer

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"strings"
	"sync"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/constrain"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/decide"
	"github.com/townsendmerino/goinfer/internal/embedders"
	"github.com/townsendmerino/goinfer/internal/runtime/modelload"
	"github.com/townsendmerino/goinfer/pull"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// Model is a loaded checkpoint with its tokenizer and chat template. Its methods may be called from several goroutines
// when decoder.Model.CPUConcurrentSafe reports true; on a GPU-resident model, one generation holds the GPU and another
// started beside it runs on the CPU.
type Model struct {
	dec        *decoder.Model
	tok        *tokenizer.Tokenizer
	tmpl       *chat.Template // nil: the checkpoint has no usable template, and prompts are raw text
	tokenBytes func() [][]byte
	embedder   func() *embedders.DecoderEmbedder
	reranker   func() (*decide.Reranker, error)
	enc        *textEncoder // an embedding encoder, with none of the fields above
}

type config struct {
	opts         decoder.Options
	templateMode string
}

// Option adjusts how Open loads a model.
type Option func(*config)

// WithOptions replaces the load options, which start as decoder.DefaultOptions.
func WithOptions(o decoder.Options) Option { return func(c *config) { c.opts = o } }

// WithQuant sets the weight precision ("int4", "int8", "int8int8", "q4k", or "" for f32).
func WithQuant(quant string) Option { return func(c *config) { c.opts.Quant = quant } }

// WithBackend names the backend: "cpu", "cuda", "metal", "webgpu", or "auto", the default, which takes a GPU backend the
// program links and a device answers for. Link a GPU backend with a blank import of its submodule:
// `_ "github.com/townsendmerino/goinfer/backend/metal"` (registers on darwin, no-op elsewhere),
// `_ "github.com/townsendmerino/goinfer/backend/cuda"` built with `-tags cuda`, or
// `_ "github.com/townsendmerino/goinfer/backend/webgpu"` built with `CGO_ENABLED=1 -tags gpu`.
func WithBackend(name string) Option { return func(c *config) { c.opts.Backend = name } }

// WithDirectLoad controls whether Open loads .gguf or safetensors weights directly into memory instead of caching and
// mapping a sidecar .giw bundle beside the source.
func WithDirectLoad(direct bool) Option { return func(c *config) { c.opts.DirectLoad = direct } }

// WithContext sets the requested GPU-resident KV capacity in positions (decoder.Options.ResidentContext; 0 uses the
// backend default).
func WithContext(tokens int) Option { return func(c *config) { c.opts.ResidentContext = tokens } }

// WithModifyOptions mutates the decoder.Options (initialized from decoder.DefaultOptions) in place before Open resolves
// backend defaults.
func WithModifyOptions(fn func(*decoder.Options)) Option {
	return func(c *config) {
		if fn != nil {
			fn(&c.opts)
		}
	}
}

// WithTemplate sets the chat template mode: "auto" (the default), "native", "jinja", "raw", a family name or "@<path>",
// as chat.ResolveTemplate takes them.
func WithTemplate(mode string) Option { return func(c *config) { c.templateMode = mode } }

// Open loads model, which is a path to a .gguf or .giw file, a safetensors directory, or an hf: reference to fetch
// (package pull). Like decoder.Load it keeps a .giw file beside the source for later loads, unless the options set
// DirectLoad. The caller owns the Model and must Close it. ctx cancels a fetch and the load's steps, not the Model.
//
// A checkpoint whose chat template is missing or unrecognized still opens: Template is nil and a conversation is sent
// as plain text.
//
// A safetensors directory or hf:<owner>/<repo>:safetensors reference holding an embedding encoder (nomic_bert,
// embedding_gemma2) opens for Embed alone, on the CPU: every other method reports ErrEmbeddingOnly, and Decoder,
// Tokenizer and Template are nil. Its weights are f32 whatever the options' quant, or int8 for a nomic_bert with "int8".
func Open(ctx context.Context, model string, options ...Option) (*Model, error) {
	c := config{opts: decoder.DefaultOptions()}
	for _, o := range options {
		o(&c)
	}
	if err := chat.ValidTemplateMode(c.templateMode); err != nil {
		return nil, fmt.Errorf("infer: %w", err)
	}
	model, err := pull.ResolveCheckpointFor(ctx, model, pull.AnyLoads)
	if err != nil {
		return nil, fmt.Errorf("infer: resolving the model: %w", err)
	}
	if family := encoderFamily(model); family != "" {
		return openEncoder(model, family, c.opts.Quant)
	}
	opts := forBackend(c.opts)
	r, err := modelload.Load(ctx, modelload.Request{
		Spec: model, Opts: opts, DirectLoad: opts.DirectLoad, GuardAdvice: "use a smaller model or quant",
	})
	if err != nil {
		return nil, fmt.Errorf("infer: %w", err)
	}
	tmpl, err := chat.ResolveTemplate(r.Tokenizer, c.templateMode)
	if err != nil && !errors.Is(err, chat.ErrUnknownTemplate) {
		r.Model.Close()
		return nil, fmt.Errorf("infer: chat template: %w", err)
	}
	return newModel(r.Model, r.Tokenizer, tmpl), nil
}

// forBackend resolves an "auto" backend by name, since the sidecar a load keeps is keyed by it, and drops the defaults a GPU
// does not take, as the binaries do: the CPU's row4 int4 layout, and on Metal the int4 embedding.
func forBackend(o decoder.Options) decoder.Options {
	if o.Backend == "auto" {
		o.Backend, o.BackendAuto = decoder.AutoBackend().Backend, true
	}
	if o.Backend == "" || o.Backend == "cpu" {
		return o
	}
	if o.Knobs != nil {
		k := maps.Clone(*o.Knobs)
		delete(k, "GOINFER_AMD64_ROW4")
		o.Knobs = &k
	}
	if o.Backend == "metal" && o.EmbedInt4Default {
		o.EmbedInt4, o.EmbedInt4Default = false, false
	}
	return o
}

func newModel(dec *decoder.Model, tok *tokenizer.Tokenizer, tmpl *chat.Template) *Model {
	return &Model{dec: dec, tok: tok, tmpl: tmpl,
		tokenBytes: sync.OnceValue(func() [][]byte { return constrain.TokenBytes(dec.Config().VocabSize, tok.TokenText) }),
		embedder: sync.OnceValue(func() *embedders.DecoderEmbedder {
			return embedders.NewDecoderEmbedder(dec, tok, embedders.Qwen3EmbedQueryPrompt, embedders.Qwen3EmbedDocPrompt)
		}),
		reranker: sync.OnceValues(func() (*decide.Reranker, error) {
			return decide.NewReranker(decide.NewPlainTokenizer(tok), decide.ModelScoreEach(dec))
		}),
	}
}

// Close cancels the generations in flight and releases the weights (decoder.Model.Close).
func (m *Model) Close() error {
	if m.enc != nil {
		return m.enc.close()
	}
	return m.dec.Close()
}

// Decoder is the loaded model itself; Close closes it.
func (m *Model) Decoder() *decoder.Model { return m.dec }

// Tokenizer is the checkpoint's tokenizer, prepared for Template.
func (m *Model) Tokenizer() *tokenizer.Tokenizer { return m.tok }

// Template is the checkpoint's chat template, nil when prompts are sent as plain text.
func (m *Model) Template() *chat.Template { return m.tmpl }

// RecommendedSampling returns the checkpoint's own recommended sampling settings as decoder.SamplingParams, or the
// greedy zero value when the checkpoint declares none (or holds an embedding encoder).
func (m *Model) RecommendedSampling() decoder.SamplingParams {
	if m.dec == nil {
		return decoder.SamplingParams{}
	}
	return decoder.SamplingParamsFor(m.dec.Config().Sampling)
}

// prompt encodes the conversation through tmpl, whose own markers include any BOS; without a template it is the text of
// the messages, and the tokenizer adds the BOS.
func (m *Model) prompt(tmpl *chat.Template, system string, turns []chat.Turn) ([]int, error) {
	if tmpl != nil {
		if err := tmpl.CheckTurns(turns); err != nil {
			return nil, err
		}
		return m.tok.EncodeSegments(tmpl.RenderSegments(system, turns), false)
	}
	var b strings.Builder
	if system != "" {
		b.WriteString(system + "\n\n")
	}
	for _, t := range turns {
		b.WriteString(t.Content + "\n")
	}
	return m.tok.Encode(b.String(), true)
}

// stopIDs is the token ids that end a turn of this model.
func (m *Model) stopIDs() []int {
	if m.tmpl != nil {
		return m.tmpl.StopIDs(m.tok)
	}
	var ids []int
	for _, id := range []int{m.tok.Special().EOS, m.tok.Special().EndOfTurn} {
		if id >= 0 {
			ids = append(ids, id)
		}
	}
	return ids
}
