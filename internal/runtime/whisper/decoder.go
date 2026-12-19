// Package whisper is a pure-Go Whisper decoder: the cross-attention transformer that turns aikit's Whisper encoder output into text.
// float32 on the CPU, greedy, one 30 s window; the encoder, the log-mel features and the weights reader are aikit's. It follows transformers' WhisperDecoder.
package whisper

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sync"

	"github.com/townsendmerino/aikit/v2/linalg"
	"github.com/townsendmerino/aikit/v2/linalg/elem"
	"github.com/townsendmerino/aikit/v2/safetensors"
)

// Config is the decoder's shape, read from the checkpoint's config.json.
type Config struct {
	D         int `json:"d_model"`
	Layers    int `json:"decoder_layers"`
	Heads     int `json:"decoder_attention_heads"`
	FFN       int `json:"decoder_ffn_dim"`
	Vocab     int `json:"vocab_size"`
	MaxTarget int `json:"max_target_positions"`
	MaxSource int `json:"max_source_positions"`
	// MedianFilter is the width of the median filter word timestamps smooth the alignment heads with; 0 reads as 7, transformers' default.
	MedianFilter int `json:"median_filter_width"`
}

func (c Config) validate() error {
	if c.D <= 0 || c.Layers <= 0 || c.Heads <= 0 || c.D%c.Heads != 0 || c.FFN <= 0 || c.Vocab <= 0 || c.MaxTarget <= 0 || c.MaxSource <= 0 {
		return fmt.Errorf("whisper: d_model %d, %d decoder layers, %d heads, ffn %d, vocab %d, %d target and %d source positions", c.D, c.Layers, c.Heads, c.FFN, c.Vocab, c.MaxTarget, c.MaxSource)
	}
	return nil
}

type layer struct {
	saLnW, saLnB                      []float32 // self_attn_layer_norm
	qW, qB, kW, vW, vB, oW, oB        []float32 // self_attn (k_proj has no bias)
	caLnW, caLnB                      []float32 // encoder_attn_layer_norm
	cqW, cqB, ckW, cvW, cvB, coW, coB []float32 // encoder_attn
	fLnW, fLnB                        []float32 // final_layer_norm
	fc1W, fc1B, fc2W, fc2B            []float32
}

// planted defects of decoder_test.go: the zero value is the correct decoder.
const (
	defectNone        = iota
	defectNoScale     // the query not multiplied by head_dim^-0.5
	defectPosShift    // learned positions looked up one position late
	defectCrossFromX  // cross-attention keys and values taken from the decoder's own hidden state
	defectNoFinalNorm // no layer_norm after the last layer
	defectNonCausal   // self-attention sees the future
	defectUntiedHead  // the head is not the token embedding transposed
)

// Decoder is a loaded Whisper decoder. It is immutable after Load; a State carries one request's caches.
type Decoder struct {
	Cfg        Config
	embed      []float32 // [vocab][D]; the head is its transpose
	pos        []float32 // [MaxTarget][D]
	layers     []layer
	lnW        []float32
	lnB        []float32
	storedF16  bool // DecoderWeights.StoredF16
	defect     int
	tsDefect   int // a planted timestamp or long-form defect (timestamps_test.go)
	condDefect int // a planted conditioning defect (policy_test.go)
	// st is the checkpoint: an F32 tensor is a view into its mapping, so the decoder holds the file until Close, the
	// mapping's only release (aikit safetensors.SafetensorsFile.Close).
	st     *safetensors.SafetensorsFile
	closed bool
	dev    *deviceSlot // nil: the CPU
}

// errDecoderClosed is what the decoder returns after Close.
var errDecoderClosed = errors.New("whisper: the decoder is closed")

// errStateReplaced is what a State on a device returns once another State has taken the device's caches.
var errStateReplaced = errors.New("whisper: a later request has taken this one's place on the device")

// Close closes the device SetDevice gave the decoder and releases the checkpoint mapping the weights alias. NewState, and so Detect and Generate, return an error
// afterwards; a State started before Close must not be stepped after it. Calling Close again does nothing.
func (d *Decoder) Close() error {
	if d.closed {
		return nil
	}
	st, dev := d.st, d.dev
	*d = Decoder{Cfg: d.Cfg, closed: true} // drop every view into the mapping before unmapping it
	var err error
	if dev != nil {
		err = dev.close()
	}
	if st != nil {
		err = errors.Join(err, st.Close())
	}
	return err
}

// Load reads the decoder from a Whisper checkpoint directory: config.json and the tensors under "model.decoder." (or "decoder.", or none) of model.safetensors or a shard index.
func Load(dir string) (*Decoder, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var cfg Config
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("whisper: %s/config.json: %w", dir, err)
	}
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	var st *safetensors.SafetensorsFile
	if idx := filepath.Join(dir, "model.safetensors.index.json"); fileExists(idx) {
		st, err = safetensors.OpenSafetensorsShardedMmap(idx)
	} else {
		st, err = safetensors.OpenSafetensorsMmap(filepath.Join(dir, "model.safetensors"))
	}
	if err != nil {
		return nil, err
	}
	prefix := ""
	for _, p := range []string{"model.decoder.", "decoder.", ""} {
		if _, err := st.Tensor(p + "embed_tokens.weight"); err == nil {
			prefix = p
			break
		}
	}
	D := cfg.D
	d := &Decoder{Cfg: cfg, storedF16: true}
	get := func(name string, want ...int) []float32 {
		if err != nil {
			return nil
		}
		var t []float32
		t, err = st.TensorF32(prefix+name, want...)
		if raw, terr := st.Tensor(prefix + name); terr != nil || raw.DType != "F16" {
			d.storedF16 = false
		}
		return t
	}
	d.embed, d.pos = get("embed_tokens.weight", cfg.Vocab, D), get("embed_positions.weight", cfg.MaxTarget, D)
	for i := range cfg.Layers {
		p := fmt.Sprintf("layers.%d.", i)
		d.layers = append(d.layers, layer{
			saLnW: get(p+"self_attn_layer_norm.weight", D), saLnB: get(p+"self_attn_layer_norm.bias", D),
			qW: get(p+"self_attn.q_proj.weight", D, D), qB: get(p+"self_attn.q_proj.bias", D), kW: get(p+"self_attn.k_proj.weight", D, D),
			vW: get(p+"self_attn.v_proj.weight", D, D), vB: get(p+"self_attn.v_proj.bias", D), oW: get(p+"self_attn.out_proj.weight", D, D), oB: get(p+"self_attn.out_proj.bias", D),
			caLnW: get(p+"encoder_attn_layer_norm.weight", D), caLnB: get(p+"encoder_attn_layer_norm.bias", D),
			cqW: get(p+"encoder_attn.q_proj.weight", D, D), cqB: get(p+"encoder_attn.q_proj.bias", D), ckW: get(p+"encoder_attn.k_proj.weight", D, D),
			cvW: get(p+"encoder_attn.v_proj.weight", D, D), cvB: get(p+"encoder_attn.v_proj.bias", D), coW: get(p+"encoder_attn.out_proj.weight", D, D), coB: get(p+"encoder_attn.out_proj.bias", D),
			fLnW: get(p+"final_layer_norm.weight", D), fLnB: get(p+"final_layer_norm.bias", D),
			fc1W: get(p+"fc1.weight", cfg.FFN, D), fc1B: get(p+"fc1.bias", cfg.FFN), fc2W: get(p+"fc2.weight", D, cfg.FFN), fc2B: get(p+"fc2.bias", D),
		})
	}
	d.lnW, d.lnB = get("layer_norm.weight", D), get("layer_norm.bias", D)
	if err != nil {
		st.Close()
		return nil, fmt.Errorf("whisper: loading %s: %w", dir, err)
	}
	d.st = st
	return d, nil
}

func fileExists(p string) bool { _, err := os.Stat(p); return err == nil }

// State is one request's caches: the cross-attention keys and values (computed once from the encoder output) and the self-attention keys and values of every token so far.
type State struct {
	d              *Decoder
	nSrc           int
	crossK, crossV [][]float32   // per layer, [nSrc][D]; nil once crossKh/crossVt hold them (every path but the planted cross-from-x defect)
	crossKh        [][][]float32 // per layer, per head, [nSrc][hd]: the cross keys in the layout attendCross multiplies
	crossVt        [][][]float32 // per layer, per head, [hd][nSrc]: the cross values, transposed, so the weighted sum is the same product
	selfK, selfV   [][]float32   // per layer, [pos][D], grown as tokens arrive
	pos            int
	dev            *deviceSlot // the device this state steps on; nil on the CPU
	devRun         int         // its request there
}

// NewState starts a request over the encoder's last hidden state enc ([nSrc][D], aikit's WhisperEncoder.Forward output).
func (d *Decoder) NewState(enc []float32) (*State, error) {
	if d.closed {
		return nil, errDecoderClosed
	}
	D := d.Cfg.D
	if len(enc) == 0 || len(enc)%D != 0 {
		return nil, fmt.Errorf("whisper: %d encoder values for d_model %d", len(enc), D)
	}
	nSrc := len(enc) / D
	if d.dev != nil && d.defect == defectNone {
		run, err := d.dev.begin(enc)
		if err != nil {
			return nil, err
		}
		return &State{d: d, nSrc: nSrc, dev: d.dev, devRun: run}, nil
	}
	s := &State{d: d, nSrc: nSrc, selfK: make([][]float32, len(d.layers)), selfV: make([][]float32, len(d.layers))}
	for i := range d.layers {
		l := &d.layers[i]
		src := enc
		if d.defect == defectCrossFromX { // filled per token in Forward
			s.crossK, s.crossV = append(s.crossK, nil), append(s.crossV, nil)
			continue
		}
		ck, cv := linear(src, l.ckW, nil, nSrc, D, D), linear(src, l.cvW, l.cvB, nSrc, D, D)
		kh, vt := headLayouts(ck, cv, nSrc, d.Cfg.Heads, D/d.Cfg.Heads)
		s.crossK, s.crossV = append(s.crossK, nil), append(s.crossV, nil)
		s.crossKh, s.crossVt = append(s.crossKh, kh), append(s.crossVt, vt)
	}
	return s, nil
}

// Pos is how many tokens the state holds.
func (s *State) Pos() int { return s.pos }

// Clone copies the state so a caller can branch (language detection runs over one token and the prompt then starts from scratch, so a fresh State is the usual choice; this exists for a test). A state on a device has no copy: its clone returns an error when stepped.
func (s *State) Clone() *State {
	c := *s
	c.devRun = -1 // no request of a device's
	c.selfK, c.selfV = make([][]float32, len(s.selfK)), make([][]float32, len(s.selfV))
	for i := range s.selfK {
		c.selfK[i], c.selfV[i] = slices.Clone(s.selfK[i]), slices.Clone(s.selfV[i])
	}
	return &c
}

// Forward runs the next len(tokens) tokens through the decoder at positions pos, pos+1, ..., appends their self-attention keys and values to the state, and returns the logits [len(tokens)][vocab] (the last
// row only when all is false: the head is the largest single product, so a caller that wants the next token alone skips the rest).
func (s *State) Forward(tokens []int, all bool) ([][]float32, error) {
	d := s.d
	c := d.Cfg
	D, m := c.D, len(tokens)
	if m == 0 {
		return nil, fmt.Errorf("whisper: no tokens")
	}
	if s.pos+m > c.MaxTarget {
		return nil, fmt.Errorf("whisper: %d tokens at position %d exceed the %d target positions", m, s.pos, c.MaxTarget)
	}
	x := make([]float32, m*D)
	for i, t := range tokens {
		if t < 0 || t >= c.Vocab {
			return nil, fmt.Errorf("whisper: token id %d outside the %d-token vocabulary", t, c.Vocab)
		}
		p := s.pos + i
		if d.defect == defectPosShift {
			p++
			if p >= c.MaxTarget {
				p = c.MaxTarget - 1
			}
		}
		e, pe := d.embed[t*D:(t+1)*D], d.pos[p*D:(p+1)*D]
		for j := range D {
			x[i*D+j] = e[j] + pe[j]
		}
	}
	if s.dev != nil {
		flat, err := s.dev.forward(s.devRun, x, s.pos, all)
		if err != nil {
			return nil, err
		}
		s.pos += m
		return rowsOf(flat, c.Vocab), nil
	}
	return s.forwardEmbedded(x, all)
}

// forwardEmbedded is Forward on the CPU past the embedding: x is [m][D], the tokens' embeddings with their positions added, and is overwritten.
func (s *State) forwardEmbedded(x []float32, all bool) ([][]float32, error) {
	d := s.d
	c := d.Cfg
	D := c.D
	m := len(x) / D
	hd := D / c.Heads
	scale := float32(1 / math.Sqrt(float64(hd)))
	if d.defect == defectNoScale {
		scale = 1
	}
	for li := range d.layers {
		l := &d.layers[li]
		// causal self-attention over every token so far, this request's included
		h := slices.Clone(x)
		layerNorm(h, l.saLnW, l.saLnB, m, D)
		q := linear(h, l.qW, l.qB, m, D, D)
		k, v := linear(h, l.kW, nil, m, D, D), linear(h, l.vW, l.vB, m, D, D)
		s.selfK[li], s.selfV[li] = append(s.selfK[li], k...), append(s.selfV[li], v...)
		scaleRows(q, scale)
		att := attend(q, s.selfK[li], s.selfV[li], m, s.pos+m, c.Heads, hd, s.pos, d.defect != defectNonCausal)
		add(x, linear(att, l.oW, l.oB, m, D, D))
		// cross-attention over the encoder's frames: no mask
		h = append(h[:0], x...)
		layerNorm(h, l.caLnW, l.caLnB, m, D)
		q = linear(h, l.cqW, l.cqB, m, D, D)
		scaleRows(q, scale)
		if d.defect == defectCrossFromX {
			att = attend(q, linear(h, l.ckW, nil, m, D, D), linear(h, l.cvW, l.cvB, m, D, D), m, m, c.Heads, hd, 0, false)
		} else {
			att = attendCross(q, s.crossKh[li], s.crossVt[li], m, s.nSrc, c.Heads, hd, nil)
		}
		add(x, linear(att, l.coW, l.coB, m, D, D))
		// feed-forward
		h = append(h[:0], x...)
		layerNorm(h, l.fLnW, l.fLnB, m, D)
		f := linear(h, l.fc1W, l.fc1B, m, D, c.FFN)
		for i := range f {
			f[i] = gelu(f[i])
		}
		add(x, linear(f, l.fc2W, l.fc2B, m, c.FFN, D))
	}
	if d.defect != defectNoFinalNorm {
		layerNorm(x, d.lnW, d.lnB, m, D)
	}
	s.pos += m
	rows := x
	nOut := m
	if !all {
		rows, nOut = x[(m-1)*D:], 1
	}
	head := d.embed
	if d.defect == defectUntiedHead {
		head = d.pos // a different matrix of the wrong size: only the shape-compatible rows are read, so the test sees it
		head = append(slices.Clone(head), make([]float32, len(d.embed)-len(head))...)
	}
	flat := make([]float32, nOut*c.Vocab)
	linalg.MatmulBT(rows, head, flat, nOut, D, c.Vocab)
	return rowsOf(flat, c.Vocab), nil
}

// rowsOf views flat [n*w] as n rows.
func rowsOf(flat []float32, w int) [][]float32 {
	out := make([][]float32, len(flat)/w)
	for i := range out {
		out[i] = flat[i*w : (i+1)*w]
	}
	return out
}

// headLayouts splits the cross keys and values ([n][D] each) into per-head matrices: keys [n][hd] and values transposed to [hd][n], so that scores = q . keys^T and the weighted sum = scores . valuesT^T are both one MatmulBT.
func headLayouts(k, v []float32, n, heads, hd int) (kh, vt [][]float32) {
	D := heads * hd
	kh, vt = make([][]float32, heads), make([][]float32, heads)
	for h := range heads {
		off := h * hd
		kh[h], vt[h] = make([]float32, n*hd), make([]float32, hd*n)
		for j := range n {
			copy(kh[h][j*hd:(j+1)*hd], k[j*D+off:j*D+off+hd])
			for t := range hd {
				vt[h][t*n+j] = v[j*D+off+t]
			}
		}
	}
	return kh, vt
}

// attendCross is attend over the fixed cross keys and values in headLayouts' form, with no mask: per head one product for the scores, aikit's contract softmax per row, one product for the weighted sum, the heads on
// separate goroutines (each head's products are far under MatmulBT's own fan-out threshold at one query row). q arrives already multiplied by head_dim^-0.5, as in attend.
// probs, when not nil, has an entry per head: a non-nil entry ([m][n]) receives that head's attention probabilities.
func attendCross(q []float32, kh, vt [][]float32, m, n, heads, hd int, probs [][]float32) []float32 {
	D := heads * hd
	out := make([]float32, m*D)
	var wg sync.WaitGroup
	sem := make(chan struct{}, max(1, runtime.GOMAXPROCS(0)))
	for h := range heads {
		sem <- struct{}{}
		wg.Go(func() {
			defer func() { <-sem }()
			off := h * hd
			qh := make([]float32, m*hd)
			for i := range m {
				copy(qh[i*hd:(i+1)*hd], q[i*D+off:i*D+off+hd])
			}
			sc := make([]float32, m*n)
			linalg.MatmulBT(qh, kh[h], sc, m, hd, n)
			for i := range m {
				row := sc[i*n : (i+1)*n]
				elem.SoftmaxRowContractInto(row, row)
			}
			if probs != nil && probs[h] != nil {
				copy(probs[h], sc)
			}
			ctx := make([]float32, m*hd)
			linalg.MatmulBT(sc, vt[h], ctx, m, n, hd)
			for i := range m {
				copy(out[i*D+off:i*D+off+hd], ctx[i*hd:(i+1)*hd])
			}
		})
	}
	wg.Wait()
	return out
}

// attend is multi-head attention of m query rows q [m][D] against n key rows k and value rows v ([n][D]). With causal, query i (at absolute position base+i) sees keys 0..base+i; otherwise every key.
// q arrives already multiplied by head_dim^-0.5 (transformers scales the projection, not the scores).
func attend(q, k, v []float32, m, n, heads, hd int, base int, causal bool) []float32 {
	D := heads * hd
	out := make([]float32, m*D)
	sc := make([]float32, n)
	for h := range heads {
		off := h * hd
		for i := range m {
			lim := n
			if causal {
				lim = base + i + 1
			}
			qi := q[i*D+off : i*D+off+hd]
			mx := float32(math.Inf(-1))
			for j := range lim {
				kj := k[j*D+off : j*D+off+hd]
				var dot float32
				for t := range hd {
					dot += qi[t] * kj[t]
				}
				sc[j] = dot
				if dot > mx {
					mx = dot
				}
			}
			var sum float64
			for j := range lim {
				e := math.Exp(float64(sc[j] - mx))
				sc[j] = float32(e)
				sum += e
			}
			inv := float32(1 / sum)
			o := out[i*D+off : i*D+off+hd]
			for j := range lim {
				w := sc[j] * inv
				vj := v[j*D+off : j*D+off+hd]
				for t := range hd {
					o[t] += w * vj[t]
				}
			}
		}
	}
	return out
}

// linear is x [n][in] times w [out][in] transposed, plus the bias when there is one.
func linear(x, w, b []float32, n, in, out int) []float32 {
	y := make([]float32, n*out)
	linalg.MatmulBT(x, w, y, n, in, out)
	if b != nil {
		for i := range n {
			row := y[i*out : (i+1)*out]
			for j := range row {
				row[j] += b[j]
			}
		}
	}
	return y
}

func scaleRows(q []float32, f float32) {
	if f != 1 {
		for i := range q {
			q[i] *= f
		}
	}
}

func add(x, y []float32) {
	for i := range x {
		x[i] += y[i]
	}
}

// layerNormEps is torch's default, which Whisper's modules use.
const layerNormEps = 1e-5

// layerNorm normalises each of the n rows of x [n][D] in place.
func layerNorm(x, w, b []float32, n, D int) {
	for i := range n {
		row := x[i*D : (i+1)*D]
		var mean float64
		for _, v := range row {
			mean += float64(v)
		}
		mean /= float64(D)
		var vr float64
		for _, v := range row {
			d := float64(v) - mean
			vr += d * d
		}
		inv := 1 / math.Sqrt(vr/float64(D)+layerNormEps)
		for j, v := range row {
			row[j] = float32((float64(v)-mean)*inv)*w[j] + b[j]
		}
	}
}

// gelu is the exact (erf) form, the checkpoints' activation_function "gelu".
func gelu(v float32) float32 {
	return float32(0.5 * float64(v) * (1 + math.Erf(float64(v)/math.Sqrt2)))
}
