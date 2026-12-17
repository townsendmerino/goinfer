package whisper

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"unicode/utf8"
)

// Word is one word of a segment with its times in seconds from the start of the clip. Text is as transformers' pipeline
// writes it: the leading space kept, punctuation merged into its neighbour.
type Word struct {
	Text       string
	Start, End float64
}

// ErrNoAlignmentHeads is what TranscribeWith returns when TranscribeOptions.Words is set and the checkpoint's
// generation_config.json names no alignment heads.
var ErrNoAlignmentHeads = errors.New("whisper: this checkpoint's generation_config.json has no alignment_heads: it cannot time words")

// crossWeights runs tokens through the decoder on the CPU in one teacher-forced pass over enc and returns, for each
// (layer, head) of heads, that head's cross-attention probabilities for the query rows from `from` on ([rows][nSrc]).
// Only the layers up to the deepest one named run, and each layer's cross keys and values are made and dropped in turn,
// so the extra memory is one layer's cross keys and values, the tokens' self-attention keys and values to that layer,
// and the returned rows. It runs on the CPU whether or not the decoder has a device.
func (d *Decoder) crossWeights(enc []float32, tokens []int, heads [][2]int, from int) ([][]float32, error) {
	if d.closed {
		return nil, errDecoderClosed
	}
	c := d.Cfg
	D, m := c.D, len(tokens)
	if len(enc) == 0 || len(enc)%D != 0 {
		return nil, fmt.Errorf("whisper: %d encoder values for d_model %d", len(enc), D)
	}
	if m == 0 || m > c.MaxTarget || from < 0 || from >= m {
		return nil, fmt.Errorf("whisper: %d tokens (rows from %d) for word timing", m, from)
	}
	nSrc := len(enc) / D
	last := -1
	for _, lh := range heads {
		if lh[0] < 0 || lh[0] >= c.Layers || lh[1] < 0 || lh[1] >= c.Heads {
			return nil, fmt.Errorf("whisper: alignment head (%d, %d) outside %d layers of %d heads", lh[0], lh[1], c.Layers, c.Heads)
		}
		last = max(last, lh[0])
	}
	x := make([]float32, m*D)
	for i, t := range tokens {
		if t < 0 || t >= c.Vocab {
			return nil, fmt.Errorf("whisper: token id %d outside the %d-token vocabulary", t, c.Vocab)
		}
		e, pe := d.embed[t*D:(t+1)*D], d.pos[i*D:(i+1)*D]
		for j := range D {
			x[i*D+j] = e[j] + pe[j]
		}
	}
	hd := D / c.Heads
	scale := float32(1 / math.Sqrt(float64(hd)))
	out := make([][]float32, len(heads))
	for li := 0; li <= last; li++ {
		l := &d.layers[li]
		h := slices.Clone(x)
		layerNorm(h, l.saLnW, l.saLnB, m, D)
		q := linear(h, l.qW, l.qB, m, D, D)
		k, v := linear(h, l.kW, nil, m, D, D), linear(h, l.vW, l.vB, m, D, D)
		scaleRows(q, scale)
		add(x, linear(attend(q, k, v, m, m, c.Heads, hd, 0, true), l.oW, l.oB, m, D, D))
		h = append(h[:0], x...)
		layerNorm(h, l.caLnW, l.caLnB, m, D)
		q = linear(h, l.cqW, l.cqB, m, D, D)
		scaleRows(q, scale)
		kh, vt := headLayouts(linear(enc, l.ckW, nil, nSrc, D, D), linear(enc, l.cvW, l.cvB, nSrc, D, D), nSrc, c.Heads, hd)
		probs := make([][]float32, c.Heads)
		for _, lh := range heads {
			if lh[0] == li {
				probs[lh[1]] = make([]float32, m*nSrc)
			}
		}
		att := attendCross(q, kh, vt, m, nSrc, c.Heads, hd, probs)
		for i, lh := range heads {
			if lh[0] == li {
				out[i] = probs[lh[1]][from*nSrc:]
			}
		}
		if li == last {
			break
		}
		add(x, linear(att, l.coW, l.coB, m, D, D))
		h = append(h[:0], x...)
		layerNorm(h, l.fLnW, l.fLnB, m, D)
		f := linear(h, l.fc1W, l.fc1B, m, D, c.FFN)
		for i := range f {
			f[i] = gelu(f[i])
		}
		add(x, linear(f, l.fc2W, l.fc2B, m, c.FFN, D))
	}
	return out, nil
}

// tokenTimes is transformers' _extract_token_timestamps for one window from its alignment heads' weights (per head
// [rows][n], rows the queries of the generated tokens fed back, so one fewer than the generated tokens): the frames past
// frames/2 dropped, each head normalised per frame over the rows (population standard deviation), median-filtered along
// the frames, the heads averaged, and dynamic time warping over the negated matrix. It returns each row's time in seconds:
// the first frame the warping path reaches that row, at 20 ms a frame, rounded to float32 as torch stores it.
func tokenTimes(weights [][]float32, rows, n, frames, filter int) []float64 {
	cols := min(n, frames/2)
	if rows == 0 || cols <= 0 {
		return make([]float64, rows)
	}
	avg := make([]float32, rows*cols)
	col := make([]float32, rows)
	for _, w := range weights {
		m := make([]float32, rows*cols)
		for j := range cols {
			var mean float32
			for i := range rows {
				col[i] = w[i*n+j]
				mean += col[i]
			}
			mean /= float32(rows)
			var vr float32
			for _, v := range col {
				vr += (v - mean) * (v - mean)
			}
			std := float32(math.Sqrt(float64(vr / float32(rows))))
			for i, v := range col {
				m[i*cols+j] = (v - mean) / std
			}
		}
		medianFilter(m, rows, cols, filter)
		for i, v := range m {
			avg[i] += v
		}
	}
	for i := range avg {
		avg[i] /= float32(len(weights))
	}
	text, time := dtw(avg, rows, cols)
	out := make([]float64, 0, rows)
	for k := range text {
		if k == 0 || text[k] != text[k-1] {
			out = append(out, float64(float32(float64(time[k])*timePrecision)))
		}
	}
	return out
}

// medianFilter is transformers' _median_filter along each row of m ([rows][cols]): width odd, the edges reflected (the
// edge value not repeated), and nothing done when a row is no longer than width/2.
func medianFilter(m []float32, rows, cols, width int) {
	pad := width / 2
	if cols <= pad {
		return
	}
	ext := make([]float32, cols+2*pad)
	win := make([]float32, width)
	for i := range rows {
		row := m[i*cols : (i+1)*cols]
		copy(ext[pad:], row)
		for k := 1; k <= pad; k++ {
			ext[pad-k] = row[k]
			ext[pad+cols-1+k] = row[cols-1-k]
		}
		for j := range cols {
			copy(win, ext[j:j+width])
			slices.Sort(win)
			row[j] = win[pad]
		}
	}
}

// dtw is transformers' _dynamic_time_warping over cost -m ([rows][cols]): the cost table float32 as numpy holds it, the
// same tie order (diagonal, then up, then left), and the path from (0, 0) to the last cell as (text, time) index pairs.
func dtw(m []float32, rows, cols int) (text, time []int) {
	W := cols + 1
	inf := float32(math.Inf(1))
	cost := make([]float32, (rows+1)*W)
	trace := make([]int8, (rows+1)*W)
	for i := range cost {
		cost[i], trace[i] = inf, -1
	}
	cost[0] = 0
	for j := 1; j <= cols; j++ {
		for i := 1; i <= rows; i++ {
			c0, c1, c2 := cost[(i-1)*W+j-1], cost[(i-1)*W+j], cost[i*W+j-1]
			var c float32
			var t int8
			switch {
			case c0 < c1 && c0 < c2:
				c, t = c0, 0
			case c1 < c0 && c1 < c2:
				c, t = c1, 1
			default:
				c, t = c2, 2
			}
			cost[i*W+j] = float32(float64(-m[(i-1)*cols+j-1]) + float64(c))
			trace[i*W+j] = t
		}
	}
	for j := range W {
		trace[j] = 2
	}
	for i := range rows + 1 {
		trace[i*W] = 1
	}
	i, j := rows, cols
	for i > 0 || j > 0 {
		text, time = append(text, i-1), append(time, j-1)
		switch trace[i*W+j] {
		case 0:
			i, j = i-1, j-1
		case 1:
			i--
		default:
			j--
		}
	}
	slices.Reverse(text)
	slices.Reverse(time)
	return text, time
}

// noSpaceLanguages are the languages whose words transformers splits at every whole character instead of at spaces.
var noSpaceLanguages = []string{"<|zh|>", "<|ja|>", "<|th|>", "<|lo|>", "<|my|>", "<|yue|>"}

const (
	prependPunct = "\"'“¡¿([{-"
	appendPunct  = "\"'.。,，!！?？:：”)]}、"
	asciiPunct   = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)

// segmentWords is transformers' _collate_word_timestamps over one segment: its text tokens grouped into words (at spaces,
// or at whole characters for noSpaceLanguages), punctuation merged into its neighbour, and each word from its first
// token's start to its last token's end. times holds a time for each of tokens; before is the time of the token
// generated before tokens[0]. A text token's start is the time of the token before it, its end its own time; times are
// rounded to 0.01 s as the pipeline rounds them.
func (t *Transcriber) segmentWords(tokens []int, times []float64, before float64, language string) []Word {
	var ids []int
	var idx []int
	for i, id := range tokens {
		if id < t.Gen.EOS {
			ids, idx = append(ids, id), append(idx, i)
		}
	}
	if len(ids) == 0 {
		return nil
	}
	groups := t.splitUnicode(ids)
	if !slices.Contains(noSpaceLanguages, language) {
		groups = splitSpaces(groups)
	}
	groups = mergePunctuation(groups)
	words := make([]Word, len(groups))
	for i, g := range groups {
		first, last := idx[g.from], idx[g.to-1]
		start := before
		if first > 0 {
			start = times[first-1]
		}
		words[i] = Word{Text: g.text, Start: round2(start), End: round2(times[last])}
	}
	return words
}

// wordGroup is a run of text tokens [from, to) and the text they decode to.
type wordGroup struct {
	text     string
	from, to int
}

// splitUnicode is _split_tokens_on_unicode: a group closes at the first token after which its bytes decode to whole
// characters. A byte sequence that is invalid outright (not only cut short) closes too, as the full text holds the same
// replacement character there; a sequence cut short at the end of the tokens closes with them.
func (t *Transcriber) splitUnicode(ids []int) []wordGroup {
	var out []wordGroup
	var buf []byte
	from := 0
	for i, id := range ids {
		buf = append(buf, t.Tok.TokenText(id)...)
		if i == len(ids)-1 || !cutShort(buf) {
			out = append(out, wordGroup{text: strings.ToValidUTF8(string(buf), "\uFFFD"), from: from, to: i + 1})
			buf, from = nil, i+1
		}
	}
	return out
}

// cutShort reports whether b ends in the first bytes of a multi-byte character, so a later token may complete it.
func cutShort(b []byte) bool {
	for i := max(0, len(b)-3); i < len(b); i++ {
		if utf8.RuneStart(b[i]) && !utf8.FullRune(b[i:]) {
			return true
		}
	}
	return false
}

// splitSpaces is _split_tokens_on_spaces: a group that starts with a space, or is punctuation (stripped, a substring of
// ASCII punctuation, which the empty string is), starts a word; any other joins the word before it.
func splitSpaces(groups []wordGroup) []wordGroup {
	var out []wordGroup
	for _, g := range groups {
		if len(out) == 0 || strings.HasPrefix(g.text, " ") || strings.Contains(asciiPunct, strings.TrimSpace(g.text)) {
			out = append(out, g)
			continue
		}
		w := &out[len(out)-1]
		w.text += g.text
		w.to = g.to
	}
	return out
}

// mergePunctuation is _merge_punctuations: a word that is a space and opening punctuation joins the word after it (right
// to left), then a word that is closing punctuation joins the word before it unless that one ends in a space (left to
// right). The membership tests are Python's substring tests, as transformers writes them.
func mergePunctuation(w []wordGroup) []wordGroup {
	w = slices.Clone(w)
	empty := make([]bool, len(w))
	for i, j := len(w)-2, len(w)-1; i >= 0; i-- {
		if strings.HasPrefix(w[i].text, " ") && strings.Contains(prependPunct, strings.TrimSpace(w[i].text)) {
			w[j].text = w[i].text + w[j].text
			w[j].from = w[i].from
			empty[i] = true
		} else {
			j = i
		}
	}
	for i, j := 0, 1; j < len(w); j++ {
		if !strings.HasSuffix(w[i].text, " ") && strings.Contains(appendPunct, w[j].text) {
			w[i].text += w[j].text
			w[i].to = w[j].to
			empty[j] = true
		} else {
			i = j
		}
	}
	var out []wordGroup
	for k, g := range w {
		if !empty[k] && g.text != "" {
			out = append(out, g)
		}
	}
	return out
}

// round2 is Python's round(x, 2) for the times here: to the nearest hundredth.
func round2(x float64) float64 { return math.Round(x*100) / 100 }

// windowWordTimes is the generated tokens' times for one window: prompt the window's prompt, ids its generated tokens (the
// stop token included when the model wrote it), enc its encoder output and num the feature frames of audio it holds.
// Token k's time is row k's, the last token's the one before it (it is never fed back), each plus offset.
func (t *Transcriber) windowWordTimes(enc []float32, prompt, ids []int, num int, offset float64) ([]float64, error) {
	heads := t.Gen.AlignmentHeads
	if len(heads) == 0 {
		return nil, ErrNoAlignmentHeads
	}
	times := make([]float64, len(ids))
	if len(ids) < 2 {
		for i := range times {
			times[i] = offset
		}
		return times, nil
	}
	seq := append(slices.Clone(prompt), ids[:len(ids)-1]...)
	w, err := t.Dec.crossWeights(enc, seq, heads, len(prompt))
	if err != nil {
		return nil, err
	}
	filter := t.Dec.Cfg.MedianFilter
	if filter == 0 {
		filter = 7
	}
	rows := len(ids) - 1
	rt := tokenTimes(w, rows, len(enc)/t.Dec.Cfg.D, num, filter)
	for k := range times {
		times[k] = rt[min(k, rows-1)] + offset
	}
	return times, nil
}

// clipFrames is the feature frames of audio a clip of n samples holds: the count of the feature extractor's attention
// mask, one frame a hop.
func clipFrames(n int) int { return (n + hop - 1) / hop }

// timeWords sets Words on one window's segments, which are consecutive runs of ids from its start.
func (t *Transcriber) timeWords(segs []Segment, enc []float32, prompt, ids []int, frames int, offset float64, language string) error {
	times, err := t.windowWordTimes(enc, prompt, ids, frames, offset)
	if err != nil {
		return err
	}
	at := 0
	for i := range segs {
		n := len(segs[i].Tokens)
		before := offset
		if at > 0 {
			before = times[at-1]
		}
		segs[i].Words = t.segmentWords(segs[i].Tokens, times[at:at+n], before, language)
		at += n
	}
	return nil
}
