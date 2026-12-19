package whisper

import (
	"bytes"
	"compress/zlib"
	"context"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/townsendmerino/goinfer/internal/audio"
)

// Segment is a stretch of text with its times in seconds from the start of the clip. Tokens are the generated ids that make it up, timestamp tokens included.
type Segment struct {
	Start, End float64
	Tokens     []int
	// The window this segment came from and the attempt that was kept for it (what verbose_json reports): the window's first feature frame, the temperature, the average log-probability,
	// the compression ratio (0 unless the threshold was set) and the no-speech probability. Not part of what transformers returns, so not compared against it.
	Seek             int
	Temperature      float64
	AvgLogprob       float64
	CompressionRatio float64
	NoSpeechProb     float64
	// Words are the segment's words with their times, when TranscribeOptions.Words asked for them.
	Words []Word
}

const (
	timePrecision         = 0.02 // seconds per timestamp step
	timePrecisionFeatures = 0.01 // seconds per feature frame
	inputStride           = 2    // feature frames per encoder frame
)

// retrieveSegments is generation_whisper's _retrieve_segment: the generated tokens of one window (the stop token already removed) cut into segments at every pair of adjacent timestamps, and how far
// the window advances. timeOffset is the window's start in seconds, numFrames the feature frames the window really holds.
func retrieveSegments(seq []int, tsBegin int, timeOffset float64, numFrames int, defect int) (segs []Segment, advance int) {
	isTS := make([]bool, len(seq))
	for i, t := range seq {
		isTS[i] = t >= tsBegin
	}
	single := len(seq) >= 2 && !isTS[len(seq)-2] && isTS[len(seq)-1]
	if defect == tsSingleAsPair {
		single = false
	}
	var slices []int
	for i := 0; i+1 < len(seq); i++ {
		if isTS[i] && isTS[i+1] {
			slices = append(slices, i+1)
		}
	}
	if len(slices) > 0 {
		if single {
			slices = append(slices, len(seq))
		} else {
			slices[len(slices)-1]++
		}
		last := 0
		for i, cur := range slices {
			isLast := i == len(slices)-1
			sl := seq[last:cur]
			start := float64(sl[0] - tsBegin)
			endTok := sl[len(sl)-1]
			if isLast && !single {
				endTok = sl[len(sl)-2]
			}
			end := float64(endTok - tsBegin)
			segs = append(segs, Segment{Start: timeOffset + start*timePrecision, End: timeOffset + end*timePrecision, Tokens: sl})
			last = cur
		}
		if single {
			return segs, numFrames
		}
		return segs, (seq[last-2] - tsBegin) * inputStride
	}
	// no pair of timestamps: the whole generation is one segment. torch computes this in float32 (a tensor times a Python float).
	lastPos := float64(int(float32(float64(float32(float64(numFrames)*timePrecisionFeatures)) / timePrecision)))
	var ts []int
	for _, t := range seq {
		if t >= tsBegin {
			ts = append(ts, t)
		}
	}
	if len(ts) > 0 && ts[len(ts)-1] != tsBegin {
		lastPos = float64(ts[len(ts)-1] - tsBegin)
	}
	return []Segment{{Start: timeOffset, End: timeOffset + lastPos*timePrecision, Tokens: seq}}, numFrames
}

// LongResult is a timestamped transcription of a clip of any length.
type LongResult struct {
	Language string
	Segments []Segment
	Tokens   []int // every segment's tokens, in order: transformers' returned sequence without its prompt
	Windows  []WindowInfo
}

// WindowInfo records what happened to one window: which attempt's result was kept, the two decision statistics of that attempt, whether it was skipped as silence (before any attempt, when SkipSilence found no sound in it), and the prompt's length.
type WindowInfo struct {
	Seek             int
	Attempts         []float64 // the temperatures tried, in order
	CompressionRatio float64   // of the kept attempt (0 when the threshold is not set)
	AvgLogprob       float64
	NoSpeechProb     float64
	Skipped          bool
	PromptLen        int
}

// TranscribeOptions are generate's decode-policy arguments (all off in the zero value: one greedy attempt per window, nothing skipped, no conditioning).
type TranscribeOptions struct {
	Language, Task            string
	Temperatures              []float64 // tried in order for a window that needs a fallback; empty means [0]
	CompressionRatioThreshold *float64
	LogprobThreshold          *float64
	NoSpeechThreshold         *float64 // needs LogprobThreshold: a window is skipped when both its logprob is under that and its no-speech probability above this
	ConditionOnPrev           bool
	Prompt                    []int  // text before the clip, as PromptTokens gives it: transformers' prompt_ids, "first-segment", without <|startofprev|>
	SkipSilence               bool   // skip a window whose audio holds no sound, and keep no text timed after the clip's end (silence.go): not transformers'
	Seed                      uint64 // the sampling stream of an attempt above temperature 0
	// Words times each segment's words (Segment.Words) from the checkpoint's alignment heads (words.go): after each window
	// a second decoder pass on the CPU over the window's tokens, as transformers' return_token_timestamps. A checkpoint
	// with no alignment_heads is refused.
	Words bool
	// Speech, when not nil, is the only audio transcribed: these sample spans of the clip (a VAD's speech segments, in
	// order, not overlapping) joined, every time mapped back to the clip's. An empty, non-nil Speech is a clip
	// with no speech: the result has no segments. With no Language given it is detected from the clip as it is, not from the
	// joined spans (Transcriber.languageWindow).
	Speech []Span
	// SpeechGap is the silence (zeros) put between two of Speech's spans, in samples, but never more than the clip had
	// between them, so spans that touch stay joined. 0 lays them end to end.
	SpeechGap int
	// SpeechSplit, when over 0, ends a window's audio at a cut pause of at least this many samples: the spans on each side of
	// it are joined and decoded apart, since the loop passes over the rest of a window whose text ends on a single timestamp, speech
	// after the pause included. Everything else runs on across the pause as it does from window to window: the language is
	// detected once, and the prompt and ConditionOnPrev's text carry over. 0 joins every span. Each such pause can cost one
	// more window.
	SpeechSplit int
	// SpeechResume, when over 0, is how much of Speech, in samples, a window may hold after its text's last timestamp and still be
	// passed over. With more than that left, the next window starts at the timestamp: the model stopped early. 0 always passes over
	// it, as transformers does.
	SpeechResume int
	// SpeechKeep, when over 0, keeps Whisper's no-speech rule (NoSpeechThreshold) from dropping a window that holds more than this much of
	// Speech, in samples: the spans already say it is speech. Such a window is one that needs a fallback. 0 leaves the rule alone.
	SpeechKeep int
	// OnSegments, when set, is called on the decoding goroutine with each window's kept segments as that window finishes,
	// before the next one starts; a window that keeps none makes no call. The calls together carry the result's Segments, in
	// order. segs is the caller's to keep. A run that ends in an error may already have made calls.
	OnSegments func(segs []Segment)
}

// compressionRatio is _retrieve_compression_ratio: each token id as int(log2(vocab)/8)+1 little-endian bytes, the length over its zlib-compressed length.
func compressionRatio(ids []int, vocab int) float64 {
	n := int(math.Log2(float64(vocab))/8) + 1
	raw := make([]byte, 0, len(ids)*n)
	for _, id := range ids {
		for k := range n {
			raw = append(raw, byte(id>>(8*k)))
		}
	}
	var buf bytes.Buffer
	zw := zlib.NewWriter(&buf)
	zw.Write(raw)
	zw.Close()
	return float64(len(raw)) / float64(buf.Len())
}

// needFallback is _need_fallback for one attempt (ids include the stop token).
func needFallback(a attempt, ratio float64, o TranscribeOptions) (needs, skip bool) {
	if o.CompressionRatioThreshold != nil && ratio > *o.CompressionRatioThreshold {
		needs = true
	}
	if o.LogprobThreshold != nil && a.avgLogprob() < *o.LogprobThreshold {
		needs = true
	}
	if o.NoSpeechThreshold != nil && o.LogprobThreshold != nil && a.avgLogprob() < *o.LogprobThreshold && a.noSpeechProb > *o.NoSpeechThreshold {
		return false, true
	}
	return needs, false
}

// TranscribeTimestamps is TranscribeWith with the zero options: transformers' generate(return_timestamps=True, return_segments=True) with nothing else set.
func (t *Transcriber) TranscribeTimestamps(samples []float32, language, task string) (*LongResult, error) {
	return t.TranscribeWith(samples, TranscribeOptions{Language: language, Task: task})
}

// TranscribeWith is transformers' generate(return_timestamps=True, return_segments=True, ...) for one clip: the sequential loop over a clip's features, each window from the previous segment's end. A clip up
// to 30 s runs it over its 30 s-padded features (3000 frames, the short form's: after a window that did not end on a single timestamp the next window starts at the last timestamp, as transformers' does); a
// longer one over its unpadded features. The language is detected once, on the first window, when none is given. A window that needs a fallback is decoded again at the next temperature; the last
// temperature's result is kept; a window that is silent by both thresholds is skipped; with ConditionOnPrev each window after the first is preceded by the earlier text.
func (t *Transcriber) TranscribeWith(samples []float32, o TranscribeOptions) (*LongResult, error) {
	return t.TranscribeWithContext(context.Background(), samples, o)
}

// TranscribeWithContext is TranscribeWith ending early when ctx is done: it checks ctx before each 30 s window and at each
// generated token, and returns ctx's error and no partial result.
func (t *Transcriber) TranscribeWithContext(ctx context.Context, samples []float32, o TranscribeOptions) (*LongResult, error) {
	if t.closed {
		return nil, errTranscriberClosed
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	g, d := t.Gen, t.Dec
	if o.NoSpeechThreshold != nil && o.LogprobThreshold == nil {
		return nil, fmt.Errorf("whisper: no_speech_threshold needs logprob_threshold (a window is skipped only when its logprob is under it too)")
	}
	if o.Words && len(g.AlignmentHeads) == 0 {
		return nil, ErrNoAlignmentHeads
	}
	if o.SpeechGap < 0 || o.SpeechSplit < 0 || o.SpeechResume < 0 || o.SpeechKeep < 0 {
		return nil, fmt.Errorf("whisper: SpeechGap %d, SpeechSplit %d, SpeechResume %d or SpeechKeep %d is negative", o.SpeechGap, o.SpeechSplit, o.SpeechResume, o.SpeechKeep)
	}
	parts := []speechPart{{samples: samples}}
	if o.Speech != nil {
		if parts = splitSpeech(samples, o.Speech, o.SpeechGap, o.SpeechSplit); len(parts) == 0 {
			return &LongResult{}, nil
		}
	}
	temps := o.Temperatures
	if len(temps) == 0 {
		temps = []float64{0}
	}
	rng := rand.New(rand.NewPCG(o.Seed, o.Seed^0x9e3779b97f4a7c15))
	tsBegin := g.NoTimestamps + 1
	prevSOT := -1
	if g.PrevSOT != nil {
		prevSOT = *g.PrevSOT
	} else if len(g.Suppress) >= 2 {
		prevSOT = g.Suppress[len(g.Suppress)-2]
	}
	if o.SkipSilence {
		mapSound(parts)
	}
	res := &LongResult{}
	var init []int
	if o.Speech != nil && o.Language == "" && g.Language == "" {
		enc, err := t.languageWindow(samples, o)
		if err != nil {
			return nil, err
		}
		if init, res.Language, err = d.promptFor(enc, g, "", o.Task, true); err != nil {
			return nil, err
		}
	}
	doCond := o.ConditionOnPrev
	// the text a window may be preceded by: the caller's prompt, then the segments so far. The prompt is a segment like the others, so it leaves as they push it out.
	var earlier []Segment
	if len(o.Prompt) > 0 {
		if prevSOT < 0 {
			return nil, fmt.Errorf("whisper: this checkpoint names no <|startofprev|>: it takes no prompt")
		}
		earlier = []Segment{{Tokens: o.Prompt}}
	}
	given := earlier
	for _, part := range parts {
		feats, T, err := t.clipFeatures(part.samples)
		if err != nil {
			return nil, err
		}
		for seek := 0; seek < T; {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			num := min(T-seek, WindowFrames)
			heard := part.sound.window(seek, num)
			if heard.skip > 0 {
				res.Windows = append(res.Windows, WindowInfo{Seek: part.speech.frame(seek), Skipped: true})
				seek += heard.skip
				continue
			}
			enc, err := t.Enc.Forward(Window(feats, t.Mels, T, seek, num)) // a short clip's padded 3000 frames are stepped through by seek like any other: the loop is the same
			if err != nil {
				return nil, err
			}
			if init == nil {
				if init, res.Language, err = d.promptFor(enc, g, o.Language, o.Task, true); err != nil {
					return nil, err
				}
			}
			prompt, sotAt := init, 0
			before := earlier
			if !doCond || heard.apart {
				// Without the earlier windows' text the caller's still goes first, as in transformers. A window far quieter than the rest goes
				// without it because the model, hearing little, repeats it.
				before = given
			}
			if len(before) > 0 && prevSOT >= 0 {
				prompt, sotAt = d.conditionedPrompt(before, init, prevSOT, tsBegin)
			}
			info := WindowInfo{Seek: part.speech.frame(seek), PromptLen: len(prompt)}
			var kept attempt
			var needs, skip bool
			var lastTemp float64
			voiced := o.SpeechKeep > 0 && part.speech.within(seek, seek+num) > o.SpeechKeep
			for i, temp := range temps {
				a, err := d.generate(ctx, enc, g, prompt, true, temp, rng, sotAt)
				if err != nil {
					return nil, err
				}
				ratio := 0.0
				if o.CompressionRatioThreshold != nil {
					ratio = compressionRatio(a.ids, d.Cfg.Vocab)
				}
				needs, skip = needFallback(a, ratio, o)
				if skip && voiced {
					needs, skip = true, false
				}
				if d.condDefect == polSkipIgnored {
					skip = false
				}
				kept, lastTemp = a, temp
				info.Attempts = append(info.Attempts, temp)
				info.CompressionRatio, info.AvgLogprob, info.NoSpeechProb = ratio, a.avgLogprob(), a.noSpeechProb
				if !needs || i == len(temps)-1 || skip {
					break
				}
			}
			doCond = o.ConditionOnPrev && lastTemp < 0.5
			words := 0
			for _, id := range kept.ids {
				if id < g.EOS {
					words++
				}
			}
			skip = skip || heard.tooFewWords(words)
			if skip {
				info.Skipped = true
				res.Windows = append(res.Windows, info)
				seek += num
				continue
			}
			ids := kept.ids
			if len(ids) > 0 && ids[len(ids)-1] == g.EOS {
				ids = ids[:len(ids)-1]
			}
			if len(ids) == 0 {
				return nil, fmt.Errorf("whisper: window at frame %d generated no tokens", seek)
			}
			offset := float64(seek) * timePrecision / inputStride
			if d.tsDefect == tsNoTimeOffset {
				offset = 0
			}
			segs, adv := retrieveSegments(ids, tsBegin, offset, num, d.tsDefect)
			if d.tsDefect == tsAdvanceWindow {
				adv = num
			}
			if n := len(ids); o.SpeechResume > 0 && adv == num && n > 1 && ids[n-1] >= tsBegin && ids[n-2] < tsBegin {
				adv = part.speech.resume(seek, num, int(math.Round((segs[len(segs)-1].End-offset)/timePrecisionFeatures)), o.SpeechResume)
			}
			if adv <= 0 {
				return nil, fmt.Errorf("whisper: window at frame %d did not advance", seek)
			}
			res.Windows = append(res.Windows, info)
			if o.Words {
				if err := t.timeWords(segs, enc, prompt, kept.ids, clipFrames(len(part.samples))-seek, offset, res.Language); err != nil {
					return nil, err
				}
			}
			for i := range segs {
				segs[i].Seek, segs[i].Temperature, segs[i].AvgLogprob, segs[i].CompressionRatio, segs[i].NoSpeechProb = part.speech.frame(seek), lastTemp, info.AvgLogprob, info.CompressionRatio, info.NoSpeechProb
			}
			seek += adv
			segs = part.speech.mapped(part.sound.within(segs))
			if o.OnSegments != nil && len(segs) > 0 {
				o.OnSegments(slices.Clone(segs))
			}
			res.Segments = append(res.Segments, segs...)
			earlier = append(earlier, segs...)
			for _, s := range segs {
				res.Tokens = append(res.Tokens, s.Tokens...)
			}
		}
	}
	return res, nil
}

// clipFeatures is the log-mel features of samples and their frames: padded to one window's for a clip up to 30 s, unpadded for a
// longer one.
func (t *Transcriber) clipFeatures(samples []float32) (feats []float32, frames int, err error) {
	if len(samples) > MaxSamples {
		return longestFeatures(samples, t.Mels, featNone)
	}
	feats, _, err = audio.WhisperFeatures(samples, t.Mels)
	return feats, WindowFrames, err
}

// conditionedPrompt is _prepare_decoder_input_ids' conditioned form: <|startofprev|>, the earlier segments' tokens (a segment that ends on two timestamps drops its last token) cut to the last
// max_target_positions/2 - 1, then the window's own prompt. sotAt is where <|startoftranscript|> now sits.
func (d *Decoder) conditionedPrompt(segs []Segment, init []int, prevSOT, tsBegin int) (prompt []int, sotAt int) {
	var prev []int
	for _, s := range segs {
		tok := s.Tokens
		if d.condDefect != condNoDoubleTrim && len(tok) > 2 && tok[len(tok)-2] >= tsBegin {
			tok = tok[:len(tok)-1]
		}
		prev = append(prev, tok...)
	}
	if cut := d.Cfg.MaxTarget/2 - 1; d.condDefect != condNoCut && len(prev) > cut {
		prev = prev[len(prev)-cut:]
	}
	prompt = append(prompt, prevSOT)
	if d.condDefect == condNoStartOfPrev {
		prompt = prompt[:0]
	}
	prompt = append(prompt, prev...)
	sotAt = len(prompt)
	return append(prompt, init...), sotAt
}

// TimestampText decodes a LongResult's tokens to text, skipping every special token and the timestamps.
func (t *Transcriber) TimestampText(r *LongResult) string { return t.Text(r.Tokens) }
