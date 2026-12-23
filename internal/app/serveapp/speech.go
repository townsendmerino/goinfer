package serveapp

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode"

	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/multimodal"
)

// A Whisper model is served as a speech model: it is not a decoder.Model, so it lives in server.speech and not in server.models, which everything
// (sessions, KV slots, templates, adapters, the resident path) assumes holds decoders. It answers POST /v1/audio/transcriptions and
// POST /v1/audio/translations and is listed by GET /v1/models.

// speechEngine is what the route needs of a Whisper model; *whisper.Transcriber is the real one, a stub stands in for the handler tests.
type speechEngine interface {
	TranscribeWith(samples []float32, o whisper.TranscribeOptions) (*whisper.LongResult, error)
	Text(ids []int) string
	HasLanguage(code string) bool
	HasTask(task string) bool
	PromptTokens(text string) ([]int, error)
}

// speechEngineContext is the optional form of speechEngine that stops when the request's context ends.
type speechEngineContext interface {
	TranscribeWithContext(ctx context.Context, samples []float32, o whisper.TranscribeOptions) (*whisper.LongResult, error)
}

var _ speechEngineContext = (*whisper.Transcriber)(nil)

var errSpeechClosed = errors.New("speech model is closed")

type speechModel struct {
	name, dir string
	eng       speechEngine
	slots     speechSlots  // bounds the requests running and waiting (transcribe)
	mu        sync.RWMutex // a transcription holds it to read, handlerCloser.Close to write
	closed    bool         // set under mu by handlerCloser.Close before closing eng
}

// speechMaxWaiting is how many transcription requests may wait behind the running ones; a request past it is refused with 429.
const speechMaxWaiting = 4

// speechSlots admits a speech model's transcriptions: n run, speechMaxWaiting wait, and the rest are refused. The zero value runs
// one at a time; n is set before first use.
type speechSlots struct {
	n     int // transcriptions running at once; 0 means 1
	once  sync.Once
	admit chan struct{} // one token per request from tryAdmit to leave: running and waiting together
	run   chan struct{} // one token per running transcription
}

func (q *speechSlots) init() {
	q.once.Do(func() {
		n := max(1, q.n)
		q.admit = make(chan struct{}, n+speechMaxWaiting)
		q.run = make(chan struct{}, n)
	})
}

// tryAdmit takes an admission token without waiting; false means the model already has one running and speechMaxWaiting waiting.
// A true return must be paired with leave.
func (q *speechSlots) tryAdmit() bool {
	q.init()
	select {
	case q.admit <- struct{}{}:
		return true
	default:
		return false
	}
}

func (q *speechSlots) leave() { <-q.admit }

// admitted is the number of requests running or waiting.
func (q *speechSlots) admitted() int { q.init(); return len(q.admit) }

// acquire waits for the run token, returning ctx's error instead if ctx ends first. A nil return must be paired with release.
func (q *speechSlots) acquire(ctx context.Context) error {
	q.init()
	if err := ctx.Err(); err != nil {
		return err
	}
	select {
	case q.run <- struct{}{}:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (q *speechSlots) release() { <-q.run }

// transcribe runs one transcription once a run token is free. It holds sm.mu to read for the transcription and handlerCloser.Close
// takes it to write, so Close waits for the running transcriptions and one that starts after Close sees closed and returns
// errSpeechClosed. Transcriptions running together share eng: the CPU Whisper keeps each request's state in its own buffers.
// An engine with TranscribeWithContext gets ctx, so a request whose client leaves stops at its next window or token.
func (sm *speechModel) transcribe(ctx context.Context, samples []float32, opts whisper.TranscribeOptions) (*whisper.LongResult, error) {
	if err := sm.slots.acquire(ctx); err != nil {
		return nil, err
	}
	defer sm.slots.release()
	sm.mu.RLock()
	defer sm.mu.RUnlock()
	if sm.closed {
		return nil, errSpeechClosed
	}
	if ce, ok := sm.eng.(speechEngineContext); ok {
		return ce.TranscribeWithContext(ctx, samples, opts)
	}
	return sm.eng.TranscribeWith(samples, opts)
}

// speechMaxSeconds is the longest clip a request may carry: a cost bound (each 30 s window is an encoder pass and a decode), not the model's limit; a longer clip is refused, never cut.
const speechMaxSeconds = 600

// isWhisperDir reports whether path is a directory holding an OpenAI Whisper checkpoint in Hugging Face's layout (config.json model_type "whisper").
func isWhisperDir(path string) bool {
	fi, err := os.Stat(path)
	return err == nil && fi.IsDir() && visionModelType(path) == "whisper"
}

// loadSpeech loads a Whisper directory as a speech model. A directory missing the tokenizer or generation_config.json is refused here, by name, and not at the first request.
func loadSpeech(spec modelSpec, cfg config) (*speechModel, error) {
	for _, f := range []string{"tokenizer.json", "generation_config.json", "model.safetensors"} {
		if _, err := os.Stat(filepath.Join(spec.path, f)); err != nil {
			if f == "model.safetensors" {
				if _, e2 := os.Stat(filepath.Join(spec.path, "model.safetensors.index.json")); e2 == nil {
					continue
				}
			}
			return nil, fmt.Errorf("--model %q: a Whisper directory needs %s (%w)", spec.path, f, err)
		}
	}
	t0 := time.Now()
	tr, err := whisper.LoadTranscriber(spec.path)
	if err != nil {
		return nil, fmt.Errorf("--model %q: %w", spec.path, err)
	}
	name := spec.name
	if name == "" {
		if len(cfg.models) == 1 && cfg.name != "" {
			name = cfg.name
		} else {
			name = filepath.Base(strings.TrimRight(spec.path, "/"))
		}
	}
	encDev, encOn := attachWhisperDevice(tr.Enc, cfg.towerBackend(), os.Stderr)
	decOn := attachWhisperDecoder(tr.Dec, cfg.towerBackend(), os.Stderr)
	n := speechConcurrency(cfg.speechConcurrent, encDev != nil || decOn != "CPU", os.Stderr)
	fmt.Fprintf(os.Stderr, "loaded Whisper %q (%d mels, d_model %d, %d+%d layers, %d languages; float32 unless it says f16, encoder on %s, decoder on %s, %d at once; POST /v1/audio/transcriptions, translations) in %s\n",
		name, tr.Mels, tr.Dec.Cfg.D, tr.Enc.Cfg.Layers, tr.Dec.Cfg.Layers, len(tr.Gen.LangToID), encOn, decOn, n, time.Since(t0).Round(time.Millisecond))
	return &speechModel{name: name, dir: spec.path, eng: tr, slots: speechSlots{n: n}}, nil
}

// speechConcurrency is how many transcriptions a Whisper model runs at once: --speech-concurrent on the CPU, and one when the
// encoder or the decoder is on a device, whose buffers one request holds at a time.
func speechConcurrency(asked int, onDevice bool, warn io.Writer) int {
	n := max(1, asked)
	if onDevice && n > 1 {
		fmt.Fprintf(warn, "audio: --speech-concurrent %d needs the Whisper on the CPU; it runs one transcription at a time on the device\n", n)
		n = 1
	}
	return n
}

// attachWhisperDecoder attaches a Whisper decoder to backend's device when one is registered, returning a human-readable placement label.
func attachWhisperDecoder(dec *whisper.Decoder, backend string, warn io.Writer) string {
	ok, err := dec.UseDevice(backend)
	if err != nil {
		fmt.Fprintf(warn, "audio: the %s Whisper decoder declined (%v); the decoder runs on the CPU\n", backend, err)
	}
	if !ok {
		return "CPU"
	}
	if p := dec.DevicePlacement(); p != "" {
		return backend + " (" + p + ")"
	}
	return backend
}

// speechByName is an exact lookup under the read lock.
func (s *server) speechByName(name string) *speechModel {
	s.regMu.RLock()
	defer s.regMu.RUnlock()
	return s.speech[name]
}

// speechNames lists the loaded speech model IDs, sorted.
func (s *server) speechNames() []string {
	s.regMu.RLock()
	names := make([]string, 0, len(s.speech))
	for n := range s.speech {
		names = append(names, n)
	}
	s.regMu.RUnlock()
	slices.Sort(names)
	return names
}

// speechModelNotFoundMsg formats a 404 message for /v1/audio/* when name is not a loaded speech model,
// directing cross-modality model names to the endpoint that serves them.
func (s *server) speechModelNotFoundMsg(name string) string {
	sp := s.speechNames()
	tail := "(no speech models loaded)"
	if len(sp) > 0 {
		tail = fmt.Sprintf("(served: %s)", strings.Join(sp, ", "))
	}
	if name != "" {
		if s.embed != nil && name == s.embedID {
			return fmt.Sprintf("model %q not found on this endpoint: it is an embedding model served on POST /v1/embeddings %s", name, tail)
		}
		if lm := s.modelByName(name); lm.isCrossEncoderReranker() {
			return fmt.Sprintf("model %q not found on this endpoint: it is a cross-encoder reranker served on POST /v1/rerank %s", name, tail)
		}
		if s.hasGenerativeModel(name) {
			return fmt.Sprintf("model %q not found on this endpoint: it is a generative model served on POST /v1/chat/completions %s", name, tail)
		}
	}
	return fmt.Sprintf("model %q not found %s", name, tail)
}

// speechFor picks the speech model a request names: the named one, or the only one when the field is absent.
func (s *server) speechFor(name string) (*speechModel, bool) {
	s.regMu.RLock()
	defer s.regMu.RUnlock()
	if name != "" {
		sm, ok := s.speech[name]
		return sm, ok
	}
	if len(s.speech) == 1 {
		for _, sm := range s.speech {
			return sm, true
		}
	}
	return nil, false
}

// transcriptionPolicy is OpenAI's default decode policy (the Whisper reference's): the temperature ladder, the three thresholds, and conditioning on the earlier text.
func transcriptionPolicy(temperature float64) whisper.TranscribeOptions {
	o := whisper.TranscribeOptions{ConditionOnPrev: true, SkipSilence: true}
	one := func(v float64) *float64 { return &v }
	o.CompressionRatioThreshold, o.LogprobThreshold, o.NoSpeechThreshold = one(2.4), one(-1.0), one(0.6)
	if temperature > 0 {
		o.Temperatures = []float64{temperature}
	} else {
		o.Temperatures = []float64{0, 0.2, 0.4, 0.6, 0.8, 1.0}
	}
	return o
}

type transcriptionSegment struct {
	ID               int     `json:"id"`
	Seek             int     `json:"seek"`
	Start            float64 `json:"start"`
	End              float64 `json:"end"`
	Text             string  `json:"text"`
	Tokens           []int   `json:"tokens"`
	Temperature      float64 `json:"temperature"`
	AvgLogprob       float64 `json:"avg_logprob"`
	CompressionRatio float64 `json:"compression_ratio"`
	NoSpeechProb     float64 `json:"no_speech_prob"`
}

// transcriptionWord is one entry of verbose_json's words: OpenAI's TranscriptionWord.
type transcriptionWord struct {
	Word  string  `json:"word"`
	Start float64 `json:"start"`
	End   float64 `json:"end"`
}

// streamField reads stream ("true" or "false", empty is false) and, on the translations route, refuses the transcription
// fields OpenAI does not document for it (and stream itself), except chunking_strategy, which it takes as the other route does.
func streamField(form map[string][]string, v, task string) (bool, error) {
	if task == "translate" {
		for _, k := range []string{"language", "timestamp_granularities[]", "timestamp_granularities"} {
			if len(form[k]) > 0 {
				return false, errors.New(k + " is not a field of /v1/audio/translations: the text is English, and the language spoken is detected")
			}
		}
	}
	switch v {
	case "", "false":
		return false, nil
	case "true":
		if task == "translate" {
			return false, errors.New("stream is not supported on /v1/audio/translations (OpenAI documents it only for transcriptions)")
		}
		return true, nil
	}
	return false, fmt.Errorf("stream %q must be true or false", v)
}

// granularities reads timestamp_granularities[] (or the bare name): whether words and segments were asked for.
func granularities(form map[string][]string) (words, segments bool, err error) {
	for _, g := range append(form["timestamp_granularities[]"], form["timestamp_granularities"]...) {
		switch g {
		case "segment":
			segments = true
		case "word":
			words = true
		default:
			return false, false, fmt.Errorf("timestamp_granularities %q is not supported: \"segment\" or \"word\"", g)
		}
	}
	return words, segments, nil
}

// responseFormat checks response_format (empty is json) against stream, which needs json or text, and word timestamps,
// which need verbose_json, as OpenAI's do.
func responseFormat(format string, stream, words bool) (string, error) {
	if format == "" {
		format = "json"
	}
	switch {
	case !slices.Contains([]string{"json", "text", "srt", "vtt", "verbose_json"}, format):
		return "", fmt.Errorf("response_format %q is not supported: json, text, srt, vtt or verbose_json", format)
	case words && format != "verbose_json":
		return "", fmt.Errorf("timestamp_granularities word needs response_format verbose_json, as OpenAI's does, not %q", format)
	case stream && format != "json" && format != "text":
		return "", fmt.Errorf("stream needs response_format json or text, as OpenAI's does; %q does not stream", format)
	}
	return format, nil
}

// verboseWords is verbose_json's words: every segment's, in order, each without its leading space.
func verboseWords(segs []whisper.Segment) []transcriptionWord {
	ws := []transcriptionWord{}
	for _, sg := range segs {
		for _, wd := range sg.Words {
			ws = append(ws, transcriptionWord{Word: strings.TrimSpace(wd.Text), Start: wd.Start, End: wd.End})
		}
	}
	return ws
}

// srtTime and vttTime format seconds as HH:MM:SS,mmm and HH:MM:SS.mmm (hours always present).
func clock(sec float64, sep string) string {
	ms := int64(sec*1000 + 0.5)
	h, ms := ms/3600000, ms%3600000
	m, ms := ms/60000, ms%60000
	return fmt.Sprintf("%02d:%02d:%02d%s%03d", h, m, ms/1000, sep, ms%1000)
}

// handleTranscriptions is POST /v1/audio/transcriptions (OpenAI's route, multipart/form-data); the accepted fields and what is refused are in docs/completed/task-multimodal-support-2026-10.md (the transcriptions route's gate).
func (s *server) handleTranscriptions(w http.ResponseWriter, r *http.Request) {
	s.handleSpeech(w, r, "transcribe")
}

// handleTranslations is POST /v1/audio/translations: OpenAI's route, English text from speech in any language the model knows.
// Its form is the transcriptions route's without language, stream and timestamp_granularities, which OpenAI does not document
// for it and which are refused by name.
func (s *server) handleTranslations(w http.ResponseWriter, r *http.Request) {
	s.handleSpeech(w, r, "translate")
}

// resolveSpeechModel looks up the speech model named by the request (or the sole loaded one when name is empty)
// and verifies it supports task, writing the HTTP error response and returning false on failure.
func (s *server) resolveSpeechModel(w http.ResponseWriter, name, task string) (*speechModel, bool) {
	sm, ok := s.speechFor(name)
	if !ok {
		if name == "" {
			sp := s.speechNames()
			if len(sp) == 0 {
				writeErr(w, http.StatusBadRequest, "model is required: no speech models loaded")
			} else {
				writeErr(w, http.StatusBadRequest, "model is required: more than one speech model is served (served: "+strings.Join(sp, ", ")+")")
			}
		} else {
			writeErr(w, http.StatusNotFound, s.speechModelNotFoundMsg(name))
		}
		return nil, false
	}
	if task == "translate" && !sm.eng.HasTask(task) {
		writeErr(w, http.StatusBadRequest, fmt.Sprintf("speech model %q cannot translate: its checkpoint has no translate task (an English-only Whisper)", sm.name))
		return nil, false
	}
	return sm, true
}

// handleSpeech answers both speech routes; task is Whisper's task token, "transcribe" or "translate".
func (s *server) handleSpeech(w http.ResponseWriter, r *http.Request, task string) {
	form, ok := parseUpload(w, r, "the request must be multipart/form-data with a file part")
	if !ok {
		return
	}
	defer form.RemoveAll()
	val := func(k string) string {
		if v := form.Value[k]; len(v) > 0 {
			return strings.TrimSpace(v[0])
		}
		return ""
	}
	stream, err := streamField(form.Value, val("stream"), task)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	words, segmentsAsked, err := granularities(form.Value)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	format, err := responseFormat(val("response_format"), stream, words)
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	sm, ok := s.resolveSpeechModel(w, val("model"), task)
	if !ok {
		return
	}
	language := ""
	if l := val("language"); l != "" {
		if language = whisper.LanguageCode(l); language == "" || !sm.eng.HasLanguage(language) {
			writeErr(w, http.StatusBadRequest, fmt.Sprintf("language %q is not one this model knows", l))
			return
		}
	}
	temperature := 0.0
	if t := val("temperature"); t != "" {
		v, err := strconv.ParseFloat(t, 64)
		if err != nil || math.IsNaN(v) || v < 0 || v > 1 {
			writeErr(w, http.StatusBadRequest, fmt.Sprintf("temperature %q must be a number from 0 to 1", t))
			return
		}
		temperature = v
	}
	chunking, err := parseChunking(val("chunking_strategy"))
	if err != nil {
		writeErr(w, http.StatusBadRequest, err.Error())
		return
	}
	files := form.File["file"]
	if len(files) == 0 {
		writeErr(w, http.StatusBadRequest, "file is required")
		return
	}
	prompt, err := sm.eng.PromptTokens(val("prompt"))
	if err != nil {
		writeErr(w, http.StatusBadRequest, "prompt: "+err.Error())
		return
	}
	// Admission comes after the whole upload is parsed: the model it queues on is named by a form field, which multipart
	// carries anywhere in the body. The route's body cap (maxBytes) bounds what a refused request costs.
	if !sm.slots.tryAdmit() {
		w.Header().Set("Retry-After", "1")
		writeErr(w, http.StatusTooManyRequests, fmt.Sprintf("speech model %q is busy: %d transcriptions run and %d wait; retry later", sm.name, max(1, sm.slots.n), speechMaxWaiting))
		return
	}
	defer sm.slots.leave()
	fh, err := files[0].Open()
	if err != nil {
		writeErr(w, http.StatusBadRequest, "reading file: "+err.Error())
		return
	}
	raw := make([]byte, files[0].Size)
	_, err = io.ReadFull(fh, raw)
	fh.Close()
	if err != nil {
		writeErr(w, http.StatusBadRequest, "reading file: "+err.Error())
		return
	}
	wav, err := multimodal.ParseAudio(raw)
	if err != nil {
		writeErr(w, http.StatusBadRequest, "file: "+err.Error())
		return
	}
	if n := wav.Samples(); n > speechMaxSeconds*audio.WhisperSampleRate {
		writeErr(w, http.StatusBadRequest, fmt.Sprintf("the audio clip is %.1f s, over the %d s one request may carry", float64(n)/audio.WhisperSampleRate, speechMaxSeconds))
		return
	}
	samples := wav.Decode()
	opts := transcriptionPolicy(temperature)
	if chunking != nil {
		if opts.Speech, err = speechSpans(samples, chunking.vad); err != nil {
			writeErr(w, http.StatusInternalServerError, "chunking_strategy: "+err.Error())
			return
		}
		opts.SpeechGap = chunking.gap
		opts.SpeechSplit, opts.SpeechResume, opts.SpeechKeep = whisper.SpeechSplitPause, whisper.SpeechResumeLeft, whisper.SpeechKeepOver
	}
	opts.Language, opts.Task, opts.Seed, opts.Prompt, opts.Words = language, task, uint64(time.Now().UnixNano()), prompt, words
	ctx := r.Context()
	var ts *transcriptStream
	if stream {
		f, ok := w.(http.Flusher)
		if !ok {
			writeErr(w, http.StatusInternalServerError, "streaming unsupported")
			return
		}
		ts = &transcriptStream{w: w, ss: newSSEWriter(w, f), text: sm.eng.Text}
		var cancel context.CancelFunc
		ctx, cancel = ts.ss.CancelOnFail(ctx)
		defer cancel()
		opts.OnSegments = ts.segments
	}
	res, err := sm.transcribe(ctx, samples, opts)
	if ts != nil && ts.started {
		// The status line is sent: an error can only be a frame, and a client that left reads nothing.
		switch {
		case err == nil:
			ts.done(strings.TrimSpace(sm.eng.Text(res.Tokens)))
		case ctx.Err() == nil:
			sseErr(ts.ss, "transcription: "+err.Error())
		}
		return
	}
	switch {
	case err == nil:
	case errors.Is(err, whisper.ErrNoAlignmentHeads):
		writeErr(w, http.StatusBadRequest, fmt.Sprintf("speech model %q cannot time words: its generation_config.json has no alignment_heads", sm.name))
		return
	case errors.Is(err, errSpeechClosed):
		writeErr(w, http.StatusServiceUnavailable, "transcription: "+err.Error())
		return
	case r.Context().Err() != nil:
		writeErr(w, statusCancelled, "transcription cancelled: "+err.Error())
		return
	default:
		writeErr(w, http.StatusInternalServerError, "transcription: "+err.Error())
		return
	}
	segs := make([]transcriptionSegment, len(res.Segments))
	for i, sg := range res.Segments {
		segs[i] = transcriptionSegment{ID: i, Seek: sg.Seek, Start: sg.Start, End: sg.End, Text: strings.TrimSpace(sm.eng.Text(sg.Tokens)), Tokens: sg.Tokens,
			Temperature: sg.Temperature, AvgLogprob: sg.AvgLogprob, CompressionRatio: sg.CompressionRatio, NoSpeechProb: sg.NoSpeechProb}
	}
	text := strings.TrimSpace(sm.eng.Text(res.Tokens))
	if ts != nil { // a clip with no text sends no delta
		ts.done(text)
		return
	}
	switch format {
	case "text":
		w.Header().Set("Content-Type", "text/plain; charset=utf-8")
		io.WriteString(w, text+"\n")
	case "srt", "vtt":
		var b strings.Builder
		sep := ","
		if format == "vtt" {
			b.WriteString("WEBVTT\n\n")
			sep = "."
		}
		for i, sg := range segs {
			if format == "srt" {
				fmt.Fprintf(&b, "%d\n", i+1)
			}
			fmt.Fprintf(&b, "%s --> %s\n%s\n\n", clock(sg.Start, sep), clock(sg.End, sep), strings.ReplaceAll(sg.Text, "-->", "->"))
		}
		if format == "vtt" {
			w.Header().Set("Content-Type", "text/vtt; charset=utf-8")
		} else {
			w.Header().Set("Content-Type", "application/x-subrip; charset=utf-8")
		}
		io.WriteString(w, b.String())
	case "verbose_json":
		out := map[string]any{"task": task, "language": whisper.LanguageName(res.Language), "duration": float64(len(samples)) / audio.WhisperSampleRate, "text": text}
		if !words || segmentsAsked {
			out["segments"] = segs
		}
		if words {
			out["words"] = verboseWords(res.Segments)
		}
		writeJSON(w, http.StatusOK, out)
	default:
		writeJSON(w, http.StatusOK, map[string]string{"text": text})
	}
}

// transcriptStream writes stream=true's server-sent events: a transcript.text.delta as each window's segments are decoded and one
// transcript.text.done, OpenAI's shapes (docs/server.md, the speech section). Its status line goes with the first event, so an
// error before any text is still a plain JSON error.
type transcriptStream struct {
	w       http.ResponseWriter
	ss      *sseWriter
	text    func(ids []int) string
	ids     []int  // every token delivered so far
	sent    string // the text the deltas carried
	started bool
}

// segments is TranscribeOptions.OnSegments: the delta is the decoded text so far past what was sent. The text so far is the
// whole response's prefix as the final TrimSpace gives it, so trailing space and a trailing U+FFFD (a character split across
// segments) wait for the next delta.
func (t *transcriptStream) segments(segs []whisper.Segment) {
	for _, sg := range segs {
		t.ids = append(t.ids, sg.Tokens...)
	}
	cur := strings.TrimLeftFunc(t.text(t.ids), unicode.IsSpace)
	for {
		trimmed := strings.TrimSuffix(strings.TrimRightFunc(cur, unicode.IsSpace), "\uFFFD")
		if trimmed == cur {
			break
		}
		cur = trimmed
	}
	if len(cur) > len(t.sent) && strings.HasPrefix(cur, t.sent) {
		t.send(map[string]string{"type": "transcript.text.delta", "delta": cur[len(t.sent):]})
		t.sent = cur
	}
}

// done sends the rest of text as a last delta, when the deltas so far are its prefix, then transcript.text.done.
func (t *transcriptStream) done(text string) {
	if len(text) > len(t.sent) && strings.HasPrefix(text, t.sent) {
		t.send(map[string]string{"type": "transcript.text.delta", "delta": text[len(t.sent):]})
	}
	t.send(map[string]string{"type": "transcript.text.done", "text": text})
}

func (t *transcriptStream) send(v any) {
	if !t.started {
		t.started = true
		h := t.w.Header()
		h.Set("Content-Type", "text/event-stream")
		h.Set("Cache-Control", "no-cache")
		h.Set("Connection", "keep-alive")
	}
	sseSend(t.ss, v)
}
