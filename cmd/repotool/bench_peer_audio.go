package main

import (
	"bytes"
	"cmp"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"mime/multipart"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"
)

// bpaOpts configures one cross-platform ASR (Whisper or chat-audio) peer benchmark session.
type bpaOpts struct {
	Mode         string // "whisper" or "chat-audio"
	Backend      string // "cpu", "metal", "cuda"
	ModelName    string
	GoinferModel string
	PeerBin      string // whisper-server (whisper mode) or llama-server (chat-audio mode)
	PeerModel    string
	PeerMMProj   string // llama-server --mmproj for chat-audio
	ClipsDir     string
	ManifestPath string // optional JSON array of {"id","path","ref"}
	Language     string
	Prompt       string
	Engines      []string
	ABBA         int
	Ctx          int
	MaxClips     int
	OutPath      string
	now          func() time.Time // optional clock seam for deterministic unit tests; defaults to time.Now
}

type bpaClip struct {
	ID       string
	Path     string
	Ref      string
	AudioSec float64
	WAV      []byte
}

type bpaClipOut struct {
	ID   string `json:"id"`
	Text string `json:"text"`
}

// bpaArmResult holds one engine's measured ASR pass for one A B B A block.
type bpaArmResult struct {
	Engine      string         `json:"engine"`
	Block       int            `json:"block"`
	RTF         float64        `json:"rtf"`
	AudioSecs   float64        `json:"audio_secs"`
	WallSecs    float64        `json:"wall_secs"`
	WER         *float64       `json:"wer,omitempty"`
	WordErrors  int            `json:"word_errors,omitempty"`
	RefWords    int            `json:"ref_words,omitempty"`
	ColdStartMS *float64       `json:"cold_start_ms,omitempty"`
	Clips       []bpaClipOut   `json:"clips,omitempty"`
	Swap        map[string]any `json:"swap,omitempty"`
	Mem         map[string]any `json:"mem,omitempty"`
	Error       string         `json:"error,omitempty"`
}

// bpaDoc is the JSON output written by `repotool bench-peer-audio` and graded by `bench-peer-grade`.
type bpaDoc struct {
	Kind    string         `json:"kind"`
	Mode    string         `json:"mode"`
	Header  map[string]any `json:"header"`
	Cells   []bpaCell      `json:"cells"`
	Refused string         `json:"refused,omitempty"`
}

type bpaCell struct {
	Model     string         `json:"model"`
	Backend   string         `json:"backend"`
	Mode      string         `json:"mode"`
	NClips    int            `json:"n_clips"`
	AudioSecs float64        `json:"audio_secs"`
	Arms      []bpaArmResult `json:"arms"`
}

const bpWhisperPort = 8095

// bpaWAVDuration parses a RIFF/WAVE header and returns the clip duration in seconds.
func bpaWAVDuration(data []byte) (float64, error) {
	if len(data) < 44 || string(data[0:4]) != "RIFF" || string(data[8:12]) != "WAVE" {
		return 0, fmt.Errorf("not a RIFF/WAVE file")
	}
	var byteRate uint32
	var dataSize uint32
	pos := 12
	for pos+8 <= len(data) {
		id := string(data[pos : pos+4])
		sz := binary.LittleEndian.Uint32(data[pos+4 : pos+8])
		bodyStart := pos + 8
		bodyEnd := bodyStart + int(sz)
		if bodyEnd > len(data) {
			bodyEnd = len(data)
		}
		switch id {
		case "fmt ":
			if bodyEnd-bodyStart >= 12 {
				byteRate = binary.LittleEndian.Uint32(data[bodyStart+8 : bodyStart+12])
			}
		case "data":
			dataSize = uint32(bodyEnd - bodyStart)
		}
		pos = bodyStart + int(sz)
		if sz%2 == 1 {
			pos++
		}
	}
	if byteRate == 0 || dataSize == 0 {
		return 0, fmt.Errorf("WAV missing fmt byteRate or data chunk")
	}
	return float64(dataSize) / float64(byteRate), nil
}

// bpaNormWords normalizes a transcript for WER: lowercase, strip punctuation, split on whitespace.
func bpaNormWords(s string) []string {
	var b strings.Builder
	for _, r := range strings.ToLower(s) {
		if unicode.IsLetter(r) || unicode.IsDigit(r) || r == '\'' {
			b.WriteRune(r)
		} else {
			b.WriteByte(' ')
		}
	}
	return strings.Fields(b.String())
}

// bpaWordEditDistance computes the Levenshtein edit distance between two word sequences.
func bpaWordEditDistance(ref, hyp []string) int {
	if len(ref) == 0 {
		return len(hyp)
	}
	if len(hyp) == 0 {
		return len(ref)
	}
	prev := make([]int, len(hyp)+1)
	cur := make([]int, len(hyp)+1)
	for j := range prev {
		prev[j] = j
	}
	for i, rw := range ref {
		cur[0] = i + 1
		for j, hw := range hyp {
			cost := 1
			if rw == hw {
				cost = 0
			}
			cur[j+1] = min(prev[j+1]+1, min(cur[j]+1, prev[j]+cost))
		}
		prev, cur = cur, prev
	}
	return prev[len(hyp)]
}

func bpaPostWhisper(client *http.Client, url, filename string, wav []byte, language string) (string, error) {
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)
	fw, err := mw.CreateFormFile("file", filename)
	if err != nil {
		return "", err
	}
	if _, err := fw.Write(wav); err != nil {
		return "", err
	}
	_ = mw.WriteField("model", "bench")
	_ = mw.WriteField("temperature", "0")
	_ = mw.WriteField("response_format", "json")
	if language != "" {
		_ = mw.WriteField("language", language)
	}
	if err := mw.Close(); err != nil {
		return "", err
	}
	resp, err := client.Post(url, mw.FormDataContentType(), &buf)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	var doc struct {
		Text string `json:"text"`
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		return "", err
	}
	return strings.TrimSpace(doc.Text), nil
}

func bpaPostChatAudio(client *http.Client, url, prompt string, wav []byte) (string, error) {
	b64 := base64.StdEncoding.EncodeToString(wav)
	payload := map[string]any{
		"model":       "bench",
		"stream":      false,
		"temperature": 0.0,
		"seed":        1,
		"messages": []map[string]any{{
			"role": "user",
			"content": []map[string]any{
				{"type": "input_audio", "input_audio": map[string]any{"data": b64, "format": "wav"}},
				{"type": "text", "text": cmp.Or(prompt, "Transcribe the audio.")},
			},
		}},
	}
	body, err := bpePostJSON(client, url, payload)
	if err != nil {
		return "", err
	}
	var doc struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(body, &doc); err != nil {
		return "", err
	}
	if len(doc.Choices) == 0 {
		return "", fmt.Errorf("chat-audio returned no choices")
	}
	return strings.TrimSpace(doc.Choices[0].Message.Content), nil
}

// bpaMeasureEndpoint runs one warmup clip then times every clip in clips sequentially, returning RTF, WER, and transcripts.
func bpaMeasureEndpoint(client *http.Client, opts bpaOpts, engine, url string, clips []bpaClip, block int, startTime time.Time, mem *bpMemWatch) bpaArmResult {
	res := bpaArmResult{Engine: engine, Block: block}
	if len(clips) == 0 {
		res.Error = "no audio clips provided"
		return res
	}
	send := func(c bpaClip) (string, error) {
		if opts.Mode == "chat-audio" {
			return bpaPostChatAudio(client, url, opts.Prompt, c.WAV)
		}
		return bpaPostWhisper(client, url, filepath.Base(c.Path), c.WAV, opts.Language)
	}

	now := opts.now
	if now == nil {
		now = time.Now
	}

	if _, err := send(clips[0]); err != nil {
		res.Error = fmt.Sprintf("warmup failed: %v", err)
		return res
	}
	cs := bpgRound(now().Sub(startTime).Seconds()*1000, 1)
	res.ColdStartMS = &cs
	if mem != nil {
		mem.Measure()
	}

	var totalAudio, totalWall float64
	var totalErrs, totalRefWords int
	hasRefs := false
	for _, c := range clips {
		t0 := now()
		txt, err := send(c)
		if err != nil {
			res.Error = fmt.Sprintf("clip %s: %v", c.ID, err)
			return res
		}
		dt := now().Sub(t0).Seconds()
		if dt <= 0 {
			dt = 1e-6
		}
		totalAudio += c.AudioSec
		totalWall += dt
		res.Clips = append(res.Clips, bpaClipOut{ID: c.ID, Text: txt})
		if c.Ref != "" {
			hasRefs = true
			rw := bpaNormWords(c.Ref)
			hw := bpaNormWords(txt)
			totalRefWords += len(rw)
			totalErrs += bpaWordEditDistance(rw, hw)
		}
		if mem != nil {
			mem.Mark()
		}
	}
	res.AudioSecs = bpgRound(totalAudio, 2)
	res.WallSecs = bpgRound(totalWall, 3)
	if totalWall > 0 {
		res.RTF = bpgRound(totalAudio/totalWall, 3)
	}
	if hasRefs && totalRefWords > 0 {
		w := bpgRound(float64(totalErrs)/float64(totalRefWords), 4)
		res.WER = &w
		res.WordErrors = totalErrs
		res.RefWords = totalRefWords
	}
	return res
}

func bpaLoadClips(manifestPath, clipsDir string, maxClips int) ([]bpaClip, error) {
	type manifestEntry struct {
		ID   string `json:"id"`
		Path string `json:"path"`
		Ref  string `json:"ref"`
	}
	var entries []manifestEntry
	if manifestPath != "" {
		raw, err := os.ReadFile(manifestPath)
		if err != nil {
			return nil, err
		}
		if err := json.Unmarshal(raw, &entries); err != nil {
			return nil, fmt.Errorf("parse manifest %s: %w", manifestPath, err)
		}
		base := filepath.Dir(manifestPath)
		for i := range entries {
			if !filepath.IsAbs(entries[i].Path) {
				entries[i].Path = filepath.Join(base, entries[i].Path)
			}
			if entries[i].ID == "" {
				entries[i].ID = strings.TrimSuffix(filepath.Base(entries[i].Path), filepath.Ext(entries[i].Path))
			}
		}
	} else {
		matches, err := filepath.Glob(filepath.Join(clipsDir, "*.wav"))
		if err != nil {
			return nil, err
		}
		slices.Sort(matches)
		for _, m := range matches {
			entries = append(entries, manifestEntry{
				ID:   strings.TrimSuffix(filepath.Base(m), filepath.Ext(m)),
				Path: m,
			})
		}
	}
	if maxClips > 0 && len(entries) > maxClips {
		entries = entries[:maxClips]
	}
	clips := make([]bpaClip, 0, len(entries))
	for _, e := range entries {
		wav, err := os.ReadFile(e.Path)
		if err != nil {
			return nil, err
		}
		dur, err := bpaWAVDuration(wav)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", e.Path, err)
		}
		clips = append(clips, bpaClip{ID: e.ID, Path: e.Path, Ref: e.Ref, AudioSec: dur, WAV: wav})
	}
	return clips, nil
}

func bpaRunArm(cfg *bpConfig, active *bpActiveProc, opts bpaOpts, clips []bpaClip, engine string, block int) bpaArmResult {
	tCell := time.Now()
	swap := cfg.swapWatch()
	var cmd *exec.Cmd
	var mem *bpMemWatch
	defer func() {
		swap.Stop()
		if mem != nil {
			mem.Stop()
		}
		if cmd != nil {
			bpStopProc(cmd, 30*time.Second, cfg.StopSettle)
			active.Set(nil)
		}
	}()

	var port int
	var url string
	switch engine {
	case "goinfer":
		bin := cfg.Serve[opts.Backend]
		if bin == "" {
			return bpaArmResult{Engine: engine, Block: block, Error: fmt.Sprintf("no goinfer serve binary for backend %q", opts.Backend)}
		}
		args := []string{
			"-model", "bench=" + opts.GoinferModel,
			"-backend", opts.Backend,
			"-addr", fmt.Sprintf("127.0.0.1:%d", bpGPort),
		}
		if opts.Mode == "chat-audio" {
			args = append(args, "-ctx", strconv.Itoa(opts.Ctx))
			url = fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", bpGPort)
		} else {
			url = fmt.Sprintf("http://127.0.0.1:%d/v1/audio/transcriptions", bpGPort)
		}
		cmd = exec.Command(bin, args...)
		port = bpGPort
	case "whispercpp":
		bin := cmp.Or(opts.PeerBin, "whisper-server")
		modelPath := cmp.Or(opts.PeerModel, opts.GoinferModel)
		args := []string{
			"-m", modelPath,
			"--host", "127.0.0.1",
			"--port", strconv.Itoa(bpWhisperPort),
			"--inference-path", "/v1/audio/transcriptions",
		}
		if opts.Backend == "cpu" {
			args = append(args, "--no-gpu")
		}
		cmd = exec.Command(bin, args...)
		port = bpWhisperPort
		url = fmt.Sprintf("http://127.0.0.1:%d/v1/audio/transcriptions", bpWhisperPort)
	case "llamacpp":
		bin := cmp.Or(opts.PeerBin, cfg.Llamacpp)
		modelPath := cmp.Or(opts.PeerModel, opts.GoinferModel)
		ngl := "99"
		if opts.Backend == "cpu" {
			ngl = "0"
		}
		args := []string{
			"-m", modelPath,
			"--host", "127.0.0.1",
			"--port", strconv.Itoa(bpLPort),
			"-c", strconv.Itoa(opts.Ctx),
			"-ngl", ngl,
		}
		if opts.PeerMMProj != "" {
			args = append(args, "--mmproj", opts.PeerMMProj)
		}
		cmd = exec.Command(bin, args...)
		port = bpLPort
		url = fmt.Sprintf("http://127.0.0.1:%d/v1/chat/completions", bpLPort)
	default:
		return bpaArmResult{Engine: engine, Block: block, Error: fmt.Sprintf("unsupported engine %q", engine)}
	}

	bpSetProcGroup(cmd)
	if err := cmd.Start(); err != nil {
		cmd = nil
		return bpaArmResult{Engine: engine, Block: block, Error: err.Error()}
	}
	active.Set(cmd)
	swap.Start(cmd.Process.Pid)
	mem = newBPMemWatch(cfg.memSource(opts.Backend), cmd.Process.Pid).Start()

	loadTimeout := time.Duration(cfg.LoadTimeoutS) * time.Second
	ready := bpWaitPort(port, loadTimeout)
	if ready && engine == "llamacpp" {
		ready = bpWaitLlamaCppReady(port, loadTimeout)
	}
	if !ready {
		st := swap.Stop()
		return bpaArmResult{Engine: engine, Block: block, Swap: st, Error: "server did not come up"}
	}

	client := &http.Client{Timeout: 300 * time.Second}
	res := bpaMeasureEndpoint(client, opts, engine, url, clips, block, tCell, mem)
	res.Mem = mem.Finish()
	var void string
	if res.Swap, void = bpStopSwapWatch(swap, res.Mem); void != "" && res.Error == "" {
		res.Error = void
	}
	return res
}

func runBenchPeerAudio(args []string) int {
	fs := flag.NewFlagSet("bench-peer-audio", flag.ContinueOnError)
	mode := fs.String("mode", "whisper", "mode: whisper (/v1/audio/transcriptions) or chat-audio (/v1/chat/completions)")
	backend := fs.String("backend", "metal", "backend: cpu, metal, or cuda")
	modelName := fs.String("model-name", "", "short model label for results (default: basename of -model)")
	goinferModel := fs.String("model", "", "checkpoint path for goinfer (required)")
	peerBin := fs.String("peer-bin", "", "peer server binary (default: whisper-server or llama-server)")
	peerModel := fs.String("peer-model", "", "checkpoint path for peer (default: -model)")
	peerMMProj := fs.String("peer-mmproj", "", "optional mmproj path for llama-server in chat-audio mode")
	clipsDir := fs.String("clips-dir", "", "directory of .wav clips")
	manifestPath := fs.String("manifest", "", "JSON manifest of [{\"id\",\"path\",\"ref\"}] clips")
	language := fs.String("language", "en", "language code for whisper mode")
	prompt := fs.String("prompt", "Transcribe the audio.", "text prompt for chat-audio mode")
	engines := fs.String("engines", "", "comma-separated engines (default: goinfer,whispercpp or goinfer,llamacpp)")
	abba := fs.Int("abba", 2, "number of A B B A blocks (passes per engine)")
	ctxSize := fs.Int("ctx", 4096, "context length for chat-audio mode")
	maxClips := fs.Int("max-clips", 0, "optional cap on number of clips (0 = all)")
	outPath := fs.String("out", "", "output JSON path (required)")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *mode != "whisper" && *mode != "chat-audio" {
		fmt.Fprintf(os.Stderr, "bench-peer-audio: -mode must be whisper or chat-audio, got %q\n", *mode)
		return 2
	}
	if *goinferModel == "" || (*clipsDir == "" && *manifestPath == "") || *outPath == "" {
		fmt.Fprintln(os.Stderr, "usage: repotool bench-peer-audio -model <path> (-clips-dir <dir> | -manifest <file>) -out <file.json> [flags]")
		return 2
	}
	checkPaths := []string{bpExpandHome(*goinferModel)}
	for _, p := range []string{*peerModel, *peerMMProj} {
		if p != "" {
			checkPaths = append(checkPaths, bpExpandHome(p))
		}
	}
	if err := bpCheckBenchDisk(checkPaths); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}

	clips, err := bpaLoadClips(bpExpandHome(*manifestPath), bpExpandHome(*clipsDir), *maxClips)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	if len(clips) == 0 {
		fmt.Fprintln(os.Stderr, "bench-peer-audio: no .wav clips found")
		return 1
	}

	label := "bench-peer-audio " + strings.Join(args, " ")
	release, err := tlHoldExclusive(label, bpEnvFloat("BENCH_LOCK_WAIT", 0))
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return tlBusyRC
	}
	defer release()

	active := &bpActiveProc{}
	unsub := bpInstallTermSignals(func(_ os.Signal) {
		active.StopNow()
		release()
		os.Exit(143)
	})
	defer unsub()

	cfg, err := bpLoadConfig(*outPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}

	engStr := *engines
	if engStr == "" {
		if *mode == "chat-audio" {
			engStr = "goinfer,llamacpp"
		} else {
			engStr = "goinfer,whispercpp"
		}
	}
	var engList []string
	for e := range strings.SplitSeq(engStr, ",") {
		if t := strings.TrimSpace(e); t != "" {
			engList = append(engList, t)
		}
	}
	opts := bpaOpts{
		Mode:         *mode,
		Backend:      *backend,
		ModelName:    cmp.Or(*modelName, filepath.Base(bpExpandHome(*goinferModel))),
		GoinferModel: bpExpandHome(*goinferModel),
		PeerBin:      bpExpandHome(*peerBin),
		PeerModel:    bpExpandHome(*peerModel),
		PeerMMProj:   bpExpandHome(*peerMMProj),
		ClipsDir:     bpExpandHome(*clipsDir),
		ManifestPath: bpExpandHome(*manifestPath),
		Language:     *language,
		Prompt:       *prompt,
		Engines:      engList,
		ABBA:         max(1, *abba),
		Ctx:          max(512, *ctxSize),
		MaxClips:     *maxClips,
		OutPath:      *outPath,
	}

	var totalAudio float64
	for _, c := range clips {
		totalAudio += c.AudioSec
	}

	var arms []bpaArmResult
	for b := range opts.ABBA {
		order := slices.Clone(opts.Engines)
		if b%2 == 1 {
			slices.Reverse(order)
		}
		for _, eng := range order {
			arms = append(arms, bpaRunArm(cfg, active, opts, clips, eng, b))
		}
	}

	doc := bpaDoc{
		Kind: "bench-peer-audio",
		Mode: opts.Mode,
		Header: map[string]any{
			"backend": opts.Backend,
			"mode":    opts.Mode,
			"date":    time.Now().UTC().Format(time.RFC3339),
			"abba":    opts.ABBA,
			"n_clips": len(clips),
		},
		Cells: []bpaCell{{
			Model:     opts.ModelName,
			Backend:   opts.Backend,
			Mode:      opts.Mode,
			NClips:    len(clips),
			AudioSecs: bpgRound(totalAudio, 2),
			Arms:      arms,
		}},
	}
	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	raw, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	if err := os.WriteFile(*outPath, raw, 0o644); err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	fmt.Printf("wrote %s\n", *outPath)
	return 0
}
