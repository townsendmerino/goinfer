//go:build cuda && goinfer_testhooks

package cuda

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	gc "github.com/eitamring/gocudrv/cuda"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/audioturntest"
	"github.com/townsendmerino/goinfer/internal/runtime/vad"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper/whisperclips"
	"github.com/townsendmerino/goinfer/internal/testassets"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/multimodal"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// TestAudioTowerClose_leavesTheOtherModelsServing: closing Voxtral's device tower, as serve's unload does, releases that tower
// only. A Whisper tower and a resident decoder on the same card go on producing exactly what they produced before it. Each
// tower makes its own Device (newTowerOps), whose release frees its own allocations and drops one retain of the primary
// context (cuDevicePrimaryCtxRelease, never a reset); the resident holds its own Device.
func TestAudioTowerClose_leavesTheOtherModelsServing(t *testing.T) {
	vox, err := audio.LoadVoxtralAudio("../../testdata/voxtral-tiny")
	if err != nil {
		t.Skipf("no tiny Voxtral fixture: %v", err)
	}
	defer vox.Close()
	wsp, err := audio.LoadWhisperEncoder("../../testdata/whisper-tiny-rand")
	if err != nil {
		t.Skipf("no tiny Whisper fixture: %v", err)
	}
	defer wsp.Close()
	m, err := decoder.Load("../../testdata/llama-tiny", decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Skipf("no CUDA load: %v", err)
	}
	defer m.Close()
	if m.ResidentForwardForTest() == nil {
		t.Skip("the decoder did not go resident on this device")
	}
	generate := func() []int {
		out, g := m.Generate(context.Background(), []int{1, 2, 3}, 8, decoder.SamplingParams{})
		var ids []int
		for id := range out {
			ids = append(ids, id)
		}
		if err := g.Err(); err != nil || len(ids) == 0 {
			t.Fatalf("resident generation: %d tokens, err %v", len(ids), err)
		}
		return ids
	}
	before := generate()

	tv, err := newAudioTower(vox.Enc)
	if err != nil {
		t.Skipf("no CUDA device for the audio towers: %v", err)
	}
	tw, err := newAudioTower(wsp)
	if err != nil {
		t.Fatal(err)
	}
	defer tw.Close()
	if _, err := tv.Forward(audioRandFeats(vox.Enc.Cfg.MelBins, 5)); err != nil {
		t.Fatal(err)
	}
	fw := audioRandFeats(wsp.Cfg.MelBins, 6)
	want, err := tw.Forward(fw)
	if err != nil {
		t.Fatal(err)
	}

	if err := tv.Close(); err != nil {
		t.Fatalf("closing Voxtral's tower: %v", err)
	}
	got, err := tw.Forward(fw)
	if err != nil || !slices.Equal(got, want) {
		t.Errorf("the Whisper tower after Voxtral's closed: err %v, output identical %v", err, slices.Equal(got, want))
	}
	if after := generate(); !slices.Equal(after, before) {
		t.Errorf("the resident decoder after Voxtral's tower closed: %v, before %v", after, before)
	}
}

// TestQwenASR_cudaLayersMatchTheCPU holds Qwen3-ASR-0.6B's encoder (~/models/qwen3-asr-0.6b; never the archive) with its layer
// stack on CUDA to the CPU encoder, at the Gemma 4 audio tower's bar: every audio token at cosine >= 0.9999 (0.999-0.9999
// parked), on the three EmbeddingGemma 2 clips, the LibriSpeech clip and the three spliced into one 16 s clip so the attention
// windows bind. Then the LibriSpeech clip's greedy transcription through the decoder is the same token for token with either
// encoder, and transcribes the clip. Times are exploratory. Heavy (testgate.RequireHeavy).
func TestQwenASR_cudaLayersMatchTheCPU(t *testing.T) {
	testgate.RequireHeavy(t)
	home, _ := os.UserHomeDir()
	dir := filepath.Join(home, "models", "qwen3-asr-0.6b")
	enc, err := audio.LoadQwenASREncoder(dir)
	if err != nil {
		t.Skipf("no Qwen3-ASR checkpoint: %v", err)
	}
	defer enc.Close()
	wav := func(name string) []float32 {
		raw, err := os.ReadFile(filepath.Join("../../testdata", name))
		if err != nil {
			t.Fatal(err)
		}
		s, err := multimodal.DecodeWAV(raw)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	names := []string{"embeddinggemma2-audio/short.wav", "embeddinggemma2-audio/mid.wav", "embeddinggemma2-audio/long.wav", "speech/librispeech-1272-128104-0000.wav"}
	clips := map[string][]float32{}
	for _, n := range names {
		clips[n] = wav(n)
	}
	const spliced = "long + librispeech + mid, spliced"
	clips[spliced] = slices.Concat(clips[names[2]], clips[names[3]], clips[names[1]])
	names = append(names, spliced)
	type run struct {
		emb []float32
		n   int
		dt  time.Duration
	}
	forward := func(s []float32) run {
		f, err := audio.QwenASRFeatures(s)
		if err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		emb, n, err := enc.Forward(f.Data, f.T, f.Valid)
		if err != nil {
			t.Fatal(err)
		}
		return run{emb, n, time.Since(t0)}
	}
	cpu := map[string]run{}
	for _, n := range names {
		cpu[n] = forward(clips[n])
	}
	dev, err := multimodal.UseQwenASRDevice("cuda", enc)
	if err != nil {
		t.Fatalf("the CUDA layers: %v", err)
	}
	defer dev.Close()
	fmt.Fprintf(os.Stderr, "[IS-B5] qwen3-asr-0.6b: layer weights on the device %d bytes\n", dev.(interface{ WeightBytes() int64 }).WeightBytes())
	gpuRuns := map[string]run{}
	for _, n := range names {
		g, c := forward(clips[n]), cpu[n]
		gpuRuns[n] = g
		if g.n != c.n {
			t.Fatalf("%s: %d audio tokens on the device, %d on the CPU", n, g.n, c.n)
		}
		d := enc.Cfg.OutputDim
		worst := 1.0
		for r := range c.n {
			a, b := g.emb[r*d:(r+1)*d], c.emb[r*d:(r+1)*d]
			var dot, na, nb float64
			for i := range a {
				dot += float64(a[i]) * float64(b[i])
				na += float64(a[i]) * float64(a[i])
				nb += float64(b[i]) * float64(b[i])
			}
			worst = min(worst, dot/math.Sqrt(na*nb))
		}
		fmt.Fprintf(os.Stderr, "[IS-B5] qwen3-asr-0.6b %-42s %3d audio tokens: worst cosine %.9f; encoder with CUDA layers %s, CPU %s (exploratory)\n",
			n, c.n, worst, g.dt.Round(time.Millisecond), c.dt.Round(time.Millisecond))
		switch {
		case worst < 0.999:
			t.Errorf("%s: worst cosine %.9f under 0.999 (FAIL)", n, worst)
		case worst < 0.9999:
			t.Errorf("%s: worst cosine %.9f in 0.999-0.9999 (parked)", n, worst)
		}
	}

	m, err := decoder.Load(dir, decoder.Options{Backend: "cuda"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	tk, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	transcribe := func(r run) ([]int, string) {
		ids, pos, err := multimodal.QwenASRPrompt(tk, "", r.n, "")
		if err != nil {
			t.Fatal(err)
		}
		ch, g := m.GenerateAudio(context.Background(), ids, pos, r.n, func() ([]float32, error) { return r.emb, nil }, 64, decoder.SamplingParams{})
		var got []int
		for id := range ch {
			got = append(got, id)
		}
		if err := g.Err(); err != nil {
			t.Fatal(err)
		}
		text, _ := tk.Decode(got)
		return got, text
	}
	libri := names[3]
	ci, ct := transcribe(cpu[libri])
	gi, gt := transcribe(gpuRuns[libri])
	fmt.Fprintf(os.Stderr, "[IS-B5] qwen3-asr-0.6b transcription, CPU encoder  (%d tokens): %q\n", len(ci), ct)
	fmt.Fprintf(os.Stderr, "[IS-B5] qwen3-asr-0.6b transcription, CUDA layers (%d tokens): %q\n", len(gi), gt)
	if !slices.Equal(gi, ci) {
		t.Errorf("the transcription with the CUDA layers differs from the CPU encoder's")
	}
	if l := strings.ToLower(gt); !strings.Contains(l, "quilter") || !strings.Contains(l, "apostle") {
		t.Errorf("the transcription %q does not transcribe the clip", gt)
	}
}

// TestWhisperCheckpoints_clipsOnDevice is G-S14t5's gate with the decoder on the device too (IS-B3's G-B3b): large-v3-turbo's
// encoder and decoder attached to CUDA the way serve attaches them, over the 73 LibriSpeech clips, against the committed
// transformers float32 arm and the bars of whisperclips' CPU test. The weights are f16 where the device runs gemm_f16_tc80
// (compute 8.0 or newer) and float32 otherwise; the log's placement line says which ran.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags 'cuda goinfer_testhooks' . -run TestWhisperCheckpoints_clipsOnDevice -v -timeout 60m
func TestWhisperCheckpoints_clipsOnDevice(t *testing.T) {
	testgate.RequireHeavy(t)
	lookup := func(env string) string {
		p, err := testassets.Lookup(env)
		if errors.Is(err, testassets.ErrRegistryUnreadable) {
			t.Fatalf("asset %s: %v", env, err)
		}
		if err != nil {
			t.Skipf("%s asset %s: %v: nothing was compared (a skip, not a pass)", testgate.SkipAsset, env, err)
		}
		return p
	}
	const name = "whisper-large-v3-turbo"
	ref, err := whisperclips.Load("../../internal/runtime/whisper/whisperclips/testdata/" + name + ".json")
	if err != nil {
		t.Fatal(err)
	}
	dir, data := lookup("GOINFER_WHISPER_LARGE_V3_TURBO"), lookup("GOINFER_WHISPER_CLIPS")
	refs, err := whisperclips.Refs(data)
	if err != nil {
		t.Fatal(err)
	}
	tr, err := whisper.LoadTranscriber(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	enc, err := multimodal.UseWhisperDevice("cuda", tr.Enc)
	if err != nil {
		t.Skipf("%s the CUDA Whisper encoder declined: %v: nothing was compared (a skip, not a pass)", testgate.SkipDevice, err)
	}
	defer enc.Close() // a device attached to the encoder stays the caller's to close (Transcriber.Close)
	if ok, err := tr.Dec.UseDevice("cuda"); !ok || err != nil {
		t.Fatalf("the encoder is on the device but the decoder is not (registered %v): %v", ok, err)
	}
	encOn := "?"
	if p, ok := enc.(interface{ Placement() string }); ok {
		encOn = p.Placement()
	}
	t.Logf("encoder on the device: %s; decoder: %s", encOn, tr.Dec.DevicePlacement())
	got, err := whisperclips.Transcribe(tr, data, refs, name+" cuda", os.Stderr)
	if err != nil {
		t.Fatal(err)
	}
	g := whisperclips.Compare(refs, ref, got)
	t.Logf("%s on CUDA: %s", name, g)
	if !g.Pass() {
		t.Errorf("%s on CUDA fails G-S14f3's bars", name)
	}
}

var (
	heldoutModel    = flag.String("vadheldout.model", "", "TestVAD_heldoutArms: the Whisper checkpoint directory")
	heldoutManifest = flag.String("vadheldout.manifest", "", "TestVAD_heldoutArms: the inputs, one JSON object a line (build_sets.py)")
	heldoutArms     = flag.String("vadheldout.arms", "off,on", "TestVAD_heldoutArms: the arms, each of off, on, joined (on, every span in one part), stop (on, never going on after an early stop) and nocond (on, without the earlier text)")
	heldoutOut      = flag.String("vadheldout.out", "", "TestVAD_heldoutArms: the transcripts, one JSON object a line")
)

// heldoutItem is one input: one clip, then GapS seconds of zeros or of white noise at amplitude Amp, then the second clip if
// there is one.
type heldoutItem struct {
	Name string   `json:"name"`
	Wavs []string `json:"wavs"`
	GapS int      `json:"gap_s"`
	Amp  float32  `json:"amp"`
	Seed uint32   `json:"seed"`
}

type heldoutSeg struct {
	Start float64 `json:"start"`
	End   float64 `json:"end"`
	Text  string  `json:"text"`
	Ids   []int   `json:"ids"`
}

// heldoutRow is one arm's transcript of one input.
type heldoutRow struct {
	Name     string       `json:"name"`
	Arm      string       `json:"arm"`
	Text     string       `json:"text"`
	Language string       `json:"language"` // the token, "<|en|>"
	Segments []heldoutSeg `json:"segments"`
	Spans    []vad.Span   `json:"spans,omitempty"`
	Windows  []heldoutWin `json:"windows"`
	Ms       int64        `json:"ms"` // the transcription's wall time, the VAD's left out: exploratory
}

// heldoutWin is one window of the long-form loop; Attempts 0 is one the silence guard passed over.
type heldoutWin struct {
	Seek     int     `json:"seek"`
	Attempts int     `json:"attempts"`
	Skipped  bool    `json:"skipped,omitempty"`
	Prompt   int     `json:"prompt"`
	Logprob  float64 `json:"logprob"`
	NoSpeech float64 `json:"no_speech"`
}

// samples builds it's audio. The noise is uniform in [-Amp, Amp] from the LCG x = x*1664525 + 1013904223.
func (it heldoutItem) samples(t *testing.T) []float32 {
	var out []float32
	for i, p := range it.Wavs {
		if i == 1 {
			out = append(out, it.gap()...)
		}
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		x, err := multimodal.DecodeWAVAnyRate(b)
		if err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		out = append(out, x...)
	}
	if len(it.Wavs) == 1 {
		out = append(out, it.gap()...)
	}
	return out
}

func (it heldoutItem) gap() []float32 {
	g := make([]float32, it.GapS*whisper.SampleRate)
	x := it.Seed
	for i := range g {
		x = x*1664525 + 1013904223
		g[i] = (float32(x>>8)/float32(1<<24)*2 - 1) * it.Amp
	}
	return g
}

// TestVAD_heldoutArms runs the arms of a held-out VAD check (docs/measurements/is-c1-vad-resume-2026-12/REGISTRATION.md) over a manifest's
// inputs, with Whisper's encoder and decoder both on the device, and writes every transcript for grade.py there. It grades
// nothing. A device that declines fails the test: no input is ever transcribed on the CPU. run.sh there is the caller.
func TestVAD_heldoutArms(t *testing.T) {
	testgate.RequireHeavy(t)
	if *heldoutModel == "" || *heldoutManifest == "" || *heldoutOut == "" {
		t.Skipf("%s -vadheldout.model, .manifest and .out are needed: nothing was run (a skip, not a pass)", testgate.SkipAsset)
	}
	tr, err := whisper.LoadTranscriber(*heldoutModel)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	enc, err := multimodal.UseWhisperDevice("cuda", tr.Enc)
	if err != nil {
		t.Fatalf("DEVICE DECLINED, encoder: %v", err)
	}
	defer enc.Close()
	if ok, err := tr.Dec.UseDevice("cuda"); !ok || err != nil {
		t.Fatalf("DEVICE DECLINED, decoder (registered %v): %v", ok, err)
	}
	encOn := "cuda"
	if p, ok := enc.(interface{ Placement() string }); ok {
		encOn = p.Placement()
	}
	t.Logf("%s: encoder on cuda (%s), decoder on cuda (%s)", filepath.Base(*heldoutModel), encOn, tr.Dec.DevicePlacement())

	m, err := vad.Load()
	if err != nil {
		t.Fatal(err)
	}
	in, err := os.Open(*heldoutManifest)
	if err != nil {
		t.Fatal(err)
	}
	defer in.Close()
	out, err := os.Create(*heldoutOut)
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	rows := json.NewEncoder(out)
	one := func(v float64) *float64 { return &v }
	arms := strings.Split(*heldoutArms, ",")
	for _, a := range arms {
		if !slices.Contains([]string{"off", "on", "joined", "stop", "nocond"}, a) {
			t.Fatalf("-vadheldout.arms: no arm %q", a)
		}
	}
	n, audio, t0 := 0, 0.0, time.Now()
	sc := bufio.NewScanner(in)
	for sc.Scan() {
		var it heldoutItem
		if err := json.Unmarshal(sc.Bytes(), &it); err != nil {
			t.Fatal(err)
		}
		x := it.samples(t)
		for _, arm := range arms {
			o := whisper.TranscribeOptions{Task: "transcribe", ConditionOnPrev: true, SkipSilence: true, Temperatures: []float64{0, 0.2, 0.4, 0.6, 0.8, 1.0},
				CompressionRatioThreshold: one(2.4), LogprobThreshold: one(-1), NoSpeechThreshold: one(0.6)}
			row := heldoutRow{Name: it.Name, Arm: arm, Segments: []heldoutSeg{}}
			if arm != "off" {
				o.Speech, o.SpeechGap, o.SpeechSplit, o.SpeechResume, o.SpeechKeep = []whisper.Span{}, whisper.SampleRate, whisper.SpeechSplitPause, whisper.SpeechResumeLeft, whisper.SpeechKeepOver
				switch arm {
				case "joined":
					o.SpeechSplit = 0
				case "stop":
					o.SpeechResume = 0
				}
				o.ConditionOnPrev = arm != "nocond"
				row.Spans = vad.Segments(m.Probs(x), len(x), vad.Params{SpeechPadMs: 300})
				for _, s := range row.Spans {
					o.Speech = append(o.Speech, whisper.Span{Start: s.Start, End: s.End})
				}
			}
			start := time.Now()
			r, err := tr.TranscribeWith(x, o)
			if err != nil {
				t.Fatalf("%s, %s: %v", it.Name, arm, err)
			}
			row.Ms = time.Since(start).Milliseconds()
			for _, w := range r.Windows {
				row.Windows = append(row.Windows, heldoutWin{w.Seek, len(w.Attempts), w.Skipped, w.PromptLen, w.AvgLogprob, w.NoSpeechProb})
			}
			row.Text, row.Language = strings.TrimSpace(tr.Text(r.Tokens)), r.Language
			for _, s := range r.Segments {
				row.Segments = append(row.Segments, heldoutSeg{s.Start, s.End, strings.TrimSpace(tr.Text(s.Tokens)), s.Tokens})
			}
			if err := rows.Encode(row); err != nil {
				t.Fatal(err)
			}
		}
		n, audio = n+1, audio+float64(len(x))/whisper.SampleRate
		if n%20 == 0 {
			fmt.Fprintf(os.Stderr, "[%6.0fs] %d inputs, %.0f s of audio, every arm\n", time.Since(t0).Seconds(), n, audio)
		}
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	t.Logf("%d inputs, %.0f s of audio, every arm, in %.0f s", n, audio, time.Since(t0).Seconds())
}

// TestAudioTurn_resident: the tiny speech decoders' audio turns run on this backend's resident (audioturntest.Run), at the bar
// the Gemma 4 image rows meet.
func TestAudioTurn_resident(t *testing.T) {
	if err := gc.Init(); err != nil {
		t.Skipf("cuInit: %v", err)
	}
	if _, err := gc.GetDevice(0); err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	audioturntest.Run(t, "cuda", "int4", eModelImageMinCos)
}

// audioPrompt is one clip's prompt for a real checkpoint: the ids, the clip's rows at [pos, pos+n), and their embeddings.
type audioPrompt struct {
	name   string
	ids    []int
	pos, n int
	emb    []float32
	encode func(string) ([]int, error) // the checkpoint's tokenizer, for a text control
}

// realAudioModel is a speech checkpoint under ~/models, how many clips its logits gate takes, and its prompts from the CPU encoder.
type realAudioModel struct {
	dir   string
	clips int
	build func(t *testing.T, dir string, paths []string) []audioPrompt
}

// realAudioModels are the two speech decoders that answer in a chat turn.
func realAudioModels(t *testing.T) []realAudioModel {
	samples := func(path string) []float32 {
		raw, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		s, err := multimodal.DecodeWAV(raw)
		if err != nil {
			t.Fatal(err)
		}
		return s
	}
	return []realAudioModel{
		{"qwen3-asr-0.6b", 10, func(t *testing.T, dir string, paths []string) (out []audioPrompt) {
			enc, err := audio.LoadQwenASREncoder(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer enc.Close()
			tk, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
			if err != nil {
				t.Fatal(err)
			}
			for _, p := range paths {
				f, err := audio.QwenASRFeatures(samples(p))
				if err != nil {
					t.Fatal(err)
				}
				emb, n, err := enc.Forward(f.Data, f.T, f.Valid)
				if err != nil {
					t.Fatal(err)
				}
				ids, pos, err := multimodal.QwenASRPromptOpenLanguage(tk, "", n)
				if err != nil {
					t.Fatal(err)
				}
				out = append(out, audioPrompt{filepath.Base(p), ids, pos, n, emb, func(s string) ([]int, error) { return tk.Encode(s, false) }})
			}
			return out
		}},
		{"voxtral-mini-3b-2507", 3, func(t *testing.T, dir string, paths []string) (out []audioPrompt) {
			enc, err := audio.LoadVoxtralAudio(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer enc.Close()
			raw, err := os.ReadFile(filepath.Join(dir, "tekken.json"))
			if err != nil {
				t.Fatal(err)
			}
			tk, err := tokenizer.LoadTekken(raw)
			if err != nil {
				t.Fatal(err)
			}
			for _, p := range paths {
				wins, err := audio.WhisperFeaturesWindows(samples(p), 128)
				if err != nil {
					t.Fatal(err)
				}
				emb, err := enc.Embed(wins)
				if err != nil {
					t.Fatal(err)
				}
				n := len(wins) * multimodal.VoxtralTokensPerChunk
				ids, pos, err := multimodal.VoxtralPrompt(tk, n, "")
				if err != nil {
					t.Fatal(err)
				}
				out = append(out, audioPrompt{filepath.Base(p), ids, pos, n, emb, func(s string) ([]int, error) { return tk.Encode(s, false) }})
			}
			return out
		}},
	}
}

// TestAudioTurn_realLogits holds Qwen3-ASR-0.6B's and Voxtral Mini's audio turns on CUDA to the CPU's at serve's defaults
// (decoder.DefaultOptions), from the same CPU-encoded rows and through GenerateAudio: on each LibriSpeech clip the prompt's last
// row meets the bar the resident image spans meet (TestGemma3ImgPrefillResidentReal_gate,
// TestQwen25VLMRoPEPrefillResidentReal_gate: cosine 0.99 and the same argmax). The steps after it, steered by the CPU's own
// greedy tokens, are logged. Heavy (testgate.RequireHeavy); clips from GOINFER_WHISPER_CLIPS.
func TestAudioTurn_realLogits(t *testing.T) {
	testgate.RequireHeavy(t)
	home, _ := os.UserHomeDir()
	data, err := testassets.Lookup("GOINFER_WHISPER_CLIPS")
	if err != nil {
		t.Skipf("%s the clips: %v: nothing was compared (a skip, not a pass)", testgate.SkipAsset, err)
	}
	wavs, _ := filepath.Glob(filepath.Join(data, "*.wav"))
	for _, c := range realAudioModels(t) {
		t.Run(c.dir, func(t *testing.T) {
			dir := filepath.Join(home, "models", c.dir)
			if _, err := os.Stat(filepath.Join(dir, "config.json")); err != nil || len(wavs) < c.clips {
				t.Skipf("%s %s (%v) or its clips (%d): nothing was compared (a skip, not a pass)", testgate.SkipAsset, dir, err, len(wavs))
			}
			prompts := c.build(t, dir, wavs[:c.clips])
			const steps = 24
			arm := func(backend string, force [][]int) (rows [][][]float32, toks [][]int) {
				opts := decoder.DefaultOptions()
				opts.Backend, opts.ResidentContext = "cuda", 4096
				opts.EmbedInt4, opts.EmbedInt4Default = decoder.EmbedInt4For(dir, opts), false // CUDA's default head on both sides
				opts.Backend = backend
				if backend == "cuda" {
					delete(*opts.Knobs, "GOINFER_AMD64_ROW4") // the binaries set it on the CPU only
				}
				m, err := decoder.Load(dir, opts)
				if err != nil {
					t.Fatal(err)
				}
				defer m.Close()
				fmt.Fprintf(os.Stderr, "[P49] %s: %s, head %s\n", c.dir, m.DecodePath(), m.HeadTable())
				if backend == "cuda" && !m.ResidentActive() {
					t.Fatalf("not resident: %s", m.DecodePath())
				}
				for i, p := range prompts {
					var r [][]float32
					sp := decoder.SamplingParams{LogitProcessor: func(generated []int, logits []float32) {
						r = append(r, slices.Clone(logits))
						if force != nil && len(generated) < len(force[i]) {
							logits[force[i][len(generated)]] = 1e30
						}
					}}
					max := steps
					if force != nil {
						max = len(force[i])
					}
					ch, g := m.GenerateAudio(context.Background(), p.ids, p.pos, p.n, func() ([]float32, error) { return p.emb, nil }, max, sp)
					var out []int
					for id := range ch {
						out = append(out, id)
					}
					if err := g.Err(); err != nil {
						t.Fatal(err)
					}
					if on := backend == "cuda"; g.ImgPrefillResident != on || g.DecodeResident != on {
						t.Fatalf("%s %s: prefill resident %v (%s), decode resident %v", backend, p.name, g.ImgPrefillResident, g.ImgPrefillDecline, g.DecodeResident)
					}
					rows, toks = append(rows, r), append(toks, out)
				}
				return rows, toks
			}
			want, toks := arm("cpu", nil)
			got, _ := arm("cuda", toks)
			for i, p := range prompts {
				cos, wantArg, gotArg := cosine(want[i][0], got[i][0]), argmaxF(want[i][0]), argmaxF(got[i][0])
				worst, same := 1.0, 0
				steps := min(len(want[i]), len(got[i]))
				for s := range steps {
					worst = min(worst, cosine(want[i][s], got[i][s]))
					if argmaxF(want[i][s]) == argmaxF(got[i][s]) {
						same++
					}
				}
				fmt.Fprintf(os.Stderr, "[P49] %s %s: %d-row prompt, last-row cosine %.6f, argmax cpu %d cuda %d; over %d steps the worst cosine %.6f, the same argmax at %d\n",
					c.dir, p.name, len(p.ids), cos, wantArg, gotArg, steps, worst, same)
				if cos < 0.99 || gotArg != wantArg {
					t.Errorf("%s: last-row cosine %.6f, argmax %d against the CPU's %d; want 0.99 and the same", p.name, cos, gotArg, wantArg)
				}
			}
		})
	}
}
