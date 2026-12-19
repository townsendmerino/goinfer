//go:build darwin

package metal

import (
	"cmp"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/backend/metal/internal/towers"
	"github.com/townsendmerino/goinfer/embeddinggemma2"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper/whisperclips"
	"github.com/townsendmerino/goinfer/internal/testassets"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/multimodal"
)

// TestEG2Metal_realParity is Phase M's Gate 2: the real google/embeddinggemma-2
// (GOINFER_EG2_DIR, default ~/models/embeddinggemma-2, never the archive) on the Metal accelerator against the
// committed sentence-transformers golden (testdata/embeddinggemma2-real/golden.json, 48 texts, 10 to 1,771 tokens):
// identical ids, and every embedding at cosine >= 0.9999 with the reference. It also times the Metal and the CPU
// forward on each text, alternating, in this process; that timing is exploratory (a by-day read, not a speed result).
//
//	GOINFER_EG2_REAL=1 go test -count=1 -run '^TestEG2Metal_realParity$' -v ./metal/
func TestEG2Metal_realParity(t *testing.T) {
	if os.Getenv("GOINFER_EG2_REAL") != "1" {
		t.Skip("set GOINFER_EG2_REAL=1 (loads the real checkpoint)")
	}
	home, _ := os.UserHomeDir()
	dir := os.Getenv("GOINFER_EG2_DIR")
	if dir == "" {
		dir = filepath.Join(home, "models", "embeddinggemma-2")
	}
	if strings.HasPrefix(dir, "/Volumes/") || strings.HasPrefix(dir, "/srv/models") {
		t.Fatalf("%s is on the archive, not the bench set (CLAUDE.md)", dir)
	}
	raw, err := os.ReadFile("../../testdata/embeddinggemma2-real/golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var g struct {
		Items []struct {
			Prompt    string    `json:"prompt"`
			Text      string    `json:"text"`
			IDs       []int     `json:"ids"`
			Embedding []float64 `json:"embedding"`
		} `json:"items"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	t0 := time.Now()
	cpu, err := embeddinggemma2.LoadEncoder(dir)
	if err != nil {
		t.Fatal(err)
	}
	gpu, err := embeddinggemma2.LoadEncoder(dir)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := gpu.UseAccelerator("metal"); err != nil {
		t.Fatal(err)
	}
	fmt.Fprintf(os.Stderr, "[eg2m %6.1fs] loaded %s twice (CPU and Metal), %d texts\n", time.Since(t0).Seconds(), dir, len(g.Items))
	worst := 1.0
	var tg, tc float64
	type row struct {
		n    int
		g, c float64
	}
	var rows []row
	for i, it := range g.Items {
		ids, err := gpu.Tokenize(it.Text, it.Prompt)
		if err != nil {
			t.Fatal(err)
		}
		if fmt.Sprint(ids) != fmt.Sprint(it.IDs) {
			t.Fatalf("item %d: ids differ from the reference", i)
		}
		s := time.Now()
		v, _, err := gpu.EmbedText(it.Text, it.Prompt)
		if err != nil {
			t.Fatalf("item %d: metal: %v", i, err)
		}
		dg := time.Since(s).Seconds()
		s = time.Now()
		if _, _, err := cpu.EmbedText(it.Text, it.Prompt); err != nil {
			t.Fatal(err)
		}
		dc := time.Since(s).Seconds()
		tg, tc = tg+dg, tc+dc
		rows = append(rows, row{len(ids), dg, dc})
		var dot, nr float64
		for j, w := range it.Embedding {
			dot += float64(v[j]) * w
			nr += w * w
		}
		cos := dot / math.Sqrt(nr)
		worst = math.Min(worst, cos)
		fmt.Fprintf(os.Stderr, "[eg2m %6.1fs] item %2d %-15q %5d tokens: cosine %.9f; metal %.3f s, cpu %.3f s\n", time.Since(t0).Seconds(), i, it.Prompt, len(ids), cos, dg, dc)
		if cos < 0.9999 {
			t.Errorf("item %d (%d tokens): cosine %.9f, under 0.9999", i, len(ids), cos)
		}
	}
	slices.SortFunc(rows, func(a, b row) int { return cmp.Compare(b.n, a.n) })
	fmt.Fprintf(os.Stderr, "[eg2m %6.1fs] RESULT %d texts, worst cosine %.9f; exploratory timing: metal %.1f s, cpu %.1f s (%.1fx); longest %d tokens metal %.2f s, cpu %.2f s\n",
		time.Since(t0).Seconds(), len(g.Items), worst, tg, tc, tc/tg, rows[0].n, rows[0].g, rows[0].c)
}

// audioAsset resolves a registered asset, skipping when it is absent; an unreadable registry fails.
func audioAsset(t *testing.T, env string) string {
	t.Helper()
	p, err := testassets.Lookup(env)
	if errors.Is(err, testassets.ErrRegistryUnreadable) {
		t.Fatalf("asset %s: %v", env, err)
	}
	if err != nil {
		t.Skipf("%s asset %s: %v: nothing was compared (a skip, not a pass)", testgate.SkipAsset, env, err)
	}
	return p
}

func worstRowCosine(a, b []float32, d int) float64 {
	worst := 1.0
	for r := 0; r+d <= len(a); r += d {
		var dot, na, nb float64
		for j := range d {
			x, y := float64(a[r+j]), float64(b[r+j])
			dot, na, nb = dot+x*y, na+x*x, nb+y*y
		}
		if c := dot / math.Sqrt(na*nb); c < worst || math.IsNaN(c) {
			worst = c
		}
	}
	return worst
}

// clipSamples decodes one WAV to 16 kHz mono.
func clipSamples(t *testing.T, path string) []float32 {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	x, err := multimodal.DecodeWAVAnyRate(raw)
	if err != nil {
		t.Fatal(err)
	}
	return x
}

// checkEncoderOnMetal is G-S14t4 on a released checkpoint: the encoder attached through the production registry, every position
// of each clip's window at cosine >= 0.99999 against the CPU encoder. Times are exploratory.
func checkEncoderOnMetal(t *testing.T, name, dir string, wavs ...string) {
	enc, err := audio.LoadWhisperEncoder(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()
	var feats, want [][]float32
	for _, wav := range wavs {
		f, _, err := audio.WhisperFeatures(clipSamples(t, wav), enc.Cfg.MelBins)
		if err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		w, err := enc.Forward(f)
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("%s, %s: CPU %s (exploratory)", name, filepath.Base(wav), time.Since(t0).Round(time.Millisecond))
		feats, want = append(feats, f), append(want, w)
	}
	dev, err := multimodal.UseWhisperDevice("metal", enc)
	if err != nil {
		t.Fatalf("the Metal encoder declined: %v", err)
	}
	defer dev.Close()
	t.Logf("%s encoder on Metal: weights %d bytes, %d with the activations", name, dev.(interface{ WeightBytes() int64 }).WeightBytes(),
		towers.AudioTowerBytes(enc))
	if _, err := enc.Forward(feats[0]); err != nil { // warm
		t.Fatal(err)
	}
	for i, wav := range wavs {
		t0 := time.Now()
		got, err := enc.Forward(feats[i])
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != len(want[i]) || len(got) == 0 {
			t.Fatalf("%s: %d values on Metal, %d on the CPU", filepath.Base(wav), len(got), len(want[i]))
		}
		c := worstRowCosine(got, want[i], enc.Cfg.DModel)
		t.Logf("%s, %s: worst position cosine %.9f over %d positions; one window %s (exploratory)", name, filepath.Base(wav), c,
			len(got)/enc.Cfg.DModel, time.Since(t0).Round(time.Millisecond))
		if !(c >= 0.99999) { // NaN fails
			t.Errorf("%s: worst position cosine %.9f against the CPU encoder, want >= 0.99999", filepath.Base(wav), c)
		}
	}
}

// TestWhisperSmall_encoderOnMetal is checkEncoderOnMetal on whisper-small. Heavy.
func TestWhisperSmall_encoderOnMetal(t *testing.T) {
	testgate.RequireHeavy(t)
	checkEncoderOnMetal(t, "whisper-small", audioAsset(t, "GOINFER_WHISPER_SMALL"), "../../testdata/speech/librispeech-1272-128104-0000.wav")
}

// TestVoxtral_encoderOnMetal is checkEncoderOnMetal on Voxtral Mini's tower (128 mels, 32 layers, width 1280) over three clips of 2, 6
// and 29 s. It reads only the audio tower, so a directory holding that part of the checkpoint is enough. Heavy.
func TestVoxtral_encoderOnMetal(t *testing.T) {
	testgate.RequireHeavy(t)
	dir, data := audioAsset(t, "GOINFER_VOXTRAL_TOWER"), audioAsset(t, "GOINFER_WHISPER_CLIPS")
	checkEncoderOnMetal(t, "Voxtral Mini", dir, filepath.Join(data, "1272-128104-0014.wav"), filepath.Join(data, "1272-128104-0000.wav"),
		filepath.Join(data, "1272-128104-0004.wav"))
}

// TestWhisperSmall_clipsOnMetal is G-S14t5's 73-clip gate with whisper-small's encoder and its decoder on Metal, against the committed transformers float32 arm at G-S14f3's bars (whisperclips.Grade.Pass).
//
//	GOINFER_HEAVY_TESTS=1 go test . -run TestWhisperSmall_clipsOnMetal -v -timeout 60m
func TestWhisperSmall_clipsOnMetal(t *testing.T) {
	testgate.RequireHeavy(t)
	const name = "whisper-small"
	ref, err := whisperclips.Load("../../internal/runtime/whisper/whisperclips/testdata/" + name + ".json")
	if err != nil {
		t.Fatal(err)
	}
	dir, data := audioAsset(t, "GOINFER_WHISPER_SMALL"), audioAsset(t, "GOINFER_WHISPER_CLIPS")
	refs, err := whisperclips.Refs(data)
	if err != nil {
		t.Fatal(err)
	}
	tr, err := whisper.LoadTranscriber(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	dev, err := multimodal.UseWhisperDevice("metal", tr.Enc)
	if err != nil {
		t.Fatalf("the Metal encoder declined: %v", err)
	}
	defer dev.Close() // a device attached to the encoder stays the caller's to close (Transcriber.Close)
	if on, err := tr.Dec.UseDevice("metal"); err != nil || !on {
		t.Fatalf("the decoder is not on Metal: registered %v, %v", on, err)
	}
	got, err := whisperclips.Transcribe(tr, data, refs, name+" metal", os.Stderr)
	if err != nil {
		t.Fatal(err)
	}
	g := whisperclips.Compare(refs, ref, got)
	t.Logf("%s on Metal: %s", name, g)
	if !g.Pass() {
		t.Errorf("%s on Metal fails G-S14f3's bars", name)
	}
}

// attachMetal puts tr's encoder and decoder on Metal as serve does, the encoder first; the encoder's device is closed with the test.
// It returns the CPU pass's garbage to the system before that, because the memory guard prices each half against what is free.
func attachMetal(t *testing.T, tr *whisper.Transcriber) {
	t.Helper()
	debug.FreeOSMemory()
	dev, err := multimodal.UseWhisperDevice("metal", tr.Enc)
	if err != nil {
		t.Fatalf("the Metal encoder declined: %v", err)
	}
	t.Cleanup(func() { dev.Close() })
	if on, err := tr.Dec.UseDevice("metal"); err != nil || !on {
		t.Fatalf("the decoder is not on Metal: registered %v, %v", on, err)
	}
	t.Logf("on Metal: the encoder's weights %d bytes, %d with its activations; the decoder %d bytes", dev.(interface{ WeightBytes() int64 }).WeightBytes(),
		towers.AudioTowerBytes(tr.Enc), towers.WhisperDecoderBytes(tr.Dec))
}

// TestWhisperTurbo_tokensOnMetal holds whisper-large-v3-turbo with both halves on Metal to the same transcriber on the CPU: equal
// tokens and language on ten LibriSpeech clips, in two halves so that each is a short run. Heavy.
func TestWhisperTurbo_tokensOnMetal(t *testing.T) {
	testgate.RequireHeavy(t)
	dir, data := audioAsset(t, "GOINFER_WHISPER_LARGE_V3_TURBO"), audioAsset(t, "GOINFER_WHISPER_CLIPS")
	refs, err := whisperclips.Refs(data)
	if err != nil {
		t.Fatal(err)
	}
	ids := slices.Sorted(maps.Keys(refs))
	for _, half := range []struct {
		name string
		ids  []string
	}{{"first", ids[:5]}, {"second", ids[5:10]}} {
		t.Run(half.name, func(t *testing.T) {
			tr, err := whisper.LoadTranscriber(dir)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { tr.Close() })
			sub := map[string]string{}
			for _, id := range half.ids {
				sub[id] = refs[id]
			}
			want, err := whisperclips.Transcribe(tr, data, sub, "turbo cpu", os.Stderr)
			if err != nil {
				t.Fatal(err)
			}
			attachMetal(t, tr)
			got, err := whisperclips.Transcribe(tr, data, sub, "turbo metal", os.Stderr)
			if err != nil {
				t.Fatal(err)
			}
			same := 0
			for _, id := range half.ids {
				if len(want[id].IDs) > 0 && slices.Equal(got[id].IDs, want[id].IDs) && got[id].Lang == want[id].Lang {
					same++
					continue
				}
				t.Errorf("%s: the tokens differ:\nCPU   %s %v %q\nMetal %s %v %q", id, want[id].Lang, want[id].IDs, want[id].Text, got[id].Lang, got[id].IDs, got[id].Text)
			}
			t.Logf("turbo, both halves on Metal: the CPU's tokens on %d of %d clips", same, len(half.ids))
		})
	}
}

// TestWhisperSmall_longFormOnMetal is checkLongFormOnMetal on whisper-small. Heavy.
func TestWhisperSmall_longFormOnMetal(t *testing.T) {
	testgate.RequireHeavy(t)
	checkLongFormOnMetal(t, audioAsset(t, "GOINFER_WHISPER_SMALL"), audioAsset(t, "GOINFER_WHISPER_CLIPS"))
}

// TestWhisperTurbo_longFormOnMetal is checkLongFormOnMetal on whisper-large-v3-turbo. Heavy.
func TestWhisperTurbo_longFormOnMetal(t *testing.T) {
	testgate.RequireHeavy(t)
	checkLongFormOnMetal(t, audioAsset(t, "GOINFER_WHISPER_LARGE_V3_TURBO"), audioAsset(t, "GOINFER_WHISPER_CLIPS"))
}

// checkLongFormOnMetal joins LibriSpeech clips into about 100 s of speech and transcribes it whole with timestamps, both halves
// on the CPU and then both on Metal: the tokens and the segment times must be equal. Its prompts and its timestamp rules are
// the ones the short clips do not reach.
func checkLongFormOnMetal(t *testing.T, dir, data string) {
	refs, err := whisperclips.Refs(data)
	if err != nil {
		t.Fatal(err)
	}
	var samples []float32
	for _, id := range slices.Sorted(maps.Keys(refs)) {
		if samples = append(samples, clipSamples(t, filepath.Join(data, id+".wav"))...); len(samples) > 100*16000 {
			break
		}
	}
	tr, err := whisper.LoadTranscriber(dir)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { tr.Close() })
	run := func(where string) *whisper.LongResult {
		t0 := time.Now()
		r, err := tr.TranscribeWith(samples, whisper.TranscribeOptions{Language: "en"})
		if err != nil {
			t.Fatalf("on %s: %v", where, err)
		}
		t.Logf("on %s: %d tokens, %d segments, %d windows in %v (exploratory, one run)", where, len(r.Tokens), len(r.Segments), len(r.Windows),
			time.Since(t0).Round(time.Millisecond))
		return r
	}
	want := run("the CPU")
	attachMetal(t, tr)
	got := run("Metal")
	if len(want.Windows) < 3 {
		t.Fatalf("%d windows: not a long-form run", len(want.Windows))
	}
	if !slices.Equal(got.Tokens, want.Tokens) {
		t.Fatalf("the tokens differ:\nCPU   %s\nMetal %s", tr.TimestampText(want), tr.TimestampText(got))
	}
	for i := range got.Segments {
		if got.Segments[i].Start != want.Segments[i].Start || got.Segments[i].End != want.Segments[i].End {
			t.Errorf("segment %d: %v-%v on Metal, %v-%v on the CPU", i, got.Segments[i].Start, got.Segments[i].End, want.Segments[i].Start, want.Segments[i].End)
		}
	}
}
