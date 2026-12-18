//go:build darwin

package metal

import (
	"errors"
	"math"
	"os"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper/whisperclips"
	"github.com/townsendmerino/goinfer/internal/testassets"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/multimodal"
)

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

// TestWhisperSmall_encoderOnMetal is G-S14t4 on whisper-small: the encoder attached through the production registry, every
// position of the LibriSpeech clip's window at cosine >= 0.99999 against the CPU encoder. Times are exploratory. Heavy.
func TestWhisperSmall_encoderOnMetal(t *testing.T) {
	testgate.RequireHeavy(t)
	enc, err := audio.LoadWhisperEncoder(audioAsset(t, "GOINFER_WHISPER_SMALL"))
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()
	raw, err := os.ReadFile("../../testdata/speech/librispeech-1272-128104-0000.wav")
	if err != nil {
		t.Fatal(err)
	}
	samples, err := multimodal.DecodeWAVAnyRate(raw)
	if err != nil {
		t.Fatal(err)
	}
	feats, _, err := audio.WhisperFeatures(samples, enc.Cfg.MelBins)
	if err != nil {
		t.Fatal(err)
	}
	t0 := time.Now()
	want, err := enc.Forward(feats)
	if err != nil {
		t.Fatal(err)
	}
	cpu := time.Since(t0)
	dev, err := multimodal.UseWhisperDevice("metal", enc)
	if err != nil {
		t.Fatalf("the Metal encoder declined: %v", err)
	}
	defer dev.Close()
	if _, err := enc.Forward(feats); err != nil { // warm
		t.Fatal(err)
	}
	t0 = time.Now()
	got, err := enc.Forward(feats)
	if err != nil {
		t.Fatal(err)
	}
	c := worstRowCosine(got, want, enc.Cfg.DModel)
	t.Logf("whisper-small encoder on Metal: worst position cosine %.9f; weights %d bytes; one window %s, CPU %s (exploratory)", c,
		dev.(interface{ WeightBytes() int64 }).WeightBytes(), time.Since(t0).Round(time.Millisecond), cpu.Round(time.Millisecond))
	if c < 0.99999 {
		t.Errorf("worst position cosine %.9f against the CPU encoder, want >= 0.99999", c)
	}
}

// TestWhisperSmall_clipsOnMetal is G-S14t5's 73-clip gate with whisper-small's encoder on Metal and its decoder where this
// build puts it, against the committed transformers float32 arm at G-S14f3's bars (whisperclips.Grade.Pass).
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
	onDevice, err := tr.Dec.UseDevice("metal")
	if err != nil {
		t.Fatalf("the Metal decoder declined: %v", err)
	}
	t.Logf("encoder on Metal; decoder on Metal: %v", onDevice)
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
