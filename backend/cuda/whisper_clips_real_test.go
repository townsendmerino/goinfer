//go:build cuda && realckpt

package cuda

import (
	"errors"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper/whisperclips"
	"github.com/townsendmerino/goinfer/internal/testassets"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/multimodal"
)

// TestWhisperCheckpoints_clipsOnDevice is G-S14t5's gate with the decoder on the device too (IS-B3's G-B3b): large-v3-turbo's
// encoder and decoder attached to CUDA the way serve attaches them, over the 73 LibriSpeech clips, against the committed
// transformers float32 arm and the bars of whisperclips' CPU test. The weights are f16 where the device runs gemm_f16_tc80
// (compute 8.0 or newer) and float32 otherwise; the log's placement line says which ran.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags 'cuda realckpt' . -run TestWhisperCheckpoints_clipsOnDevice -v -timeout 60m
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
	if ok, err := tr.Dec.UseDevice("cuda"); !ok || err != nil {
		t.Fatalf("the encoder is on the device but the decoder is not (registered %v): %v", ok, err)
	}
	encOn := "?"
	if p, ok := enc.(interface{ Placement() string }); ok {
		encOn = p.Placement()
	}
	t.Logf("encoder on the device: %s; decoder: %s", encOn, tr.Dec.DevicePlacement())
	got, err := whisperclips.Transcribe(tr, data, refs, name+" cuda")
	if err != nil {
		t.Fatal(err)
	}
	g := whisperclips.Compare(refs, ref, got)
	t.Logf("%s on CUDA: %s", name, g)
	if !g.Pass() {
		t.Errorf("%s on CUDA fails G-S14f3's bars", name)
	}
}
