//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"errors"
	"os"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/audio"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/internal/runtime/whisper/whisperclips"
	"github.com/townsendmerino/goinfer/internal/testassets"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/multimodal"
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
