//go:build realckpt

package whisperclips

import (
	"errors"
	"os"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/internal/testassets"
	"github.com/townsendmerino/goinfer/internal/testgate"
)

// checkpoints are the Whisper checkpoints this gate covers: the golden's name under testdata and the asset (testdata/assets.json)
// that finds the checkpoint directory.
var checkpoints = []struct{ Name, Env string }{
	{"whisper-small", "GOINFER_WHISPER_SMALL"},
	{"whisper-large-v3-turbo", "GOINFER_WHISPER_LARGE_V3_TURBO"},
	{"whisper-large-v3", "GOINFER_WHISPER_LARGE_V3"},
	{"distil-large-v3", "GOINFER_DISTIL_LARGE_V3"},
}

// asset resolves a registered asset, skipping when it is absent; an unreadable registry is a harness bug and fails.
func asset(t *testing.T, env string) string {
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

// TestWhisperCheckpoints_clips is G-S14f3 (and IS-B3's G-B3a) for each checkpoint: goinfer's Transcriber on the CPU over the 73
// LibriSpeech clips against the committed transformers float32 arm, PASS at byte-equal texts on 70 of 73 and |WER difference|
// <= 0.30 points. A checkpoint whose directory is absent skips. Minutes a checkpoint (large-v3 the longest): run one by name.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./internal/runtime/whisper/whisperclips/ -run 'TestWhisperCheckpoints_clips/whisper-large-v3-turbo$' -v -timeout 90m
func TestWhisperCheckpoints_clips(t *testing.T) {
	testgate.RequireHeavy(t)
	for _, c := range checkpoints {
		t.Run(c.Name, func(t *testing.T) {
			ref, err := Load("testdata/" + c.Name + ".json")
			if err != nil {
				t.Fatal(err)
			}
			dir := asset(t, c.Env)
			data := asset(t, "GOINFER_WHISPER_CLIPS")
			refs, err := Refs(data)
			if err != nil {
				t.Fatal(err)
			}
			tr, err := whisper.LoadTranscriber(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer tr.Close()
			got, err := Transcribe(tr, data, refs, c.Name+" cpu", os.Stderr)
			if err != nil {
				t.Fatal(err)
			}
			g := Compare(refs, ref, got)
			t.Logf("%s on the CPU: %s", c.Name, g)
			if !g.Pass() {
				t.Errorf("%s on the CPU fails G-S14f3's bars", c.Name)
			}
		})
	}
}
