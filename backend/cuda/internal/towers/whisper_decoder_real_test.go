//go:build cuda && realckpt

package towers

import (
	"os"
	"slices"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/whisper"
	"github.com/townsendmerino/goinfer/internal/testgate"
	"github.com/townsendmerino/goinfer/multimodal"
)

// TestWhisperDecoder_realMatchesCPU transcribes GOINFER_SPEED_WAV whole with the decoder on the CPU and then on the device, the same encoder (on the
// device) before both: the tokens must be equal, and every segment's times with them. It also logs whether they are those of a run wholly on the CPU, which
// f16 weights do not promise. GOINFER_WHISPER_DIR names the checkpoint.
func TestWhisperDecoder_realMatchesCPU(t *testing.T) {
	testgate.RequireHeavy(t)
	dir, wav := os.Getenv("GOINFER_WHISPER_DIR"), os.Getenv("GOINFER_SPEED_WAV")
	if dir == "" || wav == "" {
		t.Skip("set GOINFER_WHISPER_DIR and GOINFER_SPEED_WAV: nothing was compared (a skip, not a pass)")
	}
	raw, err := os.ReadFile(wav)
	if err != nil {
		t.Fatal(err)
	}
	samples, err := multimodal.DecodeWAVAnyRate(raw)
	if err != nil {
		t.Fatal(err)
	}
	tr, err := whisper.LoadTranscriber(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	newTestTower(t, 16) // skips without a device
	run := func(where string) *whisper.LongResult {
		t0 := time.Now()
		res, err := tr.TranscribeWith(samples, whisper.TranscribeOptions{Language: "en"})
		if err != nil {
			t.Fatalf("decoder on the %s: %v", where, err)
		}
		t.Logf("decoder on the %s: %d tokens, %d segments, %d windows in %v", where, len(res.Tokens), len(res.Segments), len(res.Windows), time.Since(t0).Round(time.Millisecond))
		return res
	}
	host := run("CPU, the encoder too")
	enc, err := newAudioTower(tr.Enc)
	if err != nil {
		t.Fatal(err)
	}
	defer enc.Close()
	tr.Enc.SetDevice(enc)
	want := run("CPU")
	before := gpuMemUsedMiB()
	dev, err := NewWhisperDecoder(tr.Dec, testPTX())
	if err != nil {
		t.Fatal(err)
	}
	if err := tr.Dec.SetDevice(dev); err != nil {
		t.Fatal(err)
	}
	t.Logf("the decoder holds %d MiB", gpuMemUsedMiB()-before)
	run("device, first run")
	got := run("device")
	if !slices.Equal(got.Tokens, want.Tokens) {
		i := 0
		for i < min(len(got.Tokens), len(want.Tokens)) && got.Tokens[i] == want.Tokens[i] {
			i++
		}
		t.Fatalf("the tokens differ from number %d on: %d on the device, %d on the CPU", i, len(got.Tokens), len(want.Tokens))
	}
	for i := range got.Segments {
		if got.Segments[i].Start != want.Segments[i].Start || got.Segments[i].End != want.Segments[i].End {
			t.Errorf("segment %d: %v-%v on the device, %v-%v on the CPU", i, got.Segments[i].Start, got.Segments[i].End, want.Segments[i].Start, want.Segments[i].End)
		}
	}
	t.Logf("encoder on the device: %s; decoder: %s", enc.Placement(), dev.Placement())
	if slices.Equal(got.Tokens, host.Tokens) {
		t.Log("the tokens are the all-CPU run's")
	} else {
		t.Logf("the tokens are not the all-CPU run's:\nCPU    %s\ndevice %s", tr.TimestampText(host), tr.TimestampText(got))
	}
	ids := []int{50258, 50259, 50360, 50365}
	st, err := tr.Dec.NewState(randEnc(tr.Dec.Cfg.MaxSource*tr.Dec.Cfg.D, 2))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := st.Forward(ids, false); err != nil {
		t.Fatal(err)
	}
	t0 := time.Now()
	const n = 200
	for i := range n {
		if _, err := st.Forward([]int{1000 + i}, false); err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("a token on the device: %v", time.Since(t0)/n)
}
