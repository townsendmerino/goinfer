//go:build realckpt

package whisper

import (
	"flag"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/multimodal"
)

var memConcurrent = flag.Int("mem-concurrent", 0, "TestWhisperSmall_concurrentMemory: transcriptions to run at once (0 skips)")

// TestWhisperSmall_concurrentMemory reports this process's peak resident memory (VmHWM) after n transcriptions of a 60 s clip
// run at once on one whisper-small Transcriber on the CPU. Run once per n, each in its own process: the difference between
// two runs is what serve's --speech-concurrent costs per extra request.
//
//	go test -c -tags realckpt -o whisper.test ./internal/runtime/whisper/ && ./whisper.test -test.run TestWhisperSmall_concurrentMemory -test.v -mem-concurrent 2
func TestWhisperSmall_concurrentMemory(t *testing.T) {
	n := *memConcurrent
	if n <= 0 {
		t.Skip("set -mem-concurrent")
	}
	home, _ := os.UserHomeDir()
	dir := filepath.Join(home, "models", "whisper-small")
	if _, err := os.Stat(filepath.Join(dir, "model.safetensors")); err != nil {
		t.Skipf("no whisper-small checkpoint: %v", err)
	}
	raw, err := os.ReadFile("../../../testdata/speech/librispeech-1272-128104-0000.wav")
	if err != nil {
		t.Fatal(err)
	}
	one, err := multimodal.DecodeWAVAnyRate(raw)
	if err != nil {
		t.Fatal(err)
	}
	var clip []float32
	for len(clip) < 60*SampleRate {
		clip = append(clip, one...)
	}
	clip = clip[:60*SampleRate]
	tr, err := LoadTranscriber(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer tr.Close()
	runtime.GC()
	t.Logf("loaded: VmRSS %s, VmHWM %s", procStatus(t, "VmRSS"), procStatus(t, "VmHWM"))
	t0 := time.Now()
	var wg sync.WaitGroup
	for range n {
		wg.Go(func() {
			if _, err := tr.TranscribeWith(clip, TranscribeOptions{ConditionOnPrev: true}); err != nil {
				t.Error(err)
			}
		})
	}
	wg.Wait()
	t.Logf("n=%d GOMAXPROCS=%d wall %s: VmHWM %s", n, runtime.GOMAXPROCS(0), time.Since(t0).Round(time.Millisecond), procStatus(t, "VmHWM"))
}

func procStatus(t *testing.T, key string) string {
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		t.Skip("no /proc/self/status")
	}
	for line := range strings.SplitSeq(string(b), "\n") {
		if v, ok := strings.CutPrefix(line, key+":"); ok {
			return strings.TrimSpace(v)
		}
	}
	return "?"
}
