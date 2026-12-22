package decoder

import (
	"bytes"
	"context"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/townsendmerino/goinfer/internal/runtime/giwcodec"
)

//go:generate go run github.com/townsendmerino/refforward/cmd/refforward@v0.29.0 decode -ckpt testdata/sensenova-loop-tiny -inputs testdata/sensenova_loop_tiny_text_inputs.json -out testdata/sensenova_loop_tiny_text_golden.json -emit argmax=argmax,last_logits=last_logits,n_new=n_new,continuation_ids=continuation_ids -n-new 6

func TestSenseNovaLoopTiny_textParity(t *testing.T) {
	raw, err := os.ReadFile("testdata/sensenova_loop_tiny_text_golden.json")
	if err != nil {
		t.Fatalf("read golden: %v", err)
	}
	var g struct {
		PromptIDs       []int     `json:"prompt_ids"`
		Argmax          int       `json:"argmax"`
		LastLogits      []float32 `json:"last_logits"`
		ContinuationIDs []int     `json:"continuation_ids"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatalf("parse golden: %v", err)
	}

	m, err := Load("testdata/sensenova-loop-tiny", Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	defer m.Close()

	if m.w.Arch.Name != "sensenova_loop" {
		t.Fatalf("arch.Name = %q, want sensenova_loop", m.w.Arch.Name)
	}
	if a := m.w.Arch; a.SenseNovaLoop == nil || a.SenseNovaLoop.PhysLayers != 6 || a.NumLayers != 10 {
		t.Fatalf("SenseNovaLoop=%+v NumLayers=%d, want 6 physical layers and 10 visits", a.SenseNovaLoop, a.NumLayers)
	}

	c := m.NewCache(0)
	var logits []float32
	for _, id := range g.PromptIDs {
		logits, err = m.forward(id, c)
		if err != nil {
			t.Fatalf("forward(%d): %v", id, err)
		}
	}
	if len(logits) != len(g.LastLogits) {
		t.Fatalf("logits len = %d, want %d", len(logits), len(g.LastLogits))
	}
	gotArgmax := 0
	for i := 1; i < len(logits); i++ {
		if logits[i] > logits[gotArgmax] {
			gotArgmax = i
		}
	}
	if gotArgmax != g.Argmax {
		t.Fatalf("argmax = %d, want %d", gotArgmax, g.Argmax)
	}
	var dot, na, nb, maxAbs float64
	for i := range logits {
		a, b := float64(logits[i]), float64(g.LastLogits[i])
		if d := math.Abs(a - b); d > maxAbs {
			maxAbs = d
		}
		dot += a * b
		na += a * a
		nb += b * b
	}
	cos := dot / (math.Sqrt(na) * math.Sqrt(nb))
	t.Logf("argmax=%d cos=%.10f maxAbs=%.3e", gotArgmax, cos, maxAbs)
	if cos < 0.999999 || maxAbs > 1e-4 {
		t.Fatalf("logits mismatch: cos=%.10f maxAbs=%.3e", cos, maxAbs)
	}
	promptLogits := slices.Clone(logits)

	// Greedy continuation matches refforward.
	cont := make([]int, 0, len(g.ContinuationIDs))
	next := gotArgmax
	for range g.ContinuationIDs {
		cont = append(cont, next)
		logits, err = m.forward(next, c)
		if err != nil {
			t.Fatalf("cont forward(%d): %v", next, err)
		}
		next = 0
		for i := 1; i < len(logits); i++ {
			if logits[i] > logits[next] {
				next = i
			}
		}
	}
	if !slices.Equal(cont, g.ContinuationIDs) {
		t.Fatalf("continuation = %v, want %v", cont, g.ContinuationIDs)
	}

	// Verify resident and streamed .giw serialization store physical layers byte-identically
	// and reproduce identical logits on reload.
	resBlob, err := SerializeWeightsForTarget(m.w, "sensenova_loop", giwcodec.TargetNone)
	if err != nil {
		t.Fatalf("SerializeWeightsForTarget: %v", err)
	}
	var streamBuf bytes.Buffer
	if _, err := StreamTranscodeDir(context.Background(), "testdata/sensenova-loop-tiny", &streamBuf, "f32", false, giwcodec.TargetNone, "sensenova_loop"); err != nil {
		t.Fatalf("StreamTranscodeDir: %v", err)
	}
	rRes, _, _, err := giwcodec.ReadHeadReader(resBlob)
	if err != nil {
		t.Fatalf("ReadHeadReader(res): %v", err)
	}
	rStr, _, _, err := giwcodec.ReadHeadReader(streamBuf.Bytes())
	if err != nil {
		t.Fatalf("ReadHeadReader(stream): %v", err)
	}
	if res, str := resBlob[rRes.Off:len(resBlob)-4], streamBuf.Bytes()[rStr.Off:streamBuf.Len()-4]; !bytes.Equal(res, str) {
		t.Fatalf("streamed .giw body (%d bytes) differs from resident .giw body (%d bytes)", len(str), len(res))
	}
	w2, err := LoadSerializedWeights(resBlob)
	if err != nil {
		t.Fatalf("LoadSerializedWeights: %v", err)
	}
	if len(w2.Layers) != 10 {
		t.Fatalf("giw round-trip layers = %d, want 10", len(w2.Layers))
	}
	// Visits 5..8 are the second pass of physical layers 1..4 and must alias their weights.
	for i := 5; i <= 8; i++ {
		if &w2.Layers[i].PreAttnNorm[0] != &w2.Layers[i-4].PreAttnNorm[0] {
			t.Fatalf("visit %d does not alias physical layer %d's tensors", i, i-4)
		}
	}
	giwPath := filepath.Join(t.TempDir(), "sensenova_loop.f32.giw")
	if err := TranscodeGIW(context.Background(), "testdata/sensenova-loop-tiny", giwPath, "f32", false, giwcodec.TargetNone); err != nil {
		t.Fatalf("TranscodeGIW: %v", err)
	}
	m2, err := Load(giwPath, Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("Load(.giw): %v", err)
	}
	defer m2.Close()
	c2 := m2.NewCache(0)
	var logits2 []float32
	for _, id := range g.PromptIDs {
		logits2, err = m2.forward(id, c2)
		if err != nil {
			t.Fatalf("giw forward(%d): %v", id, err)
		}
	}
	for i := range promptLogits {
		if logits2[i] != promptLogits[i] {
			t.Fatalf("giw round-trip logit[%d] = %v, want %v", i, logits2[i], promptLogits[i])
		}
	}
}
