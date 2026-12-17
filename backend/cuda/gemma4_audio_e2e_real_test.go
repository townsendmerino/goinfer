//go:build cuda && goinfer_testhooks

package cuda

import (
	"context"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/media"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towers"
	"github.com/townsendmerino/goinfer/internal/runtime/modelload"
	"github.com/townsendmerino/goinfer/multimodal"
)

// TestGemma4Audio_cudaTowerTranscribesAsTheCPU is the CUDA audio tower's end-to-end gate on the real Gemma 4 E2B: serve's
// audio prompt (towers.Gemma4Audio.ClipPrompt, the chat template, the soft-token splice) for the LibriSpeech clip, greedy
// through the resident E2B text decoder on CUDA (the q4_0 GGUF at int4; the tower from the safetensors directory beside it, as
// `serve --model x.gguf --vision <dir>` loads them), once with the conformer blocks on CUDA and once on the CPU. The two
// transcriptions must be the same tokens. Heavy: GOINFER_HEAVY_TESTS=1; ~/models only, never the archive.
func TestGemma4Audio_cudaTowerTranscribesAsTheCPU(t *testing.T) {
	if os.Getenv("GOINFER_HEAVY_TESTS") != "1" {
		t.Skip("heavy: set GOINFER_HEAVY_TESTS=1")
	}
	home, _ := os.UserHomeDir()
	gguf := filepath.Join(home, "models", "gemma-4-E2B_q4_0-it.gguf")
	dir := filepath.Join(home, "models", "gemma-4-E2B-unq")
	for _, p := range []string{gguf, dir} {
		if strings.HasPrefix(p, "/Volumes/") || strings.HasPrefix(p, "/srv/models") {
			t.Fatalf("%s is the archive", p)
		}
		if _, err := os.Stat(p); err != nil {
			t.Skipf("no %s: %v", p, err)
		}
	}
	wav, err := os.ReadFile("../../testdata/speech/librispeech-1272-128104-0000.wav")
	if err != nil {
		t.Fatal(err)
	}
	tk, err := modelload.Tokenizer(gguf)
	if err != nil {
		t.Fatal(err)
	}
	tok, ok := tk.TokenID(multimodal.Gemma4AudioSoftToken)
	if !ok {
		t.Fatalf("the tokenizer has no %q", multimodal.Gemma4AudioSoftToken)
	}
	m, err := decoder.Load(gguf, decoder.Options{Backend: "cuda", Quant: "int4"})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	if m.ResidentForwardForTest() == nil {
		t.Fatal("the E2B decoder did not go resident on CUDA")
	}
	am := towers.AudioModel{Name: "e2b", HiddenDim: m.Config().HiddenDim, HasTemplate: true, TK: tk}
	run := func(device string, hash uint64) ([]int, string) {
		g := &towers.Gemma4Audio{Dir: dir, Tok: tok, Device: device}
		defer g.Close()
		turns := []chat.Turn{{Role: "user", Content: "Transcribe this audio clip."}}
		vi, err := g.Prompt(am, chat.Gemma4(), "", turns, media.ImageRef{MediaType: "audio/wav", Data: wav, Audio: true})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := g.Encoder(am.Name); err != nil {
			t.Fatal(err)
		}
		if (g.Acc != nil) != (device != "") {
			t.Fatalf("device %q: accelerator attached %v", device, g.Acc != nil)
		}
		// A different image hash per run, so the second cannot reuse the first's prefilled audio rows.
		out, gen := m.GenerateGemma4VL(context.Background(), vi.IDs, vi.ImgPos, vi.ImgLen, hash, vi.Features, 48, decoder.SamplingParams{})
		var ids []int
		for id := range out {
			ids = append(ids, id)
		}
		if err := gen.Err(); err != nil {
			t.Fatal(err)
		}
		text, err := tk.Decode(ids)
		if err != nil {
			t.Fatal(err)
		}
		return ids, text
	}
	gotIDs, got := run("cuda", 1)
	wantIDs, want := run("", 2)
	t.Logf("CUDA tower: %q", got)
	t.Logf("CPU tower:  %q", want)
	if len(gotIDs) == 0 || !slices.Equal(gotIDs, wantIDs) {
		t.Errorf("the CUDA tower's transcription differs from the CPU tower's (%d tokens against %d)", len(gotIDs), len(wantIDs))
	}
	if low := strings.ToLower(got); !strings.Contains(low, "quilter") || !strings.Contains(low, "apostle") {
		t.Errorf("the transcription does not read as the clip (LibriSpeech 1272-128104-0000, \"Mister Quilter is the apostle of the middle classes...\"): %q", got)
	}
}
