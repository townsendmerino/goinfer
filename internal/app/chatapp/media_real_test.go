//go:build realckpt

package chatapp

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/testgate"
)

// TestChatMedia_realCheckpoints runs the built goinfer-chat binary with --image and --audio on real checkpoints, on the
// CPU, greedy: a solid red image through a Qwen-VL checkpoint must be called red, and the LibriSpeech clip
// (testdata/speech/README.md) through an audio-in checkpoint must be heard as the clip's rarest word. A missing
// checkpoint skips its subtest.
//
//	GOINFER_HEAVY_TESTS=1 go test -tags realckpt ./internal/app/chatapp/ -run TestChatMedia_realCheckpoints -v -timeout 60m
func TestChatMedia_realCheckpoints(t *testing.T) {
	testgate.RequireHeavy(t)
	home, _ := os.UserHomeDir()
	bin := filepath.Join(t.TempDir(), "chat")
	if runtime.GOOS == "windows" {
		bin += ".exe"
	}
	if out, err := exec.Command("go", "build", "-o", bin, "../../../demo/chat").CombinedOutput(); err != nil {
		t.Fatalf("build: %v\n%s", err, out)
	}
	red := filepath.Join(t.TempDir(), "red.png")
	im := image.NewRGBA(image.Rect(0, 0, 224, 224))
	for y := range 224 {
		for x := range 224 {
			im.Set(x, y, color.RGBA{220, 20, 20, 255})
		}
	}
	var b bytes.Buffer
	if err := png.Encode(&b, im); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(red, b.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	clip, err := filepath.Abs("../../../testdata/speech/librispeech-1272-128104-0000.wav")
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name, model string
		args        []string
		want        string
	}{
		{"image/qwen3-vl-2b-instruct", "qwen3-vl-2b-instruct", []string{"--image", red, "-p", "What color is this image? Answer with one word.", "--max", "8"}, "red"},
		{"image/qwen3.5-0.8b", "qwen3.5-0.8b", []string{"--image", red, "-p", "What color is this image? Answer with one word.", "--max", "8"}, "red"},
		{"audio/qwen3-asr-0.6b", "qwen3-asr-0.6b", []string{"--audio", clip, "--max", "40"}, "quilter"},
		{"audio/gemma-4-E2B-unq", "gemma-4-E2B-unq", []string{"--audio", clip, "--max", "64"}, "quilter"},
	} {
		t.Run(c.name, func(t *testing.T) {
			ckpt := filepath.Join(home, "models", c.model)
			if _, err := os.Stat(filepath.Join(ckpt, "config.json")); err != nil {
				t.Skipf("asset missing: %s", ckpt)
			}
			cmd := exec.Command(bin, append([]string{"--backend", "cpu", "--model", ckpt}, c.args...)...)
			var stderr bytes.Buffer
			cmd.Stderr = &stderr
			out, err := cmd.Output()
			t.Logf("stdout: %q\nstderr tail: %s", out, tail(stderr.String(), 1200))
			if err != nil {
				t.Fatalf("run: %v", err)
			}
			if !strings.Contains(strings.ToLower(string(out)), c.want) {
				t.Errorf("stdout %q does not hold %q", out, c.want)
			}
		})
	}
}

func tail(s string, n int) string {
	if len(s) > n {
		return "…" + s[len(s)-n:]
	}
	return s
}
