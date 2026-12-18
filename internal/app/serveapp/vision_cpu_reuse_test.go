package serveapp

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/loadflags"
)

// TestChat_cpuImageTurnsReuseTheirPrefix: through the chat route on a CPU model with its own tower, a byte-identical resend
// of an image request reports all but its last row reused and replies the same, and another image under the same text reuses
// none of the image's.
// With one session every request meets the same one; with two, serve's pick between it and a fresh one is under test too.
func TestChat_cpuImageTurnsReuseTheirPrefix(t *testing.T) {
	src, dir := filepath.Join("../../../testdata/qwen25vl-tiny"), t.TempDir()
	for _, name := range []string{"config.json", "generation_config.json", "model.safetensors"} {
		b, err := os.ReadFile(filepath.Join(src, name))
		if err != nil {
			t.Fatalf("committed fixture %s: %v", name, err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), keepTokenizerJSON("<|vision_start|>", "<|vision_end|>", "<|image_pad|>"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, sessions := range []int{1, 2} {
		t.Run(strconv.Itoa(sessions)+" sessions", func(t *testing.T) { checkCPUImageReuse(t, dir, sessions) })
	}
}

func checkCPUImageReuse(t *testing.T, dir string, sessions int) {
	s, err := newServer(config{models: modelFlag{{name: "m", path: dir}}, kvSessions: sessions, load: loadflags.Flags{Backend: "cpu"}})
	if err != nil {
		t.Fatal(err)
	}
	lm := s.models["m"]
	t.Cleanup(func() { lm.model.Close() })
	if lm.vision == nil {
		t.Fatal("the fixture's vision tower did not attach")
	}
	ts := httptest.NewServer(http.HandlerFunc(s.handleChat))
	defer ts.Close()

	user := func(c color.Gray) map[string]any {
		im := image.NewGray(image.Rect(0, 0, 112, 112)) // 16 merged rows
		draw.Draw(im, im.Bounds(), image.NewUniform(c), image.Point{}, draw.Src)
		var b bytes.Buffer
		if err := png.Encode(&b, im); err != nil {
			t.Fatal(err)
		}
		uri := "data:image/png;base64," + base64.StdEncoding.EncodeToString(b.Bytes())
		return map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": uri}}, map[string]any{"type": "text", "text": "what?"}}}
	}
	ask := func(msg any) (reply string, prompt, reused int) {
		t.Helper()
		out := postScripted(t, ts.URL, map[string]any{"model": "m", "max_tokens": 3, "temperature": 0, "messages": []any{msg}})[0]
		u := out["usage"].(map[string]any)
		n, _ := u["prefill_reused_tokens"].(float64)
		answer := out["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
		text, _ := answer["content"].(string)
		think, _ := answer["reasoning_content"].(string)
		return think + "|" + text, int(u["prompt_tokens"].(float64)), int(n)
	}

	black, white := user(color.Gray{Y: 0}), user(color.Gray{Y: 255})
	imgStart := len("user\n") + 2 // <|im_start|> and <|vision_start|> are one id each, and so is every byte of the role line
	cold, prompt, reused := ask(black)
	if reused != 0 {
		t.Fatalf("first request: %d tokens reused, want 0", reused)
	}
	again, _, reused := ask(black)
	if reused != prompt-1 || again != cold {
		t.Errorf("resend: %d of %d tokens reused, replied %q; want %d and %q", reused, prompt, again, prompt-1, cold)
	}
	if _, _, reused := ask(white); reused > imgStart {
		t.Errorf("another image: %d tokens reused, and its image starts at %d", reused, imgStart)
	}
}
