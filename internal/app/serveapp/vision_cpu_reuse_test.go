package serveapp

import (
	"bytes"
	"encoding/base64"
	"hash/fnv"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towers"
	"github.com/townsendmerino/goinfer/tokenizer"
)

// tinyQwenTower stands in for a Qwen2.5-VL tower: every image is an 8x8 patch grid, so tinyQwenRows merged rows, whose
// values follow from its bytes.
type tinyQwenTower struct{ tok int }

const (
	tinyQwenPad  = "<|image_pad|>"
	tinyQwenRows = 16
)

func (w tinyQwenTower) Family() string { return "tiny" }
func (w tinyQwenTower) Kind() string   { return "qwen" }
func (w tinyQwenTower) ImageTok() int  { return w.tok }
func (w tinyQwenTower) Close()         {}
func (w tinyQwenTower) DeepSets() int  { return 0 }
func (w tinyQwenTower) Grid() *towers.QwenGrid {
	return &towers.QwenGrid{Merge: 2, ImgTok: w.tok}
}
func (w tinyQwenTower) Features([]float32, [3]int) ([]float32, error) { panic("not called") }

func (w tinyQwenTower) Prep(hidden int, img imageRef) (towers.ImagePrep, error) {
	h := fnv.New64a()
	h.Write(img.Data)
	sum := h.Sum64()
	return towers.ImagePrep{N: tinyQwenRows, Block: strings.Repeat(tinyQwenPad, tinyQwenRows), Hash: sum, Grid: [3]int{1, 8, 8}, Features: func() ([]float32, error) {
		f := make([]float32, tinyQwenRows*hidden)
		for i := range f {
			f[i] = float32((sum>>(i%56))&7) * 0.1
		}
		return f, nil
	}}, nil
}

// TestChat_cpuImageTurnsReuseTheirPrefix: through the chat route on a CPU model, a byte-identical resend of an image request
// reports all but its last row reused and replies the same, and another image under the same text reuses none of the image's. With one session every
// request meets the same one; with two, serve's pick between it and a fresh one is under test too.
func TestChat_cpuImageTurnsReuseTheirPrefix(t *testing.T) {
	m, err := decoder.Load("../../../testdata/qwen25vl-tiny", decoder.Options{Backend: "cpu"})
	if err != nil {
		t.Fatalf("load the committed fixture: %v", err)
	}
	t.Cleanup(func() { m.Close() })
	tk := keepTokenizer(t, tinyQwenPad)
	pad, ok := tk.TokenID(tinyQwenPad)
	if !ok || pad >= m.Config().VocabSize {
		t.Fatalf("image token %d, %v: the model has %d ids", pad, ok, m.Config().VocabSize)
	}
	for _, sessions := range []int{1, 2} {
		t.Run(strconv.Itoa(sessions)+" sessions", func(t *testing.T) { checkCPUImageReuse(t, m, tk, pad, sessions) })
	}
}

func checkCPUImageReuse(t *testing.T, m *decoder.Model, tk *tokenizer.Tokenizer, pad, sessions int) {
	s := &server{}
	lm := &loadedModel{modelIdentity: modelIdentity{tk: tk, name: "m", model: m}, modelModalities: modelModalities{vision: tinyQwenTower{pad}}}
	lm.sessions = newSessionLRU(m, sessions, 0, "fp")
	lm.tmpl = s.cfg.tuneTemplate(qwen35Template(t))
	s.models = map[string]*loadedModel{"m": lm}
	ts := httptest.NewServer(http.HandlerFunc(s.handleChat))
	defer ts.Close()

	user := func(c color.Gray) map[string]any {
		im := image.NewGray(image.Rect(0, 0, 1, 1))
		im.SetGray(0, 0, c)
		var b bytes.Buffer
		if err := png.Encode(&b, im); err != nil {
			t.Fatal(err)
		}
		uri := "data:image/png;base64," + base64.StdEncoding.EncodeToString(b.Bytes())
		return map[string]any{"role": "user", "content": []any{
			map[string]any{"type": "image_url", "image_url": map[string]any{"url": uri}}, map[string]any{"type": "text", "text": "what?"}}}
	}
	ask := func(msgs ...any) (reply string, prompt, reused int) {
		t.Helper()
		out := postScripted(t, ts.URL, map[string]any{"model": "m", "max_tokens": 3, "temperature": 0, "messages": msgs})[0]
		u := out["usage"].(map[string]any)
		n, _ := u["prefill_reused_tokens"].(float64)
		msg := out["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
		text, _ := msg["content"].(string)
		think, _ := msg["reasoning_content"].(string)
		return think + "|" + text, int(u["prompt_tokens"].(float64)), int(n)
	}

	black, white := user(color.Gray{Y: 0}), user(color.Gray{Y: 255})
	imgStart := len("user\n") + 1 // <|im_start|> is one id, and every other byte before the image one each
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
