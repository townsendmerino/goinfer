package serveapp

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/inproc"
)

// TestChatTemplateFlag_rendersThroughTheChosenTemplate: a chat request is prompted through the renderer
// --chat-template and a --model entry's chat-template= choose. The tiny checkpoint's ChatML template gives the same
// prompt natively and through the Jinja engine; a template file with a longer preamble gives a prompt longer by that
// preamble, one token per character; a mode that cannot be honored fails the load.
func TestChatTemplateFlag_rendersThroughTheChosenTemplate(t *testing.T) {
	const preamble = "PREAMBLE:"
	file := filepath.Join(t.TempDir(), "mine.jinja")
	if err := os.WriteFile(file, []byte(preamble+tinyChatTemplate), 0o644); err != nil {
		t.Fatal(err)
	}
	ckpt := tinyChatCheckpoint(t)
	promptTokens := func(args ...string) int {
		t.Helper()
		h, closer, err := NewHandler(append([]string{"-backend", "cpu", "-quant", "int8int8"}, args...))
		if err != nil {
			t.Fatalf("NewHandler %v: %v", args, err)
		}
		defer closer.Close()
		c := &http.Client{Transport: inproc.Transport(h)}
		resp := inprocChat(t, c, context.Background(), `{"model":"tiny","max_tokens":1,"temperature":0,"messages":[{"role":"user","content":"hi"}]}`)
		raw, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		var out struct {
			Usage struct {
				PromptTokens int `json:"prompt_tokens"`
			} `json:"usage"`
		}
		if err := json.Unmarshal(raw, &out); err != nil || resp.StatusCode != 200 {
			t.Fatalf("%v: %d %s", args, resp.StatusCode, raw)
		}
		return out.Usage.PromptTokens
	}
	native := promptTokens("-model", "tiny="+ckpt)
	if got := promptTokens("-model", "tiny="+ckpt, "-chat-template", "jinja"); got != native {
		t.Errorf("-chat-template jinja: %d prompt tokens, native %d", got, native)
	}
	if got := promptTokens("-model", "tiny="+ckpt+",chat-template=jinja"); got != native {
		t.Errorf("chat-template=jinja: %d prompt tokens, native %d", got, native)
	}
	if got := promptTokens("-model", "tiny="+ckpt+",chat-template=@"+file, "-chat-template", "native"); got != native+len(preamble) {
		t.Errorf("chat-template=@file: %d prompt tokens, want %d", got, native+len(preamble))
	}
	for _, args := range [][]string{
		{"-model", "tiny=" + ckpt, "-chat-template", "chatm1"},
		{"-model", "tiny=" + ckpt + ",chat-template=@" + file + ".nope"},
		{"-model", "tiny=" + ckpt + ",chat-template="},
	} {
		if _, closer, err := NewHandler(append([]string{"-backend", "cpu", "-quant", "int8int8"}, args...)); err == nil {
			closer.Close()
			t.Errorf("%v: loaded", args)
		} else if !strings.Contains(err.Error(), "chat") {
			t.Errorf("%v: %v does not name the chat template", args, err)
		}
	}
}
