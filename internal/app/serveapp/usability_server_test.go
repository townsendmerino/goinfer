package serveapp

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/chat"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/media"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/stores"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/towers"
	"github.com/townsendmerino/goinfer/pull"
	"github.com/townsendmerino/goinfer/tokenizer"
)

type fakeMultiTurnTower struct {
	tokID int
}

func (f fakeMultiTurnTower) Family() string { return "fake-vl" }
func (f fakeMultiTurnTower) Kind() string   { return "qwen" }
func (f fakeMultiTurnTower) ImageTok() int  { return f.tokID }
func (f fakeMultiTurnTower) Close()         {}
func (f fakeMultiTurnTower) Prep(hiddenDim int, img media.ImageRef) (towers.ImagePrep, error) {
	return towers.ImagePrep{
		N:     2,
		Block: "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>",
		Features: func() ([]float32, error) {
			return make([]float32, 2*max(hiddenDim, 1)), nil
		},
		Hash: 42,
		Grid: [3]int{1, 1, 2},
	}, nil
}

func newFakeVisionModel(t *testing.T) *loadedModel {
	t.Helper()
	tokJSON := `{
  "version": "1.0",
  "added_tokens": [
    {"id": 0, "content": "<|im_start|>", "special": true},
    {"id": 1, "content": "<|im_end|>", "special": true},
    {"id": 2, "content": "<|vision_start|>", "special": true},
    {"id": 3, "content": "<|image_pad|>", "special": true},
    {"id": 4, "content": "<|vision_end|>", "special": true}
  ],
  "model": {
    "type": "BPE",
    "vocab": {
      "<|im_start|>": 0, "<|im_end|>": 1, "<|vision_start|>": 2, "<|image_pad|>": 3, "<|vision_end|>": 4,
      "u": 5, "s": 6, "e": 7, "r": 8, "a": 9, "i": 10, "t": 11, "n": 12,
      "A": 13, "B": 14, "C": 15, "\n": 16, " ": 17, "<unk>": 18, "<bos>": 19, "<eos>": 20, "us": 21
    },
    "merges": ["u s"]
  }
}`
	tk, err := tokenizer.LoadJSONBytes([]byte(tokJSON))
	if err != nil {
		t.Fatalf("LoadJSONBytes: %v", err)
	}
	lm := &loadedModel{
		modelIdentity:     modelIdentity{tk: tk, tmpl: chat.ChatML(), name: "vl", vocab: 22},
		modelModalities:   modelModalities{vision: fakeMultiTurnTower{tokID: 3}},
		modelScriptedSeam: modelScriptedSeam{scripted: []int{14}},
	}
	lm.fakeEngine = scriptedEngine{lm}
	return lm
}

// TestVisionMultiTurn_keepsImageInOriginalTurn verifies that a text-only follow-up after an image turn keeps the
// image placeholder tokens inside Turn 1 (preserving chronological conversation order and Turn 1 prompt-prefix KV
// reuse) across /v1/chat/completions, /v1/messages, and /v1/responses.
func TestVisionMultiTurn_keepsImageInOriginalTurn(t *testing.T) {
	lm := newFakeVisionModel(t)
	s := &server{
		modelRegistry: modelRegistry{models: map[string]*loadedModel{"vl": lm}},
		serverStores:  serverStores{responses: newResponseStore(16), gens: stores.NewGenerationRegistry()},
	}
	imgURI := dataURI("img1")
	imgB64 := base64.StdEncoding.EncodeToString([]byte("img1"))

	capturePrompt := func(run func()) []int {
		var got []int
		lm.onScripted = func(ids []int) { got = slices.Clone(ids) }
		run()
		if len(got) == 0 {
			t.Fatal("generation did not run or captured no prompt IDs")
		}
		return got
	}

	// 1. OpenAI /v1/chat/completions
	turn1Chat := capturePrompt(func() {
		w := httptest.NewRecorder()
		body := `{"model":"vl","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"` + imgURI + `"}},{"type":"text","text":"A"}]}]}`
		s.handleChat(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
		if w.Code != http.StatusOK {
			t.Fatalf("chat turn 1: %d %s", w.Code, w.Body.String())
		}
	})
	turn2Chat := capturePrompt(func() {
		w := httptest.NewRecorder()
		body := `{"model":"vl","messages":[` +
			`{"role":"user","content":[{"type":"image_url","image_url":{"url":"` + imgURI + `"}},{"type":"text","text":"A"}]},` +
			`{"role":"assistant","content":"B"},` +
			`{"role":"user","content":"C"}]}`
		s.handleChat(w, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(body)))
		if w.Code != http.StatusOK {
			t.Fatalf("chat turn 2: %d %s", w.Code, w.Body.String())
		}
	})
	// Turn 1 ends with `<|im_start|>assistant\n`; Turn 2's prompt MUST start with ALL of Turn 1's prompt tokens!
	if len(turn2Chat) <= len(turn1Chat) || !slices.Equal(turn2Chat[:len(turn1Chat)], turn1Chat) {
		t.Errorf("chat multi-turn broke Turn 1 prefix!\nturn1: %v\nturn2: %v", turn1Chat, turn2Chat)
	}

	// 2. Anthropic /v1/messages
	turn1Msg := capturePrompt(func() {
		w := httptest.NewRecorder()
		body := `{"model":"vl","max_tokens":4,"messages":[{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"` + imgB64 + `"}},{"type":"text","text":"A"}]}]}`
		s.handleMessages(w, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
		if w.Code != http.StatusOK {
			t.Fatalf("messages turn 1: %d %s", w.Code, w.Body.String())
		}
	})
	turn2Msg := capturePrompt(func() {
		w := httptest.NewRecorder()
		body := `{"model":"vl","max_tokens":4,"messages":[` +
			`{"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":"image/png","data":"` + imgB64 + `"}},{"type":"text","text":"A"}]},` +
			`{"role":"assistant","content":"B"},` +
			`{"role":"user","content":"C"}]}`
		s.handleMessages(w, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
		if w.Code != http.StatusOK {
			t.Fatalf("messages turn 2: %d %s", w.Code, w.Body.String())
		}
	})
	if len(turn2Msg) <= len(turn1Msg) || !slices.Equal(turn2Msg[:len(turn1Msg)], turn1Msg) {
		t.Errorf("anthropic multi-turn broke Turn 1 prefix!\nturn1: %v\nturn2: %v", turn1Msg, turn2Msg)
	}

	// 3. Responses /v1/responses (via previous_response_id continuation!)
	var resp1ID string
	turn1Resp := capturePrompt(func() {
		w := httptest.NewRecorder()
		body := `{"model":"vl","input":[{"role":"user","content":[{"type":"input_image","image_url":"` + imgURI + `"},{"type":"input_text","text":"A"}]}]}`
		s.handleResponses(w, httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body)))
		if w.Code != http.StatusOK {
			t.Fatalf("responses turn 1: %d %s", w.Code, w.Body.String())
		}
		var out map[string]any
		_ = json.Unmarshal(w.Body.Bytes(), &out)
		resp1ID, _ = out["id"].(string)
	})
	turn2Resp := capturePrompt(func() {
		w := httptest.NewRecorder()
		body := `{"model":"vl","previous_response_id":` + `"` + resp1ID + `"` + `,"input":"C"}`
		s.handleResponses(w, httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body)))
		if w.Code != http.StatusOK {
			t.Fatalf("responses turn 2: %d %s", w.Code, w.Body.String())
		}
	})
	if len(turn2Resp) <= len(turn1Resp) || !slices.Equal(turn2Resp[:len(turn1Resp)], turn1Resp) {
		t.Errorf("responses multi-turn broke Turn 1 prefix!\nturn1: %v\nturn2: %v", turn1Resp, turn2Resp)
	}
}

func TestCrossEncoderReranker_generativeRoutesReturn400NotPanic(t *testing.T) {
	dir := tinyModernBERTCheckpoint(t)
	h, closer, err := NewHandler([]string{"-model", "mb=" + dir})
	if err != nil {
		t.Fatalf("NewHandler: %v", err)
	}
	defer closer.Close()

	for _, c := range []struct {
		path string
		body string
	}{
		{"/v1/chat/completions", `{"model":"mb","messages":[{"role":"user","content":"hi"}]}`},
		{"/v1/completions", `{"model":"mb","prompt":"hi"}`},
		{"/v1/responses", `{"model":"mb","input":"hi"}`},
		{"/v1/messages", `{"model":"mb","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}`},
		{"/v1/messages/count_tokens", `{"model":"mb","messages":[{"role":"user","content":"hi"}]}`},
		{"/v1/jobs", `{"model":"mb","messages":[{"role":"user","content":"hi"}]}`},
	} {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest(http.MethodPost, c.path, strings.NewReader(c.body)))
		if w.Code != http.StatusBadRequest {
			t.Errorf("POST %s: status = %d, want 400 (%s)", c.path, w.Code, w.Body.String())
		}
		if !strings.Contains(w.Body.String(), "cross-encoder reranker") || !strings.Contains(w.Body.String(), "/v1/rerank") {
			t.Errorf("POST %s: body %q does not direct caller to POST /v1/rerank", c.path, w.Body.String())
		}
	}
}

func TestHandleEmbeddings_validatesModelField(t *testing.T) {
	s := newEmbedTestServer() // embedID = "stub-embed"
	s.models = map[string]*loadedModel{"chat-m": {modelIdentity: modelIdentity{name: "chat-m"}}}

	if rr := postEmbed(t, s, `{"input":"hello"}`); rr.Code != http.StatusOK {
		t.Errorf("empty model: status %d, want 200", rr.Code)
	}
	if rr := postEmbed(t, s, `{"model":"stub-embed","input":"hello"}`); rr.Code != http.StatusOK {
		t.Errorf("matching model: status %d, want 200", rr.Code)
	}
	rrUnknown := postEmbed(t, s, `{"model":"wrong-embed","input":"hello"}`)
	if rrUnknown.Code != http.StatusNotFound || !strings.Contains(rrUnknown.Body.String(), "stub-embed") {
		t.Errorf("unknown model: status %d body %q, want 404 naming stub-embed", rrUnknown.Code, rrUnknown.Body.String())
	}
	rrChat := postEmbed(t, s, `{"model":"chat-m","input":"hello"}`)
	if rrChat.Code != http.StatusNotFound || !strings.Contains(rrChat.Body.String(), "stub-embed") || !strings.Contains(rrChat.Body.String(), "/v1/chat/completions") {
		t.Errorf("chat model on /v1/embeddings: status %d body %q, want 404 naming stub-embed and /v1/chat/completions", rrChat.Code, rrChat.Body.String())
	}
}

func TestModelNotFound_crossModalityAndEmptyGenerative(t *testing.T) {
	s := &server{
		modelRegistry: modelRegistry{
			models: map[string]*loadedModel{},
			speech: map[string]*speechModel{"whisper-small": {name: "whisper-small"}},
		},
		embedService: embedService{embed: stubEncoder{dim: 4}, embedID: "nomic-embed"},
	}

	// Whisper model requested on /v1/chat/completions: must NOT say `model "whisper-small" not found (served: whisper-small)`!
	w1 := httptest.NewRecorder()
	s.modelNotFound(w1, "whisper-small")
	b1 := w1.Body.String()
	if strings.Contains(b1, "(served: whisper-small") || strings.Contains(b1, "(served: )") {
		t.Errorf("contradictory or empty served list: %s", b1)
	}
	if !strings.Contains(b1, "/v1/audio/transcriptions") || !strings.Contains(b1, "no generative models loaded") {
		t.Errorf("whisper on chat route should name /v1/audio/transcriptions and no generative models loaded: %s", b1)
	}

	// Unknown model when 0 generative models are loaded: must say `(no generative models loaded)`, never `(served: )`.
	w2 := httptest.NewRecorder()
	s.modelNotFound(w2, "missing")
	if strings.Contains(w2.Body.String(), "(served: )") || !strings.Contains(w2.Body.String(), "(no generative models loaded)") {
		t.Errorf("0 generative models 404 = %s, want (no generative models loaded)", w2.Body.String())
	}

	// Embedding model requested on /v1/messages: names /v1/embeddings.
	w3 := httptest.NewRecorder()
	s.anthropicModelNotFound(w3, "nomic-embed")
	if !strings.Contains(w3.Body.String(), "/v1/embeddings") {
		t.Errorf("embed model on /v1/messages = %s, want /v1/embeddings hint", w3.Body.String())
	}

	// servedNameFor strips .giw and .gguf case-insensitively.
	for in, want := range map[string]string{
		"/models/qwen.giw":              "qwen",
		"/models/Qwen.GIW":              "Qwen",
		"/models/Qwen.GGUF":             "Qwen",
		"/models/Qwen2.5-0.5B-Instruct": "Qwen2.5-0.5B-Instruct",
	} {
		if got := servedNameFor(in); got != want {
			t.Errorf("servedNameFor(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestHaltGate_sdkCompatibleEnvelopesAndRootStatusWithoutWeb(t *testing.T) {
	s := &server{
		cfg:           config{web: false},
		modelRegistry: modelRegistry{models: map[string]*loadedModel{"tiny": {modelIdentity: modelIdentity{name: "tiny"}}}},
		serverStores:  serverStores{gens: stores.NewGenerationRegistry()},
	}
	s.halted.Store(&haltInfo{reason: "maintenance", trigger: "admin"})

	// OpenAI route under haltGate: structured error object + top-level reason.
	wOpenAI := httptest.NewRecorder()
	s.haltGate(func(w http.ResponseWriter, r *http.Request) {})(wOpenAI, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil))
	if wOpenAI.Code != http.StatusServiceUnavailable {
		t.Fatalf("status = %d, want 503", wOpenAI.Code)
	}
	var oai struct {
		Error struct {
			Message string `json:"message"`
			Type    string `json:"type"`
			Code    string `json:"code"`
		} `json:"error"`
		Reason string `json:"reason"`
	}
	if err := json.Unmarshal(wOpenAI.Body.Bytes(), &oai); err != nil {
		t.Fatalf("OpenAI SDK unmarshal failed on haltGate 503 %q: %v", wOpenAI.Body.String(), err)
	}
	if oai.Reason != "maintenance" || oai.Error.Code != "halted" || !strings.Contains(oai.Error.Message, "maintenance") {
		t.Errorf("OpenAI haltGate 503 = %+v", oai)
	}

	// Anthropic route under haltGate: Anthropic error envelope + reason.
	wAnth := httptest.NewRecorder()
	s.haltGate(func(w http.ResponseWriter, r *http.Request) {})(wAnth, httptest.NewRequest(http.MethodPost, "/v1/messages", nil))
	if wAnth.Code != http.StatusServiceUnavailable {
		t.Fatalf("status = %d, want 503", wAnth.Code)
	}
	var anth struct {
		Type  string `json:"type"`
		Error struct {
			Type    string `json:"type"`
			Message string `json:"message"`
		} `json:"error"`
		Reason string `json:"reason"`
	}
	if err := json.Unmarshal(wAnth.Body.Bytes(), &anth); err != nil {
		t.Fatalf("Anthropic SDK unmarshal failed on haltGate 503 %q: %v", wAnth.Body.String(), err)
	}
	if anth.Type != "error" || anth.Error.Type != "overloaded_error" || anth.Reason != "maintenance" {
		t.Errorf("Anthropic haltGate 503 = %+v", anth)
	}

	// GET / when !cfg.web returns helpful status response (while GET /other still 404s).
	mux, _ := s.routes(s.cfg, "", io.Discard)
	wRoot := httptest.NewRecorder()
	mux.ServeHTTP(wRoot, httptest.NewRequest(http.MethodGet, "/", nil))
	if wRoot.Code != http.StatusOK {
		t.Fatalf("GET / without -web: status = %d, want 200 (%s)", wRoot.Code, wRoot.Body.String())
	}
	for _, want := range []string{"tiny", "/v1/models", "/health", "-web"} {
		if !strings.Contains(wRoot.Body.String(), want) {
			t.Errorf("GET / without -web missing %q: %s", want, wRoot.Body.String())
		}
	}
	wOther := httptest.NewRecorder()
	mux.ServeHTTP(wOther, httptest.NewRequest(http.MethodGet, "/nonexistent", nil))
	if wOther.Code != http.StatusNotFound {
		t.Errorf("GET /nonexistent: status = %d, want 404", wOther.Code)
	}
}

func TestSampling_minPWireFieldAndValidation(t *testing.T) {
	var req chatReq
	if err := json.Unmarshal([]byte(`{"model":"m","min_p":0.08,"messages":[{"role":"user","content":"hi"}]}`), &req); err != nil {
		t.Fatal(err)
	}
	if req.MinP == nil || *req.MinP != 0.08 {
		t.Fatalf("chatReq MinP = %v, want 0.08", req.MinP)
	}
	lm := &loadedModel{}
	gr, err := lm.prepare(req.Sampling, []int{1, 2}, false)
	if err != nil || gr.sp.MinP != 0.08 {
		t.Fatalf("prepare(min_p=0.08) = (%v, %v), want sp.MinP=0.08", gr.sp.MinP, err)
	}
	for _, bad := range []float64{-0.01, 1.01} {
		if _, err := lm.prepare(sampling{MinP: &bad}, []int{1}, false); err == nil || !strings.Contains(err.Error(), "min_p") {
			t.Errorf("prepare(min_p=%v) err = %v, want range error naming min_p", bad, err)
		}
	}
}

func TestServeCLI_subcommandsHelpOutputAndHFToken(t *testing.T) {
	// `models` subcommand exits 0 and prints curated models on stdout.
	code, out, errOut := runMain(t, "models")
	if code != 0 || !strings.Contains(out, "pull") || errOut != "" {
		t.Errorf("serve models: exit=%d stdout=%dB stderr=%q", code, len(out), errOut)
	}

	// `fit -h` and `cache -h` dispatch to fitcmd.Run and pullcmd.RunCache rather than failing as unrecognized args.
	fcode, fout, ferr := runMain(t, "fit", "-h")
	if (fcode != 0 && fcode != 2) || !strings.Contains(fout+ferr, "show how this checkpoint would be placed") {
		t.Errorf("serve fit -h: exit=%d out=%q err=%q", fcode, fout, ferr)
	}
	ccode, cout, cerr := runMain(t, "cache", "-h")
	if (ccode != 0 && ccode != 2) || strings.Contains(cout+cerr, "unrecognized argument") {
		t.Errorf("serve cache -h: exit=%d out=%q err=%q", ccode, cout, cerr)
	}

	// Missing --model/--web prints shortHelp (not the 500-line flag dump) and exits 2.
	mcode, _, mstderr := runMain(t)
	if mcode != 2 || strings.Contains(mstderr, "All ") || !strings.Contains(mstderr, "Flags for a first run:") {
		t.Errorf("serve with no args: exit=%d stderr len=%d:\n%s", mcode, len(mstderr), mstderr)
	}

	// Default HF_TOKEN is attached to ctx before model resolution.
	t.Setenv("HF_TOKEN", "hf_test_secret_token")
	origResolve := resolveEmbedModel
	t.Cleanup(func() { resolveEmbedModel = origResolve })
	sawAuth := ""
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sawAuth = r.Header.Get("Authorization")
		w.WriteHeader(http.StatusUnauthorized)
	}))
	defer srv.Close()
	resolveEmbedModel = func(ctx context.Context, spec string) (string, error) {
		// Verify pull.CheckAccess / pull HTTP requests under ctx carry the token to huggingface.co.
		c := &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
			sawAuth = req.Header.Get("Authorization")
			return &http.Response{StatusCode: http.StatusUnauthorized, Body: io.NopCloser(strings.NewReader("unauthorized"))}, nil
		})}
		_ = pull.CheckAccess(pull.WithHTTPClient(ctx, c), "gated/repo")
		return "", io.ErrUnexpectedEOF
	}
	_, _ = newServerCtx(context.Background(), config{embedPath: "hf:gated/repo:safetensors"})
	if sawAuth != "Bearer hf_test_secret_token" {
		t.Errorf("resolveEmbedModel ctx sent Authorization %q, want Bearer hf_test_secret_token", sawAuth)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }
