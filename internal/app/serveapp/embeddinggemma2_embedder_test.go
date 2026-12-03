package serveapp

import (
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/embeddinggemma2"
)

// taskStub is a taskEmbedder with EmbeddingGemma 2's query/document prompts and one more. It records the prompt each
// call was given, so a test can see which one the handler chose.
type taskStub struct {
	stubEncoder
	prompts map[string]string
	last    *string
}

func (e taskStub) PromptNames() []string {
	return slices.Sorted(maps.Keys(e.prompts))
}

func (e taskStub) PromptText(name string) (string, error) {
	if p, ok := e.prompts[name]; ok {
		return p, nil
	}
	return "", fmt.Errorf("unknown task %q; this model's tasks are %s, or none", name, strings.Join(e.PromptNames(), ", "))
}

func (e taskStub) EncodeTasks(texts []string, prompt string) ([][]float32, []int, error) {
	*e.last = prompt
	vecs := make([][]float32, len(texts))
	counts := make([]int, len(texts))
	for i := range texts {
		vecs[i], counts[i] = e.vec(), 3
	}
	return vecs, counts, nil
}

// truncStub is a taskStub that can cut: it records whether the handler asked it to.
type truncStub struct {
	taskStub
	truncated *bool
}

func (e truncStub) EncodeTasksTruncated(texts []string, prompt string) ([][]float32, []int, error) {
	*e.truncated = true
	return e.EncodeTasks(texts, prompt)
}

// TestEmbeddings_truncate: "truncate": true goes to an embedder that can cut, and only then; an embedder that can't
// takes the request as before (it cuts at its own max length already).
func TestEmbeddings_truncate(t *testing.T) {
	for _, c := range []struct {
		body string
		want bool
	}{
		{`{"input":"a"}`, false},
		{`{"input":"a","truncate":false}`, false},
		{`{"input":"a","truncate":true,"input_type":"document"}`, true},
	} {
		s, last := newTaskTestServer()
		cut := new(bool)
		s.embed = truncStub{taskStub: s.embed.(taskStub), truncated: cut}
		if rr := postEmbed(t, s, c.body); rr.Code != 200 {
			t.Fatalf("%s: status %d: %s", c.body, rr.Code, rr.Body.String())
		}
		if *cut != c.want {
			t.Errorf("%s: truncated %v, want %v", c.body, *cut, c.want)
		}
		if *last == "<not called>" {
			t.Errorf("%s: never encoded", c.body)
		}
	}
	s, last := newTaskTestServer()
	if rr := postEmbed(t, s, `{"input":"a","truncate":true}`); rr.Code != 200 || *last == "<not called>" {
		t.Errorf("truncate on an embedder that can't cut: status %d", rr.Code)
	}
}

// TestLoadEncoder_maxTokensOnlyForEG2: -embed-max-tokens on a model with no token limit setting fails at startup
// rather than being ignored.
func TestLoadEncoder_maxTokensOnlyForEG2(t *testing.T) {
	var s server
	err := s.loadEncoder(config{embedPath: t.TempDir(), embedMaxTokens: 513})
	if err == nil || !strings.Contains(err.Error(), "-embed-max-tokens") {
		t.Errorf("loadEncoder: %v, want a refusal naming -embed-max-tokens", err)
	}
}

func newTaskTestServer() (*server, *string) {
	last := new(string)
	*last = "<not called>"
	enc := taskStub{dim: 8, last: last, prompts: map[string]string{
		"query": "task: search result | query: ", "document": "title: none | text: ", "STS": "task: sentence similarity | query: ",
	}}
	return &server{embedService: embedService{embed: enc, embedDim: 8, embedID: "eg2", embedWidths: []int{8, 4, 2}}}, last
}

// TestEmbeddings_taskPromptChoice is Gate 3's prompt rule ( owner
// decision): with no task and no input_type the model gets no prompt (sentence-transformers' own default);
// input_type maps onto the model's query and document prompts; task names any of its prompts, and "none" means
// none. The prompt applied is echoed in goinfer_task and the X-Goinfer-Embedding-Task header.
func TestEmbeddings_taskPromptChoice(t *testing.T) {
	for _, c := range []struct {
		body, wantPrompt, wantName string
	}{
		{`{"input":"a"}`, "", "none"},
		{`{"input":"a","input_type":"query"}`, "query", "query"},
		{`{"input":"a","input_type":"document"}`, "document", "document"},
		{`{"input":"a","task":"STS"}`, "STS", "STS"},
		{`{"input":"a","task":"none","input_type":"query"}`, "", "none"},
		{`{"input":"a","task":"STS","input_type":"query"}`, "STS", "STS"},
	} {
		s, last := newTaskTestServer()
		rr := postEmbed(t, s, c.body)
		if rr.Code != 200 {
			t.Fatalf("%s: status %d: %s", c.body, rr.Code, rr.Body.String())
		}
		if *last != c.wantPrompt {
			t.Errorf("%s: encoded under prompt %q, want %q", c.body, *last, c.wantPrompt)
		}
		var resp struct {
			Task struct{ Name, Prompt string } `json:"goinfer_task"`
		}
		if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
			t.Fatal(err)
		}
		if resp.Task.Name != c.wantName || rr.Header().Get("X-Goinfer-Embedding-Task") != c.wantName {
			t.Errorf("%s: echoed task %q (header %q), want %q", c.body, resp.Task.Name, rr.Header().Get("X-Goinfer-Embedding-Task"), c.wantName)
		}
		if wantText, _ := s.embed.(taskEmbedder).PromptText(c.wantPrompt); c.wantPrompt != "" && resp.Task.Prompt != wantText {
			t.Errorf("%s: echoed prompt %q, want %q", c.body, resp.Task.Prompt, wantText)
		}
	}
}

// TestEmbeddings_taskRefusals: an unknown task is a 400 naming the model's tasks; a task sent to an embedder with no
// task prompts is a 400 too, not silently ignored.
func TestEmbeddings_taskRefusals(t *testing.T) {
	s, _ := newTaskTestServer()
	rr := postEmbed(t, s, `{"input":"a","task":"Retrieval"}`)
	if rr.Code != 400 || !strings.Contains(rr.Body.String(), "STS, document, query") {
		t.Errorf("unknown task: status %d, body %s (want 400 naming the tasks)", rr.Code, rr.Body.String())
	}
	rr = postEmbed(t, newEmbedTestServer(), `{"input":"a","task":"query"}`)
	if rr.Code != 400 || !strings.Contains(rr.Body.String(), "no named task prompts") {
		t.Errorf("task on a plain encoder: status %d, body %s (want 400)", rr.Code, rr.Body.String())
	}
	if rr := postEmbed(t, newEmbedTestServer(), `{"input":"a"}`); rr.Code != 200 || strings.Contains(rr.Body.String(), "goinfer_task") {
		t.Errorf("a plain encoder's response: status %d, body %s (want 200 with no goinfer_task)", rr.Code, rr.Body.String())
	}
}

// TestEmbeddings_matryoshkaWidthSet: with a trained width set, dimensions takes exactly those widths and names them
// when refused, and the returned vector has the asked width.
func TestEmbeddings_matryoshkaWidthSet(t *testing.T) {
	s, _ := newTaskTestServer()
	for _, d := range []int{8, 4, 2} {
		rr := postEmbed(t, s, fmt.Sprintf(`{"input":"a","dimensions":%d}`, d))
		var resp struct {
			Data []struct{ Embedding []float32 } `json:"data"`
		}
		if rr.Code != 200 || json.Unmarshal(rr.Body.Bytes(), &resp) != nil || len(resp.Data[0].Embedding) != d {
			t.Errorf("dimensions %d: status %d, body %s", d, rr.Code, rr.Body.String())
		}
	}
	for _, d := range []int{3, 6, 1} {
		rr := postEmbed(t, s, fmt.Sprintf(`{"input":"a","dimensions":%d}`, d))
		if rr.Code != 400 || !strings.Contains(rr.Body.String(), "[8 4 2]") {
			t.Errorf("dimensions %d: status %d, body %s (want 400 naming [8 4 2])", d, rr.Code, rr.Body.String())
		}
	}
}

// TestLoadEmbeddingGemma2_refusesAQuantItCannotHonour: -embed-quant q8 on an EmbeddingGemma 2 checkpoint is refused by
// name before anything loads, not dropped (the M-17 class).
func TestLoadEmbeddingGemma2_refusesAQuantItCannotHonour(t *testing.T) {
	s := &server{}
	err := s.loadEmbeddingGemma2(config{embedPath: "../../../testdata/embeddinggemma2-tiny", embedQuant: "q8"})
	if err == nil || !strings.Contains(err.Error(), "f32 only") {
		t.Fatalf("q8: %v, want a refusal naming f32", err)
	}
	if s.embed != nil {
		t.Fatal("an embedder was attached after the refusal")
	}
}

// TestLoadEmbeddingGemma2_refusesAnUnknownResize: an -embed-image-resize the encoder does not have is refused by name
// before anything loads (the tiny fixture has no tokenizer, so reaching the load would fail differently).
func TestLoadEmbeddingGemma2_refusesAnUnknownResize(t *testing.T) {
	s := &server{}
	err := s.loadEmbeddingGemma2(config{embedPath: "../../../testdata/embeddinggemma2-tiny", embedResize: "lanczos"})
	if err == nil || !strings.Contains(err.Error(), "-embed-image-resize") || !strings.Contains(err.Error(), "bicubic") {
		t.Fatalf("lanczos: %v, want a refusal naming the flag and the choices", err)
	}
	if s.embed != nil {
		t.Fatal("an embedder was attached after the refusal")
	}
}

// TestIsEmbeddingGemma2: the dispatch in loadEncoder recognises the checkpoint by its config.json, and nothing else.
func TestIsEmbeddingGemma2(t *testing.T) {
	if !isEmbeddingGemma2("../../../testdata/embeddinggemma2-tiny") {
		t.Error("the tiny EmbeddingGemma 2 fixture is not recognised")
	}
	if isEmbeddingGemma2(t.TempDir()) {
		t.Error("an empty directory is recognised")
	}
}

// eg2AccelStub stands in for the encoder in chooseEG2Device's test: err, when set, is what UseAccelerator returns.
type eg2AccelStub struct {
	err  error
	used []string
}

func (s *eg2AccelStub) UseAccelerator(name string) (embeddinggemma2.Accelerator, error) {
	s.used = append(s.used, name)
	return nil, s.err
}

// TestChooseEG2Device: serve puts EmbeddingGemma 2 on Metal when its backend resolved to metal, falls back to the CPU
// with the reason when Metal declines (and refuses instead under -require-backend), and runs it on the CPU, saying so,
// for every other backend.
func TestChooseEG2Device(t *testing.T) {
	ok := &eg2AccelStub{}
	if where, err := chooseEG2Device(ok, "metal", false); err != nil || where != "Metal" || len(ok.used) != 1 || ok.used[0] != "metal" {
		t.Errorf("metal: %q %v %v", where, err, ok.used)
	}
	bad := &eg2AccelStub{err: errors.New("no device")}
	if where, err := chooseEG2Device(bad, "metal", false); err != nil || !strings.Contains(where, "Metal declined: no device") {
		t.Errorf("metal declined: %q %v", where, err)
	}
	if _, err := chooseEG2Device(bad, "metal", true); err == nil {
		t.Error("metal declined under -require-backend did not refuse")
	}
	for _, be := range []string{"cpu", ""} {
		s := &eg2AccelStub{}
		if where, err := chooseEG2Device(s, be, true); err != nil || where != "CPU" || len(s.used) != 0 {
			t.Errorf("%q: %q %v %v", be, where, err, s.used)
		}
	}
	s := &eg2AccelStub{}
	if where, err := chooseEG2Device(s, "cuda", false); err != nil || !strings.Contains(where, "Metal only") || len(s.used) != 0 {
		t.Errorf("cuda: %q %v %v", where, err, s.used)
	}
	if _, err := chooseEG2Device(s, "cuda", true); err == nil {
		t.Error("cuda under -require-backend did not refuse")
	}
}

// TestEmbedFlagsErr: -embed-max-tokens is refused without -embed-model and out of range. Through newServer, the refusal comes
// before anything loads: with a model and an embedding model that do not exist, the flag's error is still the one returned.
func TestEmbedFlagsErr(t *testing.T) {
	for _, c := range []struct {
		cfg  config
		want string
	}{
		{config{}, ""},
		{config{embedPath: "m", embedMaxTokens: 513}, ""},
		{config{embedMaxTokens: 513}, "needs -embed-model"},
		{config{embedPath: "m", embedMaxTokens: 2}, "3 to 8192"},
		{config{embedPath: "m", embedMaxTokens: 8193}, "3 to 8192"},
	} {
		err := embedFlagsErr(c.cfg)
		if (c.want == "") != (err == nil) || err != nil && !strings.Contains(err.Error(), c.want) {
			t.Errorf("%+v: %v, want %q", c.cfg, err, c.want)
		}
	}
	missing := filepath.Join(t.TempDir(), "missing")
	for _, c := range []struct {
		cfg  config
		want string
	}{
		{config{models: modelFlag{{name: "m", path: missing}}, embedMaxTokens: 513}, "needs -embed-model"},
		{config{models: modelFlag{{name: "m", path: missing}}, embedPath: missing, embedMaxTokens: 2}, "3 to 8192"},
	} {
		if _, err := newServer(c.cfg); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("newServer, -embed-max-tokens %d with nothing to load: %v, want the flag's refusal %q", c.cfg.embedMaxTokens, err, c.want)
		}
	}
}

// limitStub is a task embedder with a token limit, as EmbeddingGemma 2 has: an input over it is refused, or cut when asked, and
// each input counts as the tokens embedded.
type limitStub struct{ taskStub }

const limitStubMax = 5

func (e limitStub) EncodeTasks(texts []string, prompt string) ([][]float32, []int, error) {
	vecs, counts, _ := e.taskStub.EncodeTasks(texts, prompt)
	for i, t := range texts {
		if len(t) > limitStubMax {
			return nil, nil, fmt.Errorf("input %d: input is %d tokens, over this encoder's %d-token limit", i, len(t), limitStubMax)
		}
		counts[i] = len(t)
	}
	return vecs, counts, nil
}

func (e limitStub) EncodeTasksTruncated(texts []string, prompt string) ([][]float32, []int, error) {
	vecs, counts, _ := e.taskStub.EncodeTasks(texts, prompt)
	for i, t := range texts {
		counts[i] = min(len(t), limitStubMax)
	}
	return vecs, counts, nil
}

// TestEmbeddings_truncateStatusAndUsage: over the limit, a request without truncate is a 400 naming the limit; with it, a 200
// whose usage counts the tokens embedded, not the tokens sent.
func TestEmbeddings_truncateStatusAndUsage(t *testing.T) {
	s, _ := newTaskTestServer()
	s.embed = limitStub{s.embed.(taskStub)}
	if rr := postEmbed(t, s, `{"input":["abcdefghij"],"input_type":"document"}`); rr.Code != 400 || !strings.Contains(rr.Body.String(), "5-token limit") {
		t.Errorf("over the limit: status %d: %s", rr.Code, rr.Body.String())
	}
	rr := postEmbed(t, s, `{"input":["abcdefghij","abc"],"input_type":"document","truncate":true}`)
	if rr.Code != 200 {
		t.Fatalf("truncate: status %d: %s", rr.Code, rr.Body.String())
	}
	var resp struct {
		Usage struct {
			Prompt int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := json.Unmarshal(rr.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if resp.Usage.Prompt != limitStubMax+3 {
		t.Errorf("usage %d tokens, want %d (the cut input's %d and the other's 3)", resp.Usage.Prompt, limitStubMax+3, limitStubMax)
	}
}
