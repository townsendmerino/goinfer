package serveapp

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/app/serveapp/jobs"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/stores"
)

// One batch may hold stores.MaxBatchLines requests; the body cap alone admits millions of minimal lines, each a goroutine and a parsed request.
// No model is needed: the 413 is decided before any line runs.
func TestBatches_lineCountIsCapped(t *testing.T) {
	srv := &server{serverStores: serverStores{files: stores.NewFileStore(8, 0), batches: stores.NewBatchStore(8)}}
	ts := httptest.NewServer(batchesTestMux(srv))
	defer ts.Close()

	rows := make([]string, stores.MaxBatchLines+1)
	for i := range rows {
		rows[i] = fmt.Sprintf(`{"custom_id":"c%d","method":"POST","url":"/v1/chat/completions","body":{}}`, i)
	}
	fileID := uploadJSONLFile(t, ts, "big.jsonl", rows)
	resp := postJSON(t, ts.URL+"/v1/batches", map[string]any{"input_file_id": fileID, "endpoint": "/v1/chat/completions", "completion_window": "24h"})
	defer resp.Body.Close()
	var oa struct {
		Error struct{ Message string } `json:"error"`
	}
	_ = json.NewDecoder(resp.Body).Decode(&oa)
	if resp.StatusCode != http.StatusRequestEntityTooLarge || !strings.Contains(oa.Error.Message, "at most") {
		t.Errorf("OpenAI dialect: status %d, message %q; want 413 naming the cap", resp.StatusCode, oa.Error.Message)
	}

	reqs := make([]map[string]any, stores.MaxBatchLines+1)
	for i := range reqs {
		reqs[i] = map[string]any{"custom_id": fmt.Sprintf("c%d", i), "params": map[string]any{}}
	}
	resp2 := postJSON(t, ts.URL+"/v1/messages/batches", map[string]any{"requests": reqs})
	defer resp2.Body.Close()
	if resp2.StatusCode != http.StatusRequestEntityTooLarge {
		t.Errorf("Anthropic dialect: status %d, want 413", resp2.StatusCode)
	}
	if n := srv.batches.Len(); n != 0 {
		t.Errorf("a refused batch must not be created (%d in the store)", n)
	}
	if batchTooLarge(httptest.NewRecorder(), stores.MaxBatchLines) {
		t.Errorf("a batch of exactly %d lines must be accepted", stores.MaxBatchLines)
	}
}

// panicsOnAdmission is a model that panics when a request claims a place in its queue: the claim sends on a closed channel.
func panicsOnAdmission(t *testing.T) *loadedModel {
	q := make(chan struct{})
	close(q)
	return &loadedModel{modelIdentity: modelIdentity{tk: scriptTokenizer(t), name: "m"}, modelConcurrency: modelConcurrency{queue: q}}
}

// A panic in a spawned goroutine is not recovered by net/http: it ends the process. Each test below drives the REAL goroutine body
// (runBatchChatLine, runJob, finalizeBatch) with state that makes the body itself panic, and fails if the body loses its recovery.
//
// A test's deliberate panic must be one Go raises (a closed channel, a nil map, an explicit panic), never a nil dereference or
// another hardware fault: on a Windows host with AMX the fault overruns the goroutine's stack and ends the test binary
// (golang/go#81238).
func TestPanicGuard_runBatchChatLineFailsAloneAndTheBatchStillFinalizes(t *testing.T) {
	js, err := jobs.NewStore("", 8)
	if err != nil {
		t.Fatal(err)
	}
	s := &server{modelRegistry: modelRegistry{models: map[string]*loadedModel{"m": panicsOnAdmission(t)}}, serverStores: serverStores{jobs: js}}
	bs := stores.NewBatchStore(4)
	b := bs.Create("openai_chat", "/v1/chat/completions", "24h", "file_x", []string{"a", "b"})
	good := chatReq{} // an empty request fails validation before it reaches the registry: line b is an ordinary 400
	bad := chatReq{Model: "m", Messages: []chatMessage{{Role: "user", Content: json.RawMessage(`"hi"`)}}}
	go runBatchChatLine(s, b, 0, bad)
	go runBatchChatLine(s, b, 1, good)
	b.Wait()
	if r := b.ResultAt(0); r.CustomID != "a" || r.StatusCode != 500 || r.ErrMsg != "internal error" {
		t.Errorf("the panicking line's result = %+v; want a 500 'internal error' under its own custom_id, set before the batch could finalize", r)
	}
	if r := b.ResultAt(1); r.CustomID != "b" || r.StatusCode != 400 {
		t.Errorf("the other line's result was disturbed: %+v", r)
	}
}

func TestPanicGuard_runJobFailsTheJobAndClosesItsStream(t *testing.T) {
	js, err := jobs.NewStore("", 8)
	if err != nil {
		t.Fatal(err)
	}
	s := &server{serverStores: serverStores{jobs: js}}
	js.CreatePending("job_p", "m", nil)
	released := false
	runJob(s, panicsOnAdmission(t), func() { released = true }, genRequest{id: "job_p"}, admissionRecord{}, 1)
	if !released {
		t.Error("the model was not released after the panic: an /admin unload would wait on it forever")
	}
	j, ok := js.Snapshot("job_p")
	if !ok || j.State != jobs.Failed || j.Error != "internal error" {
		t.Fatalf("job after a panic: ok=%v %+v; want failed with 'internal error'", ok, j)
	}
	log := js.EventLog("job_p")
	if log == nil {
		t.Fatal("no event log")
	}
	events, _, done := log.Snapshot(0)
	if !done || len(events) == 0 {
		t.Errorf("the event stream: done=%v events=%d; want closed with the failure events written", done, len(events))
	}
}

func TestPanicGuard_finalizeBatchMarksTheBatchFailed(t *testing.T) {
	// A zero FileStore: storing the output file writes to its nil map.
	s := &server{serverStores: serverStores{batches: stores.NewBatchStore(4), files: &stores.FileStore{}}}
	b := s.batches.Create("openai_chat", "/v1/chat/completions", "24h", "f", []string{"a"})
	b.SetResult(0, stores.LineError("a", 400, "invalid_request_error", "x"))
	b.DoneLine()
	s.finalizeBatch(b.ID)
	if b.Status() != "failed" || b.CompletedAt() == nil {
		t.Errorf("batch after a finalizer panic: status %q, completed %v; want failed and stamped", b.Status(), b.CompletedAt())
	}
}

// A request may carry at most maxStopSequences stop strings and maxToolsPerRequest tools: each is matched or branched on at every
// generated token, so their count multiplies the cost of the whole generation. prepare is the one place every dialect's stop reaches.
func TestRequestAmplifiers_stopAndToolCountsAreCapped(t *testing.T) {
	lm := &loadedModel{modelIdentity: modelIdentity{name: "m"}}
	stops := func(n int) json.RawMessage {
		a := make([]string, n)
		for i := range a {
			a[i] = fmt.Sprintf("s%d", i)
		}
		b, _ := json.Marshal(a)
		return b
	}
	if _, err := lm.prepare(sampling{Stop: stops(maxStopSequences + 1)}, []int{1}, false); err == nil || !strings.Contains(err.Error(), "stop accepts at most") {
		t.Errorf("%d stop strings: err = %v, want a refusal naming the cap", maxStopSequences+1, err)
	}
	if _, err := lm.prepare(sampling{Stop: stops(maxStopSequences)}, []int{1}, false); err != nil && strings.Contains(err.Error(), "stop accepts") {
		t.Errorf("%d stop strings must be accepted, got %v", maxStopSequences, err)
	}
	if err := checkToolCount(maxToolsPerRequest + 1); err == nil {
		t.Errorf("%d tools accepted", maxToolsPerRequest+1)
	}
	if err := checkToolCount(maxToolsPerRequest); err != nil {
		t.Errorf("%d tools refused: %v", maxToolsPerRequest, err)
	}
}
