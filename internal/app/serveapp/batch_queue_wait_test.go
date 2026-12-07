package serveapp

import (
	"encoding/json"
	"fmt"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/app/serveapp/jobs"
	"github.com/townsendmerino/goinfer/internal/app/serveapp/stores"
)

// batchQueueServer is a server with one scripted model "m" whose turn is held by an interactive request, so batch
// lines find its queue (-max-concurrent 1, -max-queue maxQueue) full. Calling release frees the turn.
func batchQueueServer(t *testing.T, maxQueue int) (s *server, url string, release func()) {
	t.Helper()
	tk := scriptTokenizer(t)
	ids, err := tk.Encode("ok", false)
	if err != nil {
		t.Fatal(err)
	}
	s = &server{}
	s.gens = stores.NewGenerationRegistry()
	lm := &loadedModel{modelIdentity: modelIdentity{tk: tk, name: "m"}, modelScriptedSeam: modelScriptedSeam{scripted: ids}}
	lm.fakeEngine = scriptedEngine{lm}
	lm.tmpl = s.cfg.tuneTemplate(mellum21Template(t))
	lm.setConcurrency(config{maxConcurrent: 1, maxQueue: maxQueue})
	s.models = map[string]*loadedModel{"m": lm}
	js, err := jobs.NewStore("", 0)
	if err != nil {
		t.Fatal(err)
	}
	s.jobs, s.batches, s.files = js, stores.NewBatchStore(0), stores.NewFileStore(0, 0)
	ts := httptest.NewServer(batchesTestMux(s))
	t.Cleanup(ts.Close)
	if ok, _ := lm.tryEnter(t.Context(), admissionRecord{id: "holder"}, nil); !ok {
		t.Fatal("could not claim the turn")
	}
	released := false
	release = func() {
		if !released {
			released = true
			lm.exit()
		}
	}
	t.Cleanup(release)
	return s, ts.URL, release
}

func submitMessageBatch(t *testing.T, s *server, url string, n int) *stores.BatchRecord {
	t.Helper()
	reqs := make([]map[string]any, n)
	for i := range reqs {
		reqs[i] = map[string]any{"custom_id": fmt.Sprintf("r%d", i), "params": map[string]any{
			"model": "m", "max_tokens": 4, "messages": []map[string]any{{"role": "user", "content": "hi"}}}}
	}
	resp := postJSON(t, url+"/v1/messages/batches", map[string]any{"requests": reqs})
	defer resp.Body.Close()
	var out struct{ ID string }
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || out.ID == "" {
		t.Fatalf("create batch: status %d, %v", resp.StatusCode, err)
	}
	return s.batches.Get(out.ID)
}

// lineResults waits up to d for at least want of b's lines to have a result, and returns those it has.
func lineResults(b *stores.BatchRecord, want int, d time.Duration) []stores.BatchLineResult {
	deadline := time.Now().Add(d)
	for {
		var got []stores.BatchLineResult
		for i := range b.ResultCount() {
			if r := b.ResultAt(i); r.CustomID != "" {
				got = append(got, r)
			}
		}
		if len(got) >= want || time.Now().After(deadline) {
			return got
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// TestBatchLines_waitForQueueSpace: two batches submitted while the model's turn is held and its queue fills (serve's
// default -max-queue 8 against 16 lines) run every line once the turn frees, instead of failing the overflow with a 429
// rate_limit_error.
func TestBatchLines_waitForQueueSpace(t *testing.T) {
	s, url, release := batchQueueServer(t, 8)
	bs := []*stores.BatchRecord{submitMessageBatch(t, s, url, 8), submitMessageBatch(t, s, url, 8)}
	time.Sleep(300 * time.Millisecond) // every worker has reached the queue
	release()

	var failed []string
	n := 0
	for _, b := range bs {
		done := make(chan struct{})
		go func() { b.Wait(); close(done) }()
		select {
		case <-done:
		case <-time.After(20 * time.Second):
			t.Fatal("a batch never finished")
		}
		for i := range b.ResultCount() {
			n++
			r := b.ResultAt(i)
			if r.ErrType != "" {
				failed = append(failed, r.CustomID+": "+r.ErrType+" "+r.ErrMsg)
				continue
			}
			// Every line waited at least the 300 ms the turn was held: its queue time runs from its first attempt, not
			// its last retry.
			tb, _ := r.Body["timings"].(*jobs.TimingsBlock)
			if tb == nil || tb.QueueWaitMs == nil {
				t.Errorf("line %s: no queue_wait_ms in its timings", r.CustomID)
			} else if *tb.QueueWaitMs < 250 {
				t.Errorf("line %s: queue_wait_ms %.0f; want >= 250", r.CustomID, *tb.QueueWaitMs)
			}
		}
	}
	if n != 16 || len(failed) > 0 {
		t.Fatalf("%d lines, %d failed:\n%s", n, len(failed), strings.Join(failed, "\n"))
	}
}

// TestBatchLines_cancelStopsAWaitingLine: cancelling a batch ends its lines that wait for queue space or for the turn,
// while the turn is still held, each as cancelled.
func TestBatchLines_cancelStopsAWaitingLine(t *testing.T) {
	s, url, _ := batchQueueServer(t, 1)
	b := submitMessageBatch(t, s, url, 4)
	time.Sleep(200 * time.Millisecond)
	b.RequestCancel(s.jobs)
	got := lineResults(b, 4, 5*time.Second)
	if len(got) != 4 {
		t.Fatalf("%d of 4 lines ended after the cancel, with the turn still held", len(got))
	}
	for _, r := range got {
		if r.ErrType != "cancelled" {
			t.Errorf("line %s: %q %q; want cancelled", r.CustomID, r.ErrType, r.ErrMsg)
		}
	}
}

// TestBatchLines_haltStopsAWaitingLine: a halt ends the lines waiting for queue space, while the turn is still held,
// with the halt's reason. (The one line already queued for the turn ends when the halted generation holding it does.)
func TestBatchLines_haltStopsAWaitingLine(t *testing.T) {
	s, url, release := batchQueueServer(t, 1)
	b := submitMessageBatch(t, s, url, 4)
	time.Sleep(200 * time.Millisecond)
	s.halt("maintenance", "test")
	got := lineResults(b, 3, 5*time.Second)
	if len(got) < 3 {
		t.Fatalf("%d of the 3 lines waiting for queue space ended after the halt", len(got))
	}
	release()
	got = lineResults(b, 4, 5*time.Second)
	for _, r := range got {
		if r.ErrType != "cancelled" || r.ErrMsg != "maintenance" {
			t.Errorf("line %s: %q %q; want cancelled with the halt's reason", r.CustomID, r.ErrType, r.ErrMsg)
		}
	}
	if len(got) != 4 {
		t.Fatalf("%d of 4 lines ended", len(got))
	}
}

// TestBatchLines_waitingLinesAreAdmittedOldestFirst: a line that has waited for queue space longer is admitted before
// lines that arrived after it, however often those try.
func TestBatchLines_waitingLinesAreAdmittedOldestFirst(t *testing.T) {
	s, url, release := batchQueueServer(t, 1)   // one place behind the held turn
	first := submitMessageBatch(t, s, url, 1)   // takes that place, waits for the turn
	earlier := submitMessageBatch(t, s, url, 1) // waits for a place
	time.Sleep(600 * time.Millisecond)          // long enough to have backed off to its slowest retry
	later := submitMessageBatch(t, s, url, 4)   // four lines waiting behind it
	time.Sleep(30 * time.Millisecond)
	release()
	for _, b := range []*stores.BatchRecord{first, earlier, later} {
		if got := lineResults(b, b.ResultCount(), 20*time.Second); len(got) != b.ResultCount() {
			t.Fatal("a batch never finished")
		}
	}
	started := func(b *stores.BatchRecord, i int) time.Time {
		t.Helper()
		r := b.ResultAt(i)
		id, _ := r.Body["id"].(string)
		j, ok := s.jobs.Snapshot(id)
		if r.ErrType != "" || !ok || j.Started == nil {
			t.Fatalf("line %s: %q %q, job %q found %v", r.CustomID, r.ErrType, r.ErrMsg, id, ok)
		}
		return *j.Started
	}
	e := started(earlier, 0)
	for i := range later.ResultCount() {
		if l := started(later, i); l.Before(e) {
			t.Errorf("line %s of the later batch started %v before the line that had waited longer", later.ResultAt(i).CustomID, e.Sub(l))
		}
	}
}

// TestBatchLines_waitExpiresAtTheCompletionWindow: a line still waiting, for queue space or for the turn, when its batch's
// completion window ends is reported expired, while the turn is still held.
func TestBatchLines_waitExpiresAtTheCompletionWindow(t *testing.T) {
	s, _, release := batchQueueServer(t, 1)
	defer release()
	var req anthropicReq
	if err := json.Unmarshal([]byte(`{"model":"m","max_tokens":4,"messages":[{"role":"user","content":"hi"}]}`), &req); err != nil {
		t.Fatal(err)
	}
	b := s.batches.Create("anthropic_messages", "", "200ms", "", []string{"r0", "r1", "r2"})
	runBatchPool(3, func(i int) { runBatchMessageLine(s, b, i, req) })
	got := lineResults(b, 3, 5*time.Second)
	if len(got) != 3 {
		t.Fatalf("%d of 3 lines ended with the turn held past the completion window", len(got))
	}
	for _, r := range got {
		if r.ErrType != stores.ErrTypeExpired {
			t.Errorf("line %s: %q %q; want %s", r.CustomID, r.ErrType, r.ErrMsg, stores.ErrTypeExpired)
		}
	}
	b.Finalize(func(files ...stores.NewFile) []*stores.StoredFile { return nil })
	if n := b.AnthropicObject()["request_counts"].(map[string]any)["expired"]; n != 3 {
		t.Errorf("request_counts.expired = %v; want 3", n)
	}
}
