package jobs

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// TestJournal_queuedJobIsInterruptedOnRestart: a job journaled "pending" (POST /v1/jobs, still waiting in the queue)
// when the process ends reads "interrupted" after the restart, like one that was running, and so is evictable.
func TestJournal_queuedJobIsInterruptedOnRestart(t *testing.T) {
	dir := t.TempDir()
	s, err := NewStore(dir, 1)
	if err != nil {
		t.Fatal(err)
	}
	s.CreatePending("job_queued", "m", []int{1, 2, 3})
	_ = s.journal.Close()

	s2, err := NewStore(dir, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer s2.journal.Close()
	if j, ok := s2.Snapshot("job_queued"); !ok || j.State != Interrupted || j.Finished == nil {
		t.Fatalf("the queued job after a restart: %+v (found %v); want interrupted with a finish time", j, ok)
	}
	for _, id := range []string{"a", "b"} { // cap 1: the restored job is terminal, so it is evicted
		s2.Finish(s2.Create(id, "m", nil), Done, nil, "", nil)
	}
	if _, ok := s2.Snapshot("job_queued"); ok {
		t.Fatal("the interrupted job was never evicted")
	}
}

// TestJournal_tornLastLineIsDropped: a last line cut off mid-write by a crash is dropped at startup, with every complete
// record kept, and cut from the file so the next record starts its own line and the restart after that loads too.
func TestJournal_tornLastLineIsDropped(t *testing.T) {
	dir := t.TempDir()
	s, err := NewStore(dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	s.Finish(s.Create("job_ok", "m", []int{1}), Done, nil, "", nil)
	_ = s.journal.Close()
	appendRaw(t, dir, `{"id":"job_cut","model":"m","prompt_ids":[1,2,`)

	s2, err := NewStore(dir, 0)
	if err != nil {
		t.Fatalf("a journal whose last line was cut off by a crash refused the restart: %v", err)
	}
	if _, ok := s2.Snapshot("job_ok"); !ok {
		t.Fatal("the complete record before the torn line was lost")
	}
	if _, ok := s2.Snapshot("job_cut"); ok {
		t.Fatal("the torn record was loaded")
	}
	s2.Finish(s2.Create("job_next", "m", nil), Done, nil, "", nil)
	_ = s2.journal.Close()

	s3, err := NewStore(dir, 0)
	if err != nil {
		t.Fatalf("the restart after the next record: %v", err)
	}
	defer s3.journal.Close()
	if _, ok := s3.Snapshot("job_next"); !ok {
		t.Fatal("the record written after the torn line was lost")
	}
}

// TestJournal_corruptLineBeforeTheEndIsAnError: only the last line may be torn. A line that does not parse with another
// after it is corruption, and the restart refuses it rather than drop records silently.
func TestJournal_corruptLineBeforeTheEndIsAnError(t *testing.T) {
	dir := t.TempDir()
	s, err := NewStore(dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	s.Finish(s.Create("job_ok", "m", []int{1}), Done, nil, "", nil)
	_ = s.journal.Close()
	appendRaw(t, dir, "{not json}\n"+`{"id":"job_after","model":"m","state":"done"}`+"\n")

	if _, err := NewStore(dir, 0); err == nil || !strings.Contains(err.Error(), "corrupt line") {
		t.Fatalf("a corrupt line followed by a good one: err %v; want a corrupt-journal error", err)
	}
}

func appendRaw(t *testing.T, dir, text string) {
	t.Helper()
	f, err := os.OpenFile(filepath.Join(dir, "jobs.jsonl"), os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if _, err := f.WriteString(text); err != nil {
		t.Fatal(err)
	}
}

// TestJournal_lastRecordWithoutNewlineIsKeptApart: a last record that parses but lost its newline (a write cut just
// before it) is kept, and the next record starts a line of its own, so the restart after it loads both.
func TestJournal_lastRecordWithoutNewlineIsKeptApart(t *testing.T) {
	dir := t.TempDir()
	s, err := NewStore(dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	s.Finish(s.Create("job_first", "m", []int{1}), Done, nil, "", nil)
	_ = s.journal.Close()
	path := filepath.Join(dir, "jobs.jsonl")
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(strings.TrimSuffix(string(b), "\n")), 0o600); err != nil {
		t.Fatal(err)
	}

	s2, err := NewStore(dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	s2.Finish(s2.Create("job_second", "m", []int{2}), Done, nil, "", nil)
	_ = s2.journal.Close()

	s3, err := NewStore(dir, 0)
	if err != nil {
		t.Fatalf("the restart after a record appended to an unterminated last line: %v", err)
	}
	defer s3.journal.Close()
	for _, id := range []string{"job_first", "job_second"} {
		if j, ok := s3.Snapshot(id); !ok || j.State != Done {
			t.Errorf("%s after the second restart: %+v (found %v); want done", id, j, ok)
		}
	}
}

// TestJournal_terminatedUnparseableLastLineIsAnError: a last line that does not parse but ends in a newline was written
// whole, so it is corruption, not a cut-off write: the restart refuses it and the file is left as it was.
func TestJournal_terminatedUnparseableLastLineIsAnError(t *testing.T) {
	dir := t.TempDir()
	s, err := NewStore(dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	s.Finish(s.Create("job_ok", "m", []int{1}), Done, nil, "", nil)
	_ = s.journal.Close()
	appendRaw(t, dir, "{not json}\n")
	before, err := os.ReadFile(filepath.Join(dir, "jobs.jsonl"))
	if err != nil {
		t.Fatal(err)
	}

	if _, err := NewStore(dir, 0); err == nil || !strings.Contains(err.Error(), "corrupt line") {
		t.Fatalf("a whole last line that does not parse: err %v; want a corrupt-journal error", err)
	}
	after, err := os.ReadFile(filepath.Join(dir, "jobs.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	if string(after) != string(before) {
		t.Fatal("the refused journal was changed")
	}
}
