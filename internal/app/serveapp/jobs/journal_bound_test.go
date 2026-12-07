package jobs

import (
	"bufio"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

// overLongRecord is a well-formed job record whose line is longer than MaxLineBytes: one Record never writes.
func overLongRecord(id string) string {
	return `{"id":"` + id + `","model":"m","prompt_ids":[` + strings.Repeat("1,", MaxLineBytes/2) +
		`1],"state":"done","created":"2026-01-01T00:00:00Z"}`
}

// journalWithOneJob is a journal directory holding job_ok's three records (pending, running, done).
func journalWithOneJob(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	s, err := NewStore(dir, 0)
	if err != nil {
		t.Fatal(err)
	}
	s.Finish(s.Create("job_ok", "m", []int{1}), Done, nil, "", nil)
	_ = s.journal.Close()
	return dir
}

// TestJournal_overLongLineBeforeTheEndIsAnError: a line longer than MaxLineBytes with another after it is corruption,
// even when it parses, and the error names the file, the line and the bound.
func TestJournal_overLongLineBeforeTheEndIsAnError(t *testing.T) {
	dir := journalWithOneJob(t)
	appendRaw(t, dir, overLongRecord("job_big")+"\n")
	appendRaw(t, dir, `{"id":"job_after","model":"m","state":"done","created":"2026-01-01T00:00:00Z"}`+"\n")

	_, err := NewStore(dir, 0)
	if err == nil {
		t.Fatal("a journal with a line over the bound before its end loaded")
	}
	for _, want := range []string{filepath.Join(dir, "jobs.jsonl"), "line 4 ", strconv.Itoa(MaxLineBytes)} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not name %q", err, want)
		}
	}
}

// TestJournal_overLongLastLineIsDroppedAsTorn: an unterminated last line longer than MaxLineBytes is dropped as a line cut
// off mid-write, even when it parses, and cut from the file so the next restart loads.
func TestJournal_overLongLastLineIsDroppedAsTorn(t *testing.T) {
	dir := journalWithOneJob(t)
	path := filepath.Join(dir, "jobs.jsonl")
	before, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	appendRaw(t, dir, overLongRecord("job_big"))

	s, err := NewStore(dir, 0)
	if err != nil {
		t.Fatalf("an over-long last line refused the restart: %v", err)
	}
	if _, ok := s.Snapshot("job_big"); ok {
		t.Fatal("the over-long last line was loaded")
	}
	if _, ok := s.Snapshot("job_ok"); !ok {
		t.Fatal("the record before the over-long line was lost")
	}
	_ = s.journal.Close()
	if after, err := os.Stat(path); err != nil || after.Size() != before.Size() {
		t.Fatalf("journal is %v bytes after the restart (%v); want it cut back to %d", after.Size(), err, before.Size())
	}
}

// TestJournal_largestRecordLoads: a record whose line is exactly MaxLineBytes is written whole and loads, and so does
// the prompt MaxLineBytes is sized for (maxWholePromptTokens of the longest id).
func TestJournal_largestRecordLoads(t *testing.T) {
	dir := t.TempDir()
	jj, _, err := NewJournal(dir)
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]int32, maxWholePromptTokens)
	for i := range ids {
		ids[i] = 1<<31 - 1
	}
	if err := jj.Record(Job{ID: "job_prompt", Model: "m", PromptIDs: ids, State: Done}); err != nil {
		t.Fatal(err)
	}
	exact := Job{ID: "job_exact", Model: "m", State: Done}
	base, err := json.Marshal(exact)
	if err != nil {
		t.Fatal(err)
	}
	exact.Error = strings.Repeat("e", MaxLineBytes-len(base)-1-len(`,"error":""`))
	line, err := fitLine(exact, MaxLineBytes)
	if err != nil || len(line) != MaxLineBytes || !strings.Contains(string(line), `"error"`) {
		t.Fatalf("the record sized to the bound: %d bytes, %v; want %d with its error kept", len(line), err, MaxLineBytes)
	}
	if err := jj.Record(exact); err != nil {
		t.Fatal(err)
	}
	_ = jj.Close()

	got, err := LoadJournal(filepath.Join(dir, "jobs.jsonl"))
	if err != nil {
		t.Fatalf("a journal of records at the bound did not load: %v", err)
	}
	if j := got["job_prompt"]; j == nil || len(j.PromptIDs) != maxWholePromptTokens {
		t.Fatal("the longest prompt the bound is sized for did not round-trip whole")
	}
	if j := got["job_exact"]; j == nil || j.Error != exact.Error {
		t.Fatal("the record of exactly MaxLineBytes did not round-trip")
	}
}

// TestFitLine_overLongRecordDropsItsPrompt: Record keeps the bound: a record over it is written without its prompt ids
// and with its error cut, and one that cannot be fitted is refused.
func TestFitLine_overLongRecordDropsItsPrompt(t *testing.T) {
	const limit = 64 << 10
	j := Job{ID: "job_long", Model: "m", PromptIDs: make([]int32, limit), State: Failed,
		Error: strings.Repeat("é", maxFittedErrorBytes)}
	line, err := fitLine(j, limit)
	if err != nil {
		t.Fatal(err)
	}
	if len(line) > limit {
		t.Fatalf("fitted line is %d bytes; bound %d", len(line), limit)
	}
	var back Job
	if err := json.Unmarshal(line, &back); err != nil {
		t.Fatal(err)
	}
	if back.PromptIDs != nil || len(back.Error) > maxFittedErrorBytes || back.ID != "job_long" || back.State != Failed {
		t.Fatalf("fitted record: %d prompt ids, %d-byte error, %q %q", len(back.PromptIDs), len(back.Error), back.ID, back.State)
	}
	if _, err := fitLine(Job{ID: "job_huge", Model: strings.Repeat("m", limit)}, limit); err == nil {
		t.Fatal("a record over the bound without its prompt was written")
	}
}

// TestReadLine_holdsAtMostTheBound: readLine keeps no more than limit bytes of a longer line, reports its full length,
// and reads the next line whole.
func TestReadLine_holdsAtMostTheBound(t *testing.T) {
	r := bufio.NewReaderSize(strings.NewReader(strings.Repeat("x", 10000)+"\nshort\nend"), 16)
	line, n, long, err := readLine(r, 100)
	if !long || line != nil || n != 10001 || err != nil {
		t.Fatalf("long line: kept %d bytes, n %d, long %v, err %v; want none kept, 10001, true, nil", len(line), n, long, err)
	}
	if line, n, long, err = readLine(r, 100); string(line) != "short\n" || n != 6 || long || err != nil {
		t.Fatalf("next line: %q, %d, %v, %v", line, n, long, err)
	}
	if line, _, _, err = readLine(r, 100); string(line) != "end" || err != io.EOF {
		t.Fatalf("unterminated last line: %q, %v", line, err)
	}
}
