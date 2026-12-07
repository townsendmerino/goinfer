package jobs

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// dirPerm and filePerm are the journal's owner-only modes; TestJobJournal_permissions pins them.
const (
	dirPerm  = 0o700
	filePerm = 0o600
)

// MaxLineBytes bounds one journal line, its newline included: Record never writes a longer one, and LoadJournal
// refuses one (or, as the cut-off last line, drops it) without holding more than this much of it in memory.
//
// A record is a Job. Every field but two is small and fixed in shape: the id the server mints, the served model's name,
// the state, timestamps, and the usage, timings and cost blocks. PromptIDs grows with the prompt, at most 11 bytes a
// token in JSON ("2147483647,"), so a prompt of maxWholePromptTokens takes 11.5 MB and is journaled whole with room
// to spare. Error grows with the error's text. Record keeps the bound itself (fitLine): a longer record is written
// without its prompt ids and with its error cut to maxFittedErrorBytes.
const MaxLineBytes = 16 << 20

// maxWholePromptTokens is the prompt length MaxLineBytes is sized for: 11 bytes a token leaves 4.5 MiB of the bound to
// the other fields.
const maxWholePromptTokens = 1 << 20

// maxFittedErrorBytes is the most of Error a record that would exceed MaxLineBytes keeps.
const maxFittedErrorBytes = 4 << 10

// Journal is the optional durability layer: one JSONL line per job state transition, appended to <dir>/jobs.jsonl. Each
// line is a FULL snapshot of the job at that point, not a diff, so reconstruction on restart is "keep the last line per id".
// dir is created at dirPerm and the file opened at filePerm, owner-only like the session KV blobs (sessionDirPerm and
// sessionFilePerm in package serveapp): a job record replays the prompt.
type Journal struct {
	mu sync.Mutex
	f  *os.File
}

// NewJournal creates dir if needed, replays any existing journal, opens it append-only, and
// completes the record for anything the replay marked interrupted (appending that transition now
// rather than leaving the journal's own last line for that id silently say "running" forever).
// A final line cut off by a crash is cut from the file first, so the next record starts a line of
// its own. Returns the journal and the reconstructed job map (by id) for Store to adopt.
func NewJournal(dir string) (*Journal, map[string]*Job, error) {
	if err := os.MkdirAll(dir, dirPerm); err != nil {
		return nil, nil, fmt.Errorf("job journal: mkdir %s: %w", dir, err)
	}
	path := filepath.Join(dir, "jobs.jsonl")
	restored, goodBytes, torn, unterminated, err := loadJournal(path, MaxLineBytes)
	if err != nil {
		return nil, nil, err
	}
	if torn {
		fmt.Fprintf(os.Stderr, "job journal: %s ends in a line cut off mid-write (a crash); dropping it\n", path)
		if err := os.Truncate(path, goodBytes); err != nil {
			return nil, nil, fmt.Errorf("job journal: cutting the torn last line from %s: %w", path, err)
		}
	}
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, filePerm)
	if err != nil {
		return nil, nil, fmt.Errorf("job journal: open %s: %w", path, err)
	}
	if unterminated && !torn {
		// The last record parsed but its newline was never written: end its line, or the next record joins it.
		if _, err := f.Write([]byte("\n")); err != nil {
			f.Close()
			return nil, nil, fmt.Errorf("job journal: ending the last line of %s: %w", path, err)
		}
	}
	jj := &Journal{f: f}
	for _, j := range restored {
		if j.State == Interrupted {
			if err := jj.Record(*j); err != nil {
				fmt.Fprintf(os.Stderr, "job journal: recording interrupted %s: %v\n", j.ID, err)
			}
		}
	}
	return jj, restored, nil
}

// Close closes the journal's file. serve keeps its journal for the process's life and never calls it; tests do,
// because Windows cannot delete a file that is still open (TempDir's cleanup fails on one).
func (jj *Journal) Close() error {
	jj.mu.Lock()
	defer jj.mu.Unlock()
	return jj.f.Close()
}

// Record appends one line (a full job snapshot) and fsyncs when State is terminal, the point where losing this line matters
// (mirroring sessions.go's "fsync on terminal states"; this is the record an operator reads after a halt). A record
// longer than MaxLineBytes is fitted first (fitLine).
func (jj *Journal) Record(j Job) error {
	line, err := fitLine(j, MaxLineBytes)
	if err != nil {
		return err
	}
	jj.mu.Lock()
	defer jj.mu.Unlock()
	if _, err := jj.f.Write(line); err != nil {
		return fmt.Errorf("write: %w", err)
	}
	switch j.State {
	case Done, Failed, Cancelled, Interrupted:
		if err := jj.f.Sync(); err != nil {
			return fmt.Errorf("fsync: %w", err)
		}
	}
	return nil
}

// fitLine marshals j as one journal line of at most limit bytes, the newline included. A longer record is written
// without its prompt ids and with Error cut to maxFittedErrorBytes: the record still says what happened to the job,
// and only a replay of its prompt is lost. A record that is still too long is an error and is not written.
func fitLine(j Job, limit int) ([]byte, error) {
	line, err := json.Marshal(j)
	if err != nil {
		return nil, fmt.Errorf("marshal: %w", err)
	}
	if len(line) >= limit {
		j.PromptIDs = nil
		if len(j.Error) > maxFittedErrorBytes {
			j.Error = strings.ToValidUTF8(j.Error[:maxFittedErrorBytes], "")
		}
		if line, err = json.Marshal(j); err != nil {
			return nil, fmt.Errorf("marshal: %w", err)
		}
		if len(line) >= limit {
			return nil, fmt.Errorf("record of %d bytes without its prompt ids exceeds the journal's %d-byte line bound", len(line)+1, limit)
		}
		fmt.Fprintf(os.Stderr, "job journal: record %s exceeds the %d-byte line bound; journaled without its prompt ids\n", j.ID, limit)
	}
	return append(line, '\n'), nil
}

// LoadJournal replays every line in path (absent ⇒ empty map, not an error — the first run ever),
// keeping the LAST line per id, then rewrites any job still "pending" or "running" to "interrupted":
// a job with no terminal line ended with the process (crashed, killed, lost power), queued or
// mid-generation, and nothing will run it now. Never silently "failed" — that would claim the
// generation ran and produced an error, which nobody observed; "interrupted" is what actually happened.
//
// A last line that does not parse and has no newline is the record a crash cut off mid-write: it is
// skipped. Any other line that does not parse, the last included when its newline was written, is
// corruption and an error, since a restart depends on the journal. A line longer than MaxLineBytes is
// treated the same way, without reading more than MaxLineBytes of it into memory: Record never writes one.
func LoadJournal(path string) (map[string]*Job, error) {
	out, _, _, _, err := loadJournal(path, MaxLineBytes)
	return out, err
}

// readLine reads the next line of r, its newline included, holding at most limit bytes of it: past that it discards
// the rest of the line and reports long, with n the line's full length. err is io.EOF at the end of the file.
func readLine(r *bufio.Reader, limit int) (line []byte, n int64, long bool, err error) {
	for {
		frag, ferr := r.ReadSlice('\n')
		n += int64(len(frag))
		if !long {
			if len(line)+len(frag) > limit {
				long, line = true, nil
			} else {
				line = append(line, frag...)
			}
		}
		if ferr != bufio.ErrBufferFull {
			return line, n, long, ferr
		}
	}
}

// loadJournal is LoadJournal, also reporting whether the last line was torn and, if so, the byte length of the
// journal before it (where a writer should truncate), and whether the file ends without a newline.
func loadJournal(path string, maxLine int) (out map[string]*Job, goodBytes int64, torn, unterminated bool, err error) {
	f, err := os.Open(path)
	if os.IsNotExist(err) {
		return map[string]*Job{}, 0, false, false, nil
	}
	if err != nil {
		return nil, 0, false, false, fmt.Errorf("job journal: open %s: %w", path, err)
	}
	defer f.Close()

	out = map[string]*Job{}
	r := bufio.NewReader(f)
	var off int64
	var lineNo int
	var badErr error // the parse error of the latest line that did not parse; an error once another line follows it
	for {
		line, n, long, rerr := readLine(r, maxLine)
		if n > 0 {
			lineNo++
			unterminated = rerr == io.EOF
			start := off
			off += n
			if long {
				if badErr != nil {
					return nil, 0, false, false, badErr
				}
				badErr = fmt.Errorf("job journal: line %d of %s is %d bytes, over the %d-byte bound on a journal line", lineNo, path, n, maxLine)
				if !unterminated { // only the cut-off last line may be anything at all
					return nil, 0, false, false, badErr
				}
				goodBytes = start
			} else if body := bytes.TrimSpace(line); len(body) > 0 {
				if badErr != nil {
					return nil, 0, false, false, badErr
				}
				var j Job
				if err := json.Unmarshal(body, &j); err != nil {
					badErr = fmt.Errorf("job journal: corrupt line in %s: %w", path, err)
					if !unterminated { // a whole line that does not parse is corruption, not a cut-off write
						return nil, 0, false, false, badErr
					}
					goodBytes = start
				} else {
					out[j.ID] = &j // j is fresh per loop iteration — safe to take its address
				}
			}
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return nil, 0, false, false, fmt.Errorf("job journal: read %s: %w", path, rerr)
		}
	}
	for _, j := range out {
		if j.State == Running || j.State == Pending {
			j.State = Interrupted
			now := time.Now()
			j.Finished = &now
		}
	}
	return out, goodBytes, badErr != nil, unterminated, nil
}
