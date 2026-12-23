package chatapp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/decoder"
)

// mainArgsEnv, when set, makes the test binary run Main with these arguments (a JSON array, so an empty or multi-line argument
// survives) instead of the tests, so a test can drive the goinfer-chat command line in a child process: Main reads os.Args and
// may call os.Exit.
const mainArgsEnv = "CHATAPP_TEST_MAIN_ARGS"

func TestMain(m *testing.M) {
	if raw, ok := os.LookupEnv(mainArgsEnv); ok {
		var args []string
		if err := json.Unmarshal([]byte(raw), &args); err != nil {
			fmt.Fprintf(os.Stderr, "%s: %v\n", mainArgsEnv, err)
			os.Exit(2)
		}
		os.Args = append([]string{"goinfer-chat"}, args...)
		Main()
		os.Exit(0)
	}
	os.Exit(m.Run())
}

// runMain runs goinfer-chat with args and stdin in a child process, and returns its exit code and output. A child gets a
// minute. Under go test -cover the child's coverage counts: the parent's environment carries GOCOVERDIR, which it inherits.
func runMain(t *testing.T, stdin string, args ...string) (code int, stdout, stderr string) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, os.Args[0])
	enc, err := json.Marshal(args)
	if err != nil {
		t.Fatal(err)
	}
	cmd.Env = append(os.Environ(), mainArgsEnv+"="+string(enc))
	cmd.Stdin = strings.NewReader(stdin)
	var o, e bytes.Buffer
	cmd.Stdout, cmd.Stderr = &o, &e
	err = cmd.Run()
	if err != nil {
		if exit, ok := errors.AsType[*exec.ExitError](err); ok {
			code = exit.ExitCode()
		} else {
			t.Fatalf("running goinfer-chat %q: %v\nstderr:\n%s", args, err, e.String())
		}
	}
	if ctx.Err() != nil {
		t.Fatalf("goinfer-chat %q did not finish in a minute\nstderr:\n%s", args, e.String())
	}
	return code, o.String(), e.String()
}

// -p prints one answer on stdout and exits 0. stdout is the answer and nothing else (the load lines are stderr), and a greedy
// answer is the same on a second run.
func TestMain_oneShotPromptAnswersOnStdoutAlone(t *testing.T) {
	dir := tinyChatModel(t)
	args := []string{"--model", dir, "--no-selftest", "-p", "hello", "--max", "6", "--temp", "0"}
	code, first, stderr := runMain(t, "", args...)
	if code != 0 || strings.TrimSpace(first) == "" {
		t.Fatalf("exit %d, stdout %q\nstderr:\n%s", code, first, stderr)
	}
	for _, banner := range []string{"loaded ", "chat template", "you>"} {
		if strings.Contains(first, banner) {
			t.Errorf("stdout holds %q: it must be the answer alone\n%s", banner, first)
		}
	}
	if code, second, _ := runMain(t, "", args...); code != 0 || second != first {
		t.Errorf("a second greedy run: exit %d, %q; the first said %q", code, second, first)
	}
}

// The REPL reads commands and prompts from its input reader: after /temp 0 and /max 6 a prompt gets the reply -p gives
// the same prompt at those settings, 6 tokens long, and /quit ends it before the prompt typed after it is answered.
func TestMain_replTakesCommandsAndPromptsFromStdin(t *testing.T) {
	const prompt = "The quick brown fox jumps over the lazy dog"
	dir := tinyChatModel(t)
	code, want, stderr := runMain(t, "", "--model", dir, "--no-selftest", "-p", prompt, "--max", "6", "--temp", "0")
	if want = strings.TrimSpace(want); code != 0 || want == "" {
		t.Fatalf("-p for the expected reply: exit %d, stdout %q\nstderr:\n%s", code, want, stderr)
	}
	opts := decoder.DefaultOptions()
	opts.Backend = "cpu"
	s, err := loadFromPath(context.Background(), dir, opts, false, "")
	if err != nil {
		t.Fatal(err)
	}
	defer s.model.Close()
	var out bytes.Buffer
	s.plain, s.system, s.out = true, "", &out
	origErr := os.Stderr
	r, w, perr := os.Pipe()
	if perr != nil {
		t.Fatal(perr)
	}
	var errBuf bytes.Buffer
	done := make(chan struct{})
	go func() { defer close(done); _, _ = errBuf.ReadFrom(r) }()
	os.Stderr = w
	quietly(t, func() {
		s.repl(strings.NewReader("/temp 0\n/max 6\n" + prompt + "\n/quit\nzzzz\n"))
	})
	w.Close()
	os.Stderr = origErr
	<-done
	r.Close()
	if !strings.Contains(out.String(), want) {
		t.Fatalf("repl output %q does not hold the reply %q\nstderr:\n%s", out.String(), want, errBuf.String())
	}
	if n := strings.Count(errBuf.String(), "[6 tok"); n != 1 {
		t.Errorf("%d replies of 6 tokens, want 1: the one before /quit, and none to the prompt after it\nstderr:\n%s", n, errBuf.String())
	}
}

// --batch writes one response per line that ran to -o and each refused line to the errors file, exit 1 while any line fails. A
// rerun skips the finished lines, so -o gains nothing twice.
func TestMain_batchWritesEachLineAndResumes(t *testing.T) {
	dir := tinyChatModel(t)
	work := t.TempDir()
	in, out := filepath.Join(work, "in.jsonl"), filepath.Join(work, "out.jsonl")
	line := func(id, extra string) string {
		return `{"custom_id":"` + id + `","method":"POST","url":"/v1/chat/completions","body":{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0` + extra + `}}`
	}
	if err := os.WriteFile(in, []byte(line("a", "")+"\n"+line("b", "")+"\n"+line("c", `,"n":2`)+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	args := []string{"--model", dir, "--no-selftest", "--batch", in, "-o", out}
	code, _, stderr := runMain(t, "", args...)
	if code != 1 {
		t.Fatalf("exit %d with a refused line, want 1\nstderr:\n%s", code, stderr)
	}
	// results is each line's custom_id and what it holds: "200" and the reply for a response, the message for an error.
	results := func(path string) map[string]string {
		t.Helper()
		f, err := os.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		got, seen := map[string]string{}, map[string]int{}
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			var l struct {
				CustomID string `json:"custom_id"`
				Response *struct {
					StatusCode int `json:"status_code"`
					Body       struct {
						Choices []struct {
							Message struct {
								Content string `json:"content"`
							} `json:"message"`
						} `json:"choices"`
					} `json:"body"`
				} `json:"response"`
				Error *struct {
					Message string `json:"message"`
				} `json:"error"`
			}
			if err := json.Unmarshal(sc.Bytes(), &l); err != nil {
				t.Fatalf("%s: %v in %q", path, err, sc.Text())
			}
			switch {
			case l.Response != nil && len(l.Response.Body.Choices) == 1:
				got[l.CustomID] = fmt.Sprintf("%d %q", l.Response.StatusCode, strings.TrimSpace(l.Response.Body.Choices[0].Message.Content))
			case l.Error != nil:
				got[l.CustomID] = l.Error.Message
			default:
				got[l.CustomID] = "neither a response nor an error: " + sc.Text()
			}
			if seen[l.CustomID]++; seen[l.CustomID] > 1 {
				t.Errorf("%s holds custom_id %q twice", path, l.CustomID)
			}
		}
		if err := sc.Err(); err != nil {
			t.Fatalf("reading %s: %v", path, err)
		}
		return got
	}
	// A batch line sends its own messages and no system prompt, so its reply is -p's with the system prompt empty, as JSON carries
	// it (an invalid UTF-8 byte of noise becomes U+FFFD).
	code, reply, stderr := runMain(t, "", "--model", dir, "--no-selftest", "--system", "", "-p", "hi", "--max", "4", "--temp", "0")
	if reply = strings.TrimSpace(reply); code != 0 || reply == "" {
		t.Fatalf("-p for the expected reply: exit %d, stdout %q\nstderr:\n%s", code, reply, stderr)
	}
	enc, _ := json.Marshal(reply)
	if err := json.Unmarshal(enc, &reply); err != nil {
		t.Fatal(err)
	}
	want := fmt.Sprintf("200 %q", strings.TrimSpace(reply))
	if got := results(out); len(got) != 2 || got["a"] != want || got["b"] != want {
		t.Errorf("-o holds %v, want a and b at %s", got, want)
	}
	if got := results(strings.TrimSuffix(out, ".jsonl") + ".errors.jsonl"); len(got) != 1 || !strings.Contains(got["c"], "n must be 1") {
		t.Errorf("the errors file holds %v, want c refused for n", got)
	}
	before, _ := os.ReadFile(out)
	code, _, stderr = runMain(t, "", args...)
	after, _ := os.ReadFile(out)
	if code != 1 || !bytes.Equal(before, after) || !strings.Contains(stderr, "2 already done") {
		t.Errorf("rerun: exit %d, -o changed %v\nstderr:\n%s", code, !bytes.Equal(before, after), stderr)
	}
}

// A model path that does not exist fails at load, naming it, with a nonzero exit and nothing on stdout.
func TestMain_aMissingModelFailsNamingIt(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "no-such-model")
	code, stdout, stderr := runMain(t, "", "--model", missing, "--no-selftest", "-p", "hi")
	if code == 0 || !strings.Contains(stderr, "no-such-model") || stdout != "" {
		t.Errorf("exit %d, stdout %q\nstderr:\n%s", code, stdout, stderr)
	}
}
