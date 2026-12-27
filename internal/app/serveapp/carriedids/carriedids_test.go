package carriedids

import (
	"bytes"
	"crypto/sha256"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
)

// The v2 blob's format: every field survives a round trip, and a blob that is cut short or garbled does not parse.
func TestBlob_roundTrip(t *testing.T) {
	k := NewKey([]byte("round-trip test key of 32 bytes!"))
	enc := k.Mint("model-x", "ns-y", "reasoning text\nwith a newline", []int{0, 1, 127, 128, 300000, 5}, false)
	if !strings.HasPrefix(enc, V2Prefix) {
		t.Fatalf("minted %q", enc)
	}
	b, err := ParseBlob(enc)
	if err != nil {
		t.Fatal(err)
	}
	if b.Whole || b.KeyID != k.ID || b.Model != "model-x" || b.NS != "ns-y" || b.Text != "reasoning text\nwith a newline" ||
		!slices.Equal(b.IDs, []int{0, 1, 127, 128, 300000, 5}) || len(b.MAC) != 32 {
		t.Errorf("parsed %+v", b)
	}
	if !k.VerifyMAC(b) {
		t.Error("the key does not verify its own MAC")
	}
	b.IDs[2]++
	if k.VerifyMAC(b) {
		t.Error("the MAC verifies after an id changed")
	}
	for _, bad := range []string{enc[:len(enc)-6], enc[:len(V2Prefix)+3], V2Prefix + "%%%", V2Prefix} {
		if _, err := ParseBlob(bad); err == nil {
			t.Errorf("%q parsed", bad)
		}
	}
}

// --ids-key-file: 32 bytes or more, mode 0600 or stricter, else refused; the key id is the first 8 bytes of SHA-256 of the key.
func TestKeyFile(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, b []byte, mode os.FileMode) string {
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, b, mode); err != nil {
			t.Fatal(err)
		}
		if err := os.Chmod(p, mode); err != nil {
			t.Fatal(err)
		}
		return p
	}
	key := bytes.Repeat([]byte{7}, 40)
	k, err := ReadKeyFile(write("ok", key, 0o600))
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(key)
	if !bytes.Equal(k.ID[:], sum[:8]) || !bytes.Equal(k.key, key) {
		t.Errorf("key id %x, want %x", k.ID, sum[:8])
	}
	if _, err := ReadKeyFile(write("short", key[:31], 0o600)); err == nil {
		t.Error("a 31-byte key was accepted")
	}
	if _, err := ReadKeyFile(write("open", key, 0o644)); err == nil && runtime.GOOS != "windows" { // Windows carries no mode bits
		t.Error("a key file readable by others was accepted")
	}
	if _, err := ReadKeyFile(filepath.Join(dir, "missing")); err == nil {
		t.Error("a missing key file was accepted")
	}
	if w := KeyFileWarning("windows", "k"); !strings.Contains(w, "permissions not checked on Windows") {
		t.Errorf("windows: warning %q", w)
	}
	if KeyFileWarning("linux", "k") != "" || KeyFileWarning("windows", "") != "" {
		t.Error("a warning off Windows, or with no key file")
	}
	r1, err1 := RandomKey()
	r2, err2 := RandomKey()
	if err1 != nil || err2 != nil || len(r1.key) != 32 || bytes.Equal(r1.key, r2.key) {
		t.Error("the default key is not 32 random bytes per start")
	}
}

// The closed list (Format) on its own, with no tokenizer: what it lets through and what stays content. The Mellum2.1
// cases themselves are TestIDsCarried_templateFormat in serveapp, which needs the per-machine tokenizer.
func TestFormat_align(t *testing.T) {
	f := Format{ROpen: "<think>", RClose: "</think>", COpen: "<tool_call>", CClose: "</tool_call>"}
	call := func(obj string) string { return "<tool_call>\n" + obj + "\n</tool_call>" }
	for _, tc := range []struct {
		name, d, t string
		ok         bool
	}{
		{"a newline the template adds before the closing delimiter", "<think>\nNow</think>\n\nok", "<think>\nNow\n</think>\n\nok", true},
		{"a newline the template drops after the opening delimiter", "<think>\n\nNow\n</think>", "<think>\nNow\n</think>", true},
		{"the template's space after a call's key", call(`{"name": "f", "arguments":{"cmd":"a b"}}`), call(`{"name": "f", "arguments": {"cmd":"a b"}}`), true},
		{"separators re-spaced throughout a call", call(`{"name":"f","arguments":{"a":[1,2]}}`), call(`{"name": "f", "arguments": {"a": [1, 2]}}`), true},
		{"extra newline between prose and tool call", "Now the encoder.\n\n" + call(`{"name":"write","arguments":{"path":"a.go"}}`), "Now the encoder.\n" + call(`{"name": "write", "arguments": {"path":"a.go"}}`), true},
		{"extra newline between consecutive tool calls", call(`{"name":"a"}`) + "\n\n" + call(`{"name":"b"}`), call(`{"name":"a"}`) + "\n" + call(`{"name":"b"}`), true},
		{"trailing newline after closing tool call", call(`{"name":"a"}`) + "\n", call(`{"name":"a"}`), true},
		{"Go json.Marshal HTML escapes inside call string", call(`{"name":"write","arguments":{"code":"if a < b && c > d { return 'x' }"}}`), call(`{"name": "write", "arguments": {"code":"if a \u003c b \u0026\u0026 c \u003E d { return \u0027x\u0027 }"}}`), true},
		{"reverse HTML escapes from model to literal", call(`{"name":"write","arguments":{"code":"a \u003c b \u0026 c \u003e d"}}`), call(`{"name":"write","arguments":{"code":"a < b & c > d"}}`), true},
		{"escaped backslash before HTML escape inside call string", call(`{"name":"write","arguments":{"code":"\\<"}}`), call(`{"name":"write","arguments":{"code":"\\\u003c"}}`), true},
		{"identical", "<think>\nx\n</think>", "<think>\nx\n</think>", true},

		{"a space inside an argument string", call(`{"arguments":{"cmd":"a b"}}`), call(`{"arguments":{"cmd":"a  b"}}`), false},
		{"a newline inside an argument string", call(`{"arguments":{"cmd":"ab"}}`), call(`{"arguments":{"cmd":"a\nb"}}`), false},
		{"a number split by a space", call(`{"arguments":{"n":12}}`), call(`{"arguments":{"n":1 2}}`), false},
		{"a space, not a newline, before the closing delimiter", "<think>\nNow</think>", "<think>\nNow </think>", false},
		{"a space, not a newline, before the tool call opener", "Now " + call(`{"name":"a"}`), "Now\n" + call(`{"name":"a"}`), false},
		{"a newline inside prose, away from the tool call opener", "Now\nhere\n" + call(`{"name":"a"}`), "Now here\n" + call(`{"name":"a"}`), false},
		{"HTML escape outside a tool call", `a < b`, `a \u003c b`, false},
		{"non-HTML unicode escape inside call string", call(`{"arguments":{"s":"A"}}`), call(`{"arguments":{"s":"\u0041"}}`), false},
		{"double backslash literal u003c vs single backslash lt", call(`{"arguments":{"s":"\\\\u003c"}}`), call(`{"arguments":{"s":"\\<"}}`), false},
		{"a newline inside the reasoning, away from the delimiters", "<think>\na b\n</think>", "<think>\na\nb\n</think>", false},
		{"JSON spacing outside a call", `{"a":1}`, `{"a": 1}`, false},
		{"JSON spacing after a call has closed", call(`{"a":1}`) + `{"b":2}`, call(`{"a":1}`) + `{"b": 2}`, false},
		{"a one-character content edit", "<think>\nNow</think>", "<think>\nNox\n</think>", false},
		{"a difference before the first byte", "<think>\nNow</think>", "\n<think>\nNow</think>", false},
	} {
		end, at, differs, ok := f.Align(tc.d, tc.t)
		if ok != tc.ok {
			t.Errorf("%s: ok=%v, want %v", tc.name, ok, tc.ok)
			continue
		}
		if !ok {
			continue
		}
		if end != len(tc.t) || differs != (tc.d != tc.t) || len(at) != len(tc.d)+1 || at[len(tc.d)] != end {
			t.Errorf("%s: end %d of %d, differs %v, at %d entries", tc.name, end, len(tc.t), differs, len(at))
		}
		for i := range len(tc.d) { // every byte stands for an equal byte of t, a skipped whitespace run, or an HTML JSON escape
			c := tc.d[i]
			if at[i] == len(tc.t) && (c == ' ' || c == '\n') {
				continue
			}
			if at[i] < len(tc.t) && (tc.t[at[i]] == c || c == ' ' || c == '\n' ||
				((c == '<' || c == '>' || c == '&' || c == '\'') && tc.t[at[i]] == '\\') ||
				((tc.t[at[i]] == '<' || tc.t[at[i]] == '>' || tc.t[at[i]] == '&' || tc.t[at[i]] == '\'') && strings.ContainsRune(`\<>&'u03267cCeE`, rune(c)))) {
				continue
			}
			var tb byte
			if at[i] < len(tc.t) {
				tb = tc.t[at[i]]
			}
			t.Errorf("%s: d[%d]=%q stands for t[%d]=%q", tc.name, i, c, at[i], tb)
		}
	}
}

// alignBefore is Align as it was when it allocated at in full on every call: the reference the new one is held to.
func (f Format) alignBefore(d, t string) (end int, at []int, differs, ok bool) {
	at = make([]int, len(d)+1)
	i, j := 0, 0
	inCall, inStr, esc := false, false, false
	for i < len(d) {
		if j < len(t) && d[i] == t[j] {
			at[i] = j
			if c := d[i]; inStr {
				switch {
				case esc:
					esc = false
				case c == '\\':
					esc = true
				case c == '"':
					inStr = false
				}
			} else if inCall && c == '"' {
				inStr = true
			}
			i, j = i+1, j+1
			if !inStr && f.COpen != "" {
				if strings.HasSuffix(d[:i], f.COpen) {
					inCall = true
				} else if inCall && strings.HasSuffix(d[:i], f.CClose) {
					inCall = false
				}
			}
			continue
		}
		if i == 0 {
			return 0, nil, false, false
		}
		var wd, wt int
		switch {
		case inCall && inStr && !esc:
			var ok bool
			if wd, wt, ok = jsonHTMLEscapePair(d[i:], t[j:]); !ok {
				return 0, nil, false, false
			}
		case inCall && !inStr:
			wd, wt = wsRun(d, i, " \t\r\n"), wsRun(t, j, " \t\r\n")
			if (wd == 0 && wt == 0) || !(jsonStructural(prevNonWS(d, i)) || jsonStructural(nextByte(d, i+wd))) {
				return 0, nil, false, false
			}
		case !inStr && (f.ROpen != "" || f.COpen != ""):
			wd, wt = wsRun(d, i, "\n"), wsRun(t, j, "\n")
			if (wd == 0 && wt == 0) || !f.nearDelimiter(d, i, wd) || !f.nearDelimiter(t, j, wt) {
				return 0, nil, false, false
			}
		default:
			return 0, nil, false, false
		}
		for k := i; k < i+wd; k++ {
			at[k] = j
		}
		i, j, differs = i+wd, j+wt, true
	}
	at[len(d)] = j
	return j, at, differs, true
}

// TestAlign_sameAsBeforeAndCheapToFail: Align gives what it gave when it allocated at in full, on every start of texts built from the
// closed list's differences, among them runs of several skipped bytes on the reply's side, and a start that fails on its first byte
// allocates nothing.
func TestAlign_sameAsBeforeAndCheapToFail(t *testing.T) {
	f := Format{ROpen: "<think>", RClose: "</think>", COpen: "<tool_call>", CClose: "</tool_call>"}
	d := "<think>\nplan it</think>\nok <tool_call>{\"name\": \"w\", \"arguments\": {\"p\": \"a b\"}}</tool_call>"
	wide := "<think>\n\n\nplan it\n\n</think>\n\n\nok <tool_call>{  \"name\" :  \"w\" }</tool_call>"
	texts := []string{
		"<|im_start|>assistant\n" + d + "<|im_end|>",
		"x<think>\n\nplan it\n</think>\n\nok <tool_call>{\"name\":\"w\",\"arguments\":{\"p\":\"a b\"}}</tool_call>",
		"<think>plan it</think>ok <tool_call>\n{ \"name\" : \"w\" }</tool_call>",
		"<think>\nplan  it</think>\nok",
		"y<think>\nplan it\n</think>\nok <tool_call>{\"name\":\"w\"}</tool_call>",
	}
	aligned, skipped, wideRuns := 0, 0, 0
	for _, tx := range texts {
		for _, dd := range []string{d, d[:20], "\n" + d, "ok", "", wide} {
			for a := range len(tx) + 1 {
				e1, at1, df1, ok1 := f.Align(dd, tx[a:])
				e0, at0, df0, ok0 := f.alignBefore(dd, tx[a:])
				if e1 != e0 || df1 != df0 || ok1 != ok0 || !slices.Equal(at1, at0) {
					t.Fatalf("d %q at %d of %q: got (%d %v %v %v), before (%d %v %v %v)", dd, a, tx, e1, at1, df1, ok1, e0, at0, df0, ok0)
				}
				if !ok1 {
					continue
				}
				aligned++
				if df1 {
					skipped++
				}
				for k := 2; k < len(dd); k++ {
					if at1[k] == at1[k-1] && at1[k-1] == at1[k-2] {
						wideRuns++
						break
					}
				}
			}
		}
	}
	if aligned < 3 || skipped < 3 || wideRuns < 1 {
		t.Fatalf("%d starts aligned, %d with a skipped difference, %d with a run of 3+ reply bytes skipped: the test shows little", aligned, skipped, wideRuns)
	}
	long := strings.Repeat("reply text ", 2000)
	other := "z" + long
	if a := testing.AllocsPerRun(20, func() { f.Align(long, other) }); a != 0 {
		t.Errorf("a start that fails on its first byte allocated %v times", a)
	}
}

// BenchmarkAlign_everyStart is matchCachedReply's pattern for one cached reply: Align at every start of a text twice the reply's length
// ahead of it, where almost every start fails at once.
func BenchmarkAlign_everyStart(b *testing.B) {
	f := Format{ROpen: "<think>", RClose: "</think>", COpen: "<tool_call>", CClose: "</tool_call>"}
	d := strings.Repeat("a reply of ordinary words, with a tool call later. ", 320)
	text := strings.Repeat("the conversation so far, many turns of it. ", 6000) + d
	b.ReportAllocs()
	for b.Loop() {
		for a := len(text) - 1; a >= len(text)-2*len(d); a-- {
			f.Align(d, text[a:])
		}
	}
}
