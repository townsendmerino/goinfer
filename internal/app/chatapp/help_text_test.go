package chatapp

import (
	"flag"
	"fmt"
	"regexp"
	"strings"
	"testing"
)

// internalRef matches what a stranger reading --help cannot follow: tracker ids (T1-7, M-14, S4, R9, Phase-2), a task
// doc, or a maintainer's machine name. commitID matches a hex word long enough to be a commit id.
var (
	internalRef = regexp.MustCompile(`\b(?:[A-Z]\d+-\d+|[A-Z]-\d+|[SR]\d+|Phase-\d+)\b|task-[a-z0-9-]+\.md|nobara|mbp2`)
	commitID    = regexp.MustCompile(`\b[0-9a-f]{7,40}\b`)
)

// helpRefs returns each internal reference in text, quoted with what surrounds it.
func helpRefs(where, text string) []string {
	var out []string
	add := func(m []int) {
		out = append(out, fmt.Sprintf("%s: %q in …%s…", where, text[m[0]:m[1]], text[max(0, m[0]-40):min(len(text), m[1]+20)]))
	}
	for _, m := range internalRef.FindAllStringIndex(text, -1) {
		add(m)
	}
	for _, m := range commitID.FindAllStringIndex(text, -1) {
		if w := text[m[0]:m[1]]; strings.ContainsAny(w, "0123456789") && strings.ContainsAny(w, "abcdef") {
			add(m)
		}
	}
	return out
}

// TestChatHelp_noInternalTaskIDs: --help (its header, every flag's text) and -h name no tracker id, commit id, task
// doc or machine name, and --help opens with a pointer to -h.
func TestChatHelp_noInternalTaskIDs(t *testing.T) {
	fs := flag.NewFlagSet("goinfer-chat", flag.ContinueOnError)
	registerFlags(fs)
	var refs []string
	fs.VisitAll(func(f *flag.Flag) { refs = append(refs, helpRefs("-"+f.Name, f.Usage)...) })
	head := longHelpHeader("goinfer-chat")
	refs = append(refs, helpRefs("--help header", head)...)
	var short strings.Builder
	shortHelp.Write(&short, "goinfer-chat")
	refs = append(refs, helpRefs("-h", short.String())...)
	for _, r := range refs {
		t.Error(r)
	}
	// The scan finds each kind the cold-user report met (docs/measurements/cold-user-2026-12-12-mbp2.md), and passes
	// hardware and model names.
	if got := helpRefs("plant", "see task-never-swap-2026-09.md S4, R9 and Phase-2, commit 66d0a05 on nobara-pc, T1-7, M-14"); len(got) != 8 {
		t.Errorf("planted references: found %d of 8: %q", len(got), got)
	}
	if got := helpRefs("plant", "M1 Pro, GLM-4.5, Qwen3.5-35B-A3B, E2B, deadbeef"); len(got) != 0 {
		t.Errorf("model and hardware names read as internal references: %q", got)
	}
	if first, _, _ := strings.Cut(strings.SplitN(head, "\n", 3)[1], "\n"); !strings.Contains(first, "goinfer-chat -h") {
		t.Errorf("--help's second line %q does not point at -h", first)
	}
}
