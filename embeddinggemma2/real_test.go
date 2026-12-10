//go:build realckpt

package embeddinggemma2

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestReal_parity is Gate 2: the real google/embeddinggemma-2 checkpoint
// (GOINFER_EG2_DIR, default ~/models/embeddinggemma-2, never the archive) against the sentence-transformers reference
// that the removed scripts/pin_embeddinggemma2_real.py (git history) recorded (GOINFER_EG2_GOLDEN, default testdata/embeddinggemma2-real). For each
// of its 48 texts, under the prompt the reference applied (query, document, none, two other named prompts; four
// documents longer than the sliding window): goinfer's input ids equal the reference's exactly, and its embedding has
// cosine >= 0.9999 with the reference's (the pre-registered bar). The regime: CPU, float32, not GPU-resident; the
// reference is sentence-transformers in float32 on the CPU.
func TestReal_parity(t *testing.T) {
	home, _ := os.UserHomeDir()
	dir := os.Getenv("GOINFER_EG2_DIR")
	if dir == "" {
		dir = filepath.Join(home, "models", "embeddinggemma-2")
	}
	if strings.HasPrefix(dir, "/Volumes/") || strings.HasPrefix(dir, "/srv/models") {
		t.Fatalf("%s is on the archive, not the bench set (CLAUDE.md)", dir)
	}
	golden := os.Getenv("GOINFER_EG2_GOLDEN")
	if golden == "" {
		golden = "../testdata/embeddinggemma2-real/golden.json"
	}
	raw, err := os.ReadFile(golden)
	if err != nil {
		t.Fatalf("no reference golden (its generator was removed; see git history): %v", err)
	}
	var g struct {
		ModelRevision string `json:"model_revision"`
		Items         []struct {
			Prompt    string    `json:"prompt"`
			Text      string    `json:"text"`
			IDs       []int     `json:"ids"`
			Embedding []float64 `json:"embedding"`
		} `json:"items"`
	}
	if err := json.Unmarshal(raw, &g); err != nil {
		t.Fatal(err)
	}
	if rev, err := os.ReadFile(filepath.Join(dir, "REVISION")); err == nil && strings.TrimSpace(string(rev)) != g.ModelRevision {
		t.Fatalf("the checkpoint is revision %s, the golden was pinned on %s", strings.TrimSpace(string(rev)), g.ModelRevision)
	}
	t0 := time.Now()
	e, err := LoadEncoder(dir)
	if err != nil {
		t.Fatal(err)
	}
	fmt.Fprintf(os.Stderr, "[eg2 %6.1fs] loaded %s (revision %s), %d texts\n", time.Since(t0).Seconds(), dir, g.ModelRevision, len(g.Items))
	worst, longest := 1.0, 0
	for i, it := range g.Items {
		ids, err := e.Tokenize(it.Text, it.Prompt)
		if err != nil {
			t.Fatalf("item %d: %v", i, err)
		}
		if len(ids) != len(it.IDs) {
			t.Errorf("item %d (prompt %q): %d ids, reference %d", i, it.Prompt, len(ids), len(it.IDs))
			continue
		}
		for j := range ids {
			if ids[j] != it.IDs[j] {
				t.Errorf("item %d (prompt %q): id %d is %d, reference %d", i, it.Prompt, j, ids[j], it.IDs[j])
				break
			}
		}
		v, err := e.Model().Embed(it.IDs)
		if err != nil {
			t.Fatal(err)
		}
		var dot, nr, md float64
		for j, w := range it.Embedding {
			dot += float64(v[j]) * w
			nr += w * w
			md = math.Max(md, math.Abs(float64(v[j])-w))
		}
		cos := dot / math.Sqrt(nr)
		worst, longest = math.Min(worst, cos), max(longest, len(ids))
		fmt.Fprintf(os.Stderr, "[eg2 %6.1fs] item %2d prompt %-15q %5d tokens: cosine %.9f max|d| %.2e\n", time.Since(t0).Seconds(), i, it.Prompt, len(ids), cos, md)
		if cos < 0.9999 {
			t.Errorf("item %d (prompt %q, %d tokens): cosine %.9f, under 0.9999", i, it.Prompt, len(ids), cos)
		}
	}
	fmt.Fprintf(os.Stderr, "[eg2 %6.1fs] RESULT %d texts, worst cosine %.9f, longest %d tokens\n", time.Since(t0).Seconds(), len(g.Items), worst, longest)
}

// TestReal_truncate: on the real checkpoint, a document longer than a lowered limit is refused by Tokenize, and
// TokenizeTruncated cuts it to exactly the limit, keeping the full ids' prefix and ending in <eos>; the cut input's
// vector is the vector of those ids.
func TestReal_truncate(t *testing.T) {
	home, _ := os.UserHomeDir()
	dir := os.Getenv("GOINFER_EG2_DIR")
	if dir == "" {
		dir = filepath.Join(home, "models", "embeddinggemma-2")
	}
	e, err := LoadEncoder(dir)
	if err != nil {
		t.Fatal(err)
	}
	if err := e.SetMaxTokens(64); err != nil {
		t.Fatal(err)
	}
	text := strings.Repeat("A regulator can only absorb as much variety as it has. ", 40)
	if _, err := e.Tokenize(text, "document"); err == nil || !strings.Contains(err.Error(), "64-token limit") {
		t.Fatalf("Tokenize over the limit: %v", err)
	}
	cut, err := e.TokenizeTruncated(text, "document")
	if err != nil {
		t.Fatal(err)
	}
	if err := e.SetMaxTokens(MaxTokens); err != nil {
		t.Fatal(err)
	}
	full, err := e.Tokenize(text, "document")
	if err != nil {
		t.Fatal(err)
	}
	if len(cut) != 64 || len(full) <= 64 || cut[63] != full[len(full)-1] {
		t.Fatalf("cut %d ids (last %d), full %d (last %d)", len(cut), cut[len(cut)-1], len(full), full[len(full)-1])
	}
	for i := range 63 {
		if cut[i] != full[i] {
			t.Fatalf("cut id %d is %d, the full input's %d", i, cut[i], full[i])
		}
	}
	if err := e.SetMaxTokens(64); err != nil {
		t.Fatal(err)
	}
	vecs, counts, err := e.EncodeTasksTruncated([]string{text}, "document")
	if err != nil {
		t.Fatal(err)
	}
	want, err := e.Model().Embed(cut)
	if err != nil {
		t.Fatal(err)
	}
	var dot float64
	for i := range want {
		dot += float64(want[i]) * float64(vecs[0][i])
	}
	if counts[0] != 64 || dot < 0.9999 {
		t.Errorf("count %d, cosine with the cut ids' vector %.6f", counts[0], dot)
	}
}

// TestReal_truncateKeepsTextAfterEveryPrompt: on the real tokenizer, each of the checkpoint's 20 task names (8 prompt texts) ends in a space
// that merges into the text's first word, so the joint encoding shares all but the prompt's last id; the smallest limit that
// keeps the prompt and one text token cuts to exactly that, and one less is refused.
func TestReal_truncateKeepsTextAfterEveryPrompt(t *testing.T) {
	home, _ := os.UserHomeDir()
	dir := os.Getenv("GOINFER_EG2_DIR")
	if dir == "" {
		dir = filepath.Join(home, "models", "embeddinggemma-2")
	}
	e, err := LoadEncoder(dir)
	if err != nil {
		t.Fatal(err)
	}
	text := strings.Repeat("A regulator can only absorb as much variety as it has. ", 40)
	texts := map[string]bool{}
	for _, name := range e.PromptNames() {
		p, _ := e.PromptText(name)
		texts[p] = true
	}
	if len(e.PromptNames()) != 20 || len(texts) != 8 {
		t.Fatalf("%d task names over %d prompt texts, want the checkpoint's 20 over 8", len(e.PromptNames()), len(texts))
	}
	for _, name := range e.PromptNames() {
		p, _ := e.PromptText(name)
		joint, err := e.tok.Encode(p+text, false)
		if err != nil {
			t.Fatal(err)
		}
		alone, err := e.tok.Encode(p, false)
		if err != nil {
			t.Fatal(err)
		}
		keep := promptPrefix(joint, alone)
		t.Logf("%-22s prompt %d ids alone, %d shared with the joint encoding", name, len(alone), keep)
		if keep != len(alone)-1 || keep < 1 {
			t.Fatalf("%s: the joint encoding shares %d of the prompt's %d ids; want all but the last (its space merges)", name, keep, len(alone))
		}
		if err := e.SetMaxTokens(keep + 3); err != nil {
			t.Fatal(err)
		}
		cut, err := e.TokenizeTruncated(text, name)
		if err != nil || len(cut) != keep+3 || cut[keep+1] != joint[keep] {
			t.Errorf("%s: a limit of %d: %d ids, %v; want the prompt and the text's first id", name, keep+3, len(cut), err)
		}
		if err := e.SetMaxTokens(keep + 2); err != nil {
			t.Fatal(err)
		}
		if _, err := e.TokenizeTruncated(text, name); err == nil {
			t.Errorf("%s: a limit of %d kept no text and was not refused", name, keep+2)
		}
	}
}
