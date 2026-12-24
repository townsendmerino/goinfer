package site

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A grader file and the conversation may each come from their own record, and a machine's conditions are held to the
// records its figures come from, not to another machine's.
func TestSpeedSources_recordPerGradeFile(t *testing.T) {
	root, in := speedRoot(t)
	if err := os.Rename(filepath.Join(root, "rec", "lc"), filepath.Join(root, "conv")); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(root, "other"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "other", "README.md"), []byte("boost was on\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "conv", "README.md"), []byte("a long talk\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "other", "grade.txt"),
		[]byte(`{"model":"b","depth":128,"config":"greedy","peer":"ollama","goinfer":[7.25],"peer_runs":[5],"outcome":"AHEAD"}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	src := in.SpeedSources
	src.Conversation.Record, src.Conversation.Dir, src.Conversation.Facts = "conv", ".", []string{"a long talk"}
	src.Grades = append(src.Grades, GradeFile{Machine: "mac", Record: "other", File: "grade.txt", Decode: "median"})
	src.Machines = append(src.Machines, SpeedMachine{Key: "mac", Peers: []string{"ollama"}, Facts: []string{"boost was on"}})
	b, err := GenerateSpeed(root, src)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(b), "7.25") || !strings.Contains(string(b), "10.5") {
		t.Fatalf("a cell of one of the two records is missing:\n%s", b)
	}
	if err := os.WriteFile(filepath.Join(root, filepath.FromSlash(speedDir), "speed.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	if err := CheckSpeed(root, in); err != nil {
		t.Fatalf("facts that are in their own records must pass: %v", err)
	}
	src.Machines[1].Facts = []string{"boost was off"} // true of the other machine's record only
	if err := CheckSpeed(root, in); err == nil || !strings.Contains(err.Error(), "boost was off") {
		t.Errorf("a fact from another machine's record must be refused, got %v", err)
	}
}

// The long group sits at 3,900 tokens where that was measured and at 1,024 where the model's window stops short of it,
// and the full-attention warning belongs to the first only.
func TestSpeedGroups_longPromptDepth(t *testing.T) {
	m, _ := realSpeeds(t)
	groups := map[string]SpeedGroup{} // by model and machine
	for _, f := range m.Speeds.Families {
		for _, ms := range f {
			for _, b := range ms.Blocks {
				for _, g := range b.Groups {
					if strings.HasPrefix(g.Title, "Long") {
						groups[ms.Name+"|"+b.Machine.Key] = g
					}
				}
			}
		}
	}
	for _, tc := range []struct {
		at, title, depth string
		warn             bool
	}{
		{"Phi-3 mini 4k|cpu", "Long prompt · 3,900 tokens for both", "|3900|", true},
		{"Phi-3 mini 4k|cuda", "Longer prompt · 1,024 tokens for both", "|1024|", false},
		{"Phi-3 mini 4k|mac", "Longer prompt · 1,024 tokens for both", "|1024|", false},
		{"Gemma 3 1B|cuda", "Long prompt · 3,900 tokens for both", "|3900|", false},
	} {
		g := groups[tc.at]
		if g.Title != tc.title || (g.Warn != "") != tc.warn || len(g.Charts) == 0 {
			t.Errorf("%s: title %q, warning %q, %d charts; want %q, warned %v", tc.at, g.Title, g.Warn, len(g.Charts), tc.title, tc.warn)
		}
		for _, c := range g.Charts {
			if !strings.Contains(c.Key, tc.depth) || !c.Measured() {
				t.Errorf("%s: chart %s is not a measured one at %s", tc.at, c.Key, tc.depth)
			}
		}
	}
}
