package paritykey

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// side is one family "f" with dependency files decoder/arch.go (a builder) and decoder/attention.go (an executor),
// whose contents are arch and attn, and its program list progs, every listed fixture's fingerprints being fp.
func side(today, shadow, arch, attn, fp string, progs ...string) Side {
	fx := map[string]string{}
	for _, p := range progs {
		fx[p] = fp
	}
	return Side{Definition: DefinitionFiles, Tail: "kernel_fingerprints=t",
		Today: map[string]string{"f": today}, Shadow: map[string]string{"f": shadow},
		Files:    map[string][]string{"f": {"decoder/arch.go", "decoder/attention.go"}},
		Programs: map[string][]string{"f": progs}, Fixture: fx,
		Content: map[string]string{"decoder/arch.go": arch, "decoder/attention.go": attn}}
}

// loaderSide is side with a loader file: "f" also reads decoder/weights.go, whose contents are weights, and its loader digest stands for
// that file, over one fixture whose entries are id.
func loaderSide(today, shadow, weights, id string) Side {
	s := side(today, shadow, "a1", "x1", "p1", "fx")
	s.Files["f"] = append(s.Files["f"], "decoder/weights.go")
	s.Content["decoder/weights.go"] = weights
	s.Loaders = map[string][]string{"f": {"fx"}}
	s.Dropped = map[string][]string{"f": {"decoder/weights.go"}}
	s.LoaderFixture = map[string]string{"fx": id}
	s.LoaderEntries = map[string]map[string]string{"fx": {"amd64 f32": id}}
	return s
}

// gained is loaderSide with fx's table also holding a config entry.
func gained(today, shadow, weights, id string) Side {
	s := loaderSide(today, shadow, weights, id+"+c")
	s.LoaderEntries["fx"] = map[string]string{"amd64 f32": id, "amd64 config": "c1"}
	return s
}

// TestCompare_classes is W4, week 3's L4 and the builder switch's B5 classifier: every class and reason, from sides built by hand.
func TestCompare_classes(t *testing.T) {
	base := side("t1", "s1", "a1", "x1", "p1", "fx")
	cases := []struct {
		name          string
		before, after Side
		class         Class
		explained     bool
	}{
		{"nothing moved", base, side("t1", "s1", "a1", "x1", "p1", "fx"), AgreeFresh, true},
		{"an executor moved", base, side("t2", "s2", "a1", "x2", "p1", "fx"), AgreeStale, true},
		{"a builder and its program moved", base, side("t2", "s2", "a2", "x1", "p2", "fx"), AgreeStale, true},
		{"a builder moved, no program did", base, side("t2", "s1", "a2", "x1", "p1", "fx"), OldOnly, true},
		{"a builder and an executor moved, the shadow key did not", base, side("t2", "s1", "a2", "x2", "p1", "fx"), OldOnly, false},
		{"a program moved, no dependency did", base, side("t1", "s2", "a1", "x1", "p2", "fx"), NewOnly, false},
		{"the program list changed", side("t1", "t1", "a1", "x1", ""), side("t1", "s2", "a1", "x1", "p1", "fx"), NewOnly, true},
		{"a fixture added to the list, the listed one unchanged", base, func() Side { s := side("t1", "s2", "a1", "x1", "p1", "fx", "fy"); s.Fixture["fy"] = "p9"; return s }(), NewOnly, true},
		{"a fixture added to the list while the listed one's program moved", base, side("t1", "s2", "a1", "x1", "p2", "fx", "fy"), NewOnly, false},
		{"today's tail moved, the shadow key did not", base, func() Side { s := side("t2", "s1", "a1", "x1", "p1", "fx"); s.Tail = "kernel_fingerprints=u"; return s }(), OldOnly, false},
		{"today's key moved, no tracked input did", base, side("t2", "s1", "a1", "x1", "p1", "fx"), OldOnly, false},
		{"a loader file moved, no identity did", loaderSide("t1", "s1", "w1", "l1"), loaderSide("t2", "s1", "w2", "l1"), OldOnly, true},
		{"a loader file and a builder moved, no identity or program did", loaderSide("t1", "s1", "w1", "l1"), func() Side {
			s := loaderSide("t2", "s1", "w2", "l1")
			s.Content["decoder/arch.go"] = "a2"
			return s
		}(), OldOnly, true},
		{"a loader file moved that this family's digest does not stand for", loaderSide("t1", "s1", "w1", "l1"), func() Side {
			s := loaderSide("t2", "s1", "w2", "l1")
			s.Dropped = map[string][]string{"f": {"decoder/gguf.go"}}
			return s
		}(), OldOnly, false},
		{"a loader file and its identity moved", loaderSide("t1", "s1", "w1", "l1"), loaderSide("t2", "s2", "w2", "l2"), AgreeStale, true},
		{"an identity moved, no dependency did", loaderSide("t1", "s1", "w1", "l1"), loaderSide("t1", "s2", "w1", "l2"), NewOnly, false},
		{"a loader fixture gained a table entry, none it held moved", loaderSide("t1", "s1", "w1", "l1"), gained("t1", "s2", "w1", "l1"), NewOnly, true},
		{"a loader fixture gained a table entry while one it held moved", loaderSide("t1", "s1", "w1", "l1"), gained("t1", "s2", "w1", "l2"), NewOnly, false},
		{"the loader list changed", loaderSide("t1", "s1", "w1", "l1"), func() Side {
			s := loaderSide("t1", "s2", "w1", "l1")
			s.Loaders = map[string][]string{"f": {"fx", "fx.gguf"}}
			s.LoaderFixture["fx.gguf"] = "l9"
			return s
		}(), NewOnly, true},
		{"a loader fixture left the list, the program list did not change", func() Side {
			s := loaderSide("t1", "s1", "w1", "l1")
			s.Loaders = map[string][]string{"f": {"fx", "fx.gguf"}}
			s.LoaderFixture["fx.gguf"] = "l9"
			return s
		}(), loaderSide("t1", "s2", "w1", "l1"), NewOnly, false},
		{"the family left the rule, the program list did not change", loaderSide("t1", "s1", "w1", "l1"), func() Side {
			s := loaderSide("t1", "s2", "w1", "l1")
			s.Loaders, s.Dropped = map[string][]string{}, map[string][]string{}
			return s
		}(), NewOnly, false},
		{"a fixture left the program list and the loader list together", func() Side {
			s := loaderSide("t1", "s1", "w1", "l1")
			s.Programs = map[string][]string{"f": {"fx", "gone"}}
			s.Fixture["gone"] = "p1"
			s.Loaders = map[string][]string{"f": {"fx", "gone", "gone.gguf"}}
			s.LoaderFixture["gone"], s.LoaderFixture["gone.gguf"] = "l8", "l9"
			return s
		}(), loaderSide("t1", "s2", "w1", "l1"), NewOnly, true},
		{"the loader list changed while a listed identity moved", loaderSide("t1", "s1", "w1", "l1"), func() Side {
			s := loaderSide("t1", "s2", "w1", "l2")
			s.Loaders = map[string][]string{"f": {"fx", "fx.gguf"}}
			return s
		}(), NewOnly, false},
		{"the key's definition changed, no input did", base, func() Side {
			s := side("t2", "s1", "a1", "x1", "p1", "fx")
			s.Definition = DefinitionPrograms
			return s
		}(), OldOnly, true},
		{"the key's definition changed and an executor moved, the shadow key did not", base, func() Side {
			s := side("t2", "s1", "a1", "x2", "p1", "fx")
			s.Definition = DefinitionPrograms
			return s
		}(), OldOnly, false},
		{"under the builder rule, a builder moved and today's key moved, the shadow key did not", func() Side {
			s := side("t1", "s1", "a1", "x1", "p1", "fx")
			s.Definition = DefinitionPrograms
			return s
		}(), func() Side {
			s := side("t2", "s1", "a2", "x1", "p1", "fx")
			s.Definition = DefinitionPrograms
			return s
		}(), OldOnly, false},
		{"the key's definition changed and a builder moved, the shadow key did not", base, func() Side {
			s := side("t2", "s1", "a2", "x1", "p1", "fx")
			s.Definition = DefinitionPrograms
			return s
		}(), OldOnly, true},
		{"the key's definition changed and a loader file moved, no identity did", loaderSide("t1", "s1", "w1", "l1"), func() Side {
			s := loaderSide("t2", "s1", "w2", "l1")
			s.Definition = DefinitionPrograms
			return s
		}(), OldOnly, true},
		{"under the builder rule, the program's types file moved and today's key moved, the shadow key did not", func() Side {
			s := side("t1", "s1", "a1", "x1", "p1", "fx")
			s.Definition = DefinitionPrograms
			s.Files["f"] = append(s.Files["f"], ProgramTypesFile)
			s.Content[ProgramTypesFile] = "p1"
			return s
		}(), func() Side {
			s := side("t2", "s1", "a1", "x1", "p1", "fx")
			s.Definition = DefinitionPrograms
			s.Files["f"] = append(s.Files["f"], ProgramTypesFile)
			s.Content[ProgramTypesFile] = "p2"
			return s
		}(), OldOnly, false},
		{"under the builder rule, a loader file and a builder moved, no identity or program did", func() Side {
			s := loaderSide("t1", "s1", "w1", "l1")
			s.Definition = DefinitionPrograms
			return s
		}(), func() Side {
			s := loaderSide("t2", "s1", "w2", "l1")
			s.Definition = DefinitionPrograms
			s.Content["decoder/arch.go"] = "a2"
			return s
		}(), OldOnly, true},
		{"under the builder rule, a loader file moved, no identity did", func() Side {
			s := loaderSide("t1", "s1", "w1", "l1")
			s.Definition = DefinitionPrograms
			return s
		}(), func() Side {
			s := loaderSide("t2", "s1", "w2", "l1")
			s.Definition = DefinitionPrograms
			return s
		}(), OldOnly, true},
		{"the key's definition changed for a family with no programs", side("t1", "t1", "a1", "x1", ""), func() Side {
			s := side("t2", "t1", "a1", "x1", "")
			s.Definition = DefinitionPrograms
			return s
		}(), OldOnly, false},
		{"the key's definition switched from programs to loaders for a loader-covered family", func() Side {
			s := loaderSide("t1", "s1", "w1", "l1")
			s.Definition = DefinitionPrograms
			return s
		}(), func() Side {
			s := loaderSide("s1", "s1", "w1", "l1")
			s.Definition = DefinitionLoaders
			return s
		}(), OldOnly, true},
		{"the key's definition switched from programs to loaders for a config-only family", func() Side {
			s := side("t1", "t1", "a1", "x1", "p1", "fx")
			s.Definition = DefinitionPrograms
			return s
		}(), func() Side {
			s := side("t2", "t1", "a1", "x1", "p1", "fx")
			s.Definition = DefinitionLoaders
			return s
		}(), OldOnly, false},
		{"under the loader rule, a dropped loader file moved and today's key moved, the shadow key did not", func() Side {
			s := loaderSide("s1", "s1", "w1", "l1")
			s.Definition = DefinitionLoaders
			return s
		}(), func() Side {
			s := loaderSide("s2", "s1", "w2", "l1")
			s.Definition = DefinitionLoaders
			return s
		}(), OldOnly, false},
	}
	// reasons is each case's Reason: its start, or "" for a verdict that carries none.
	reasons := map[string]string{
		"nothing moved":                                                                                        "",
		"an executor moved":                                                                                    "",
		"a builder and its program moved":                                                                      "",
		"a builder moved, no program did":                                                                      "only builder or loader files moved",
		"a builder and an executor moved, the shadow key did not":                                              "today's key moved on an input the shadow key also reads",
		"a program moved, no dependency did":                                                                   "the shadow key moved while today's did not",
		"the program list changed":                                                                             "the family's program or loader list changed",
		"a fixture added to the list, the listed one unchanged":                                                "the family's program or loader list changed",
		"a fixture added to the list while the listed one's program moved":                                     "the shadow key moved while today's did not",
		"today's tail moved, the shadow key did not":                                                           "today's key moved on an input the shadow key also reads",
		"today's key moved, no tracked input did":                                                              "today's key moved on an input the shadow key also reads",
		"a loader file moved, no identity did":                                                                 "only builder or loader files moved",
		"a loader file and a builder moved, no identity or program did":                                        "only builder or loader files moved",
		"a loader file moved that this family's digest does not stand for":                                     "today's key moved on an input the shadow key also reads",
		"a loader file and its identity moved":                                                                 "",
		"an identity moved, no dependency did":                                                                 "the shadow key moved while today's did not",
		"the loader list changed":                                                                              "the family's program or loader list changed",
		"a loader fixture left the list, the program list did not change":                                      "a loader fixture left the family's list",
		"the family left the rule, the program list did not change":                                            "a loader fixture left the family's list",
		"a fixture left the program list and the loader list together":                                         "the family's program or loader list changed",
		"the loader list changed while a listed identity moved":                                                "the shadow key moved while today's did not",
		"a loader fixture gained a table entry, none it held moved":                                            "a loader fixture's table entries grew",
		"a loader fixture gained a table entry while one it held moved":                                        "the shadow key moved while today's did not",
		"the key's definition changed, no input did":                                                           "the key's definition changed (files -> programs); no input it reads moved",
		"the key's definition changed and an executor moved, the shadow key did not":                           "today's key moved on an input the shadow key also reads",
		"under the builder rule, a builder moved and today's key moved, the shadow key did not":                "today's key moved on an input the shadow key also reads",
		"the key's definition changed and a builder moved, the shadow key did not":                             "the key's definition changed (files -> programs), and the other inputs that moved (decoder/arch.go) are builder or loader files",
		"the key's definition changed and a loader file moved, no identity did":                                "the key's definition changed (files -> programs), and the other inputs that moved (decoder/weights.go) are builder or loader files",
		"under the builder rule, the program's types file moved and today's key moved, the shadow key did not": "today's key moved on an input the shadow key also reads",
		"under the builder rule, a loader file and a builder moved, no identity or program did":                "only builder or loader files moved",
		"under the builder rule, a loader file moved, no identity did":                                         "only builder or loader files moved",
		"the key's definition changed for a family with no programs":                                           "today's key moved on an input the shadow key also reads",
		"the key's definition switched from programs to loaders for a loader-covered family":                   "the key's definition changed (programs -> loaders); no input it reads moved",
		"the key's definition switched from programs to loaders for a config-only family":                      "today's key moved on an input the shadow key also reads",
		"under the loader rule, a dropped loader file moved and today's key moved, the shadow key did not":     "today's key moved on an input the shadow key also reads",
	}
	for _, c := range cases {
		v := Compare(c.before, c.after)
		if len(v) != 1 || v[0].Class != c.class || v[0].Explained != c.explained {
			t.Errorf("%s: got %+v, want class %s explained %v", c.name, v, c.class, c.explained)
			continue
		}
		want, ok := reasons[c.name]
		switch {
		case !ok:
			t.Errorf("%s: no expected reason listed", c.name)
		case want == "" && v[0].Reason != "", want != "" && !strings.HasPrefix(v[0].Reason, want):
			t.Errorf("%s: reason %q, want it to start %q", c.name, v[0].Reason, want)
		}
	}
	after := base
	after.Today = map[string]string{"g": "t"}
	got := Compare(base, after)
	if len(got) != 2 || got[0].Family != "f" || got[0].Class != Removed || got[1].Family != "g" || got[1].Class != Added {
		t.Errorf("added and removed: got %+v", got)
	}
}

// TestBuilderFile names the builders and keeps every other file in the key.
func TestBuilderFile(t *testing.T) {
	for _, p := range []string{"decoder/program.go", "decoder/blockspec.go", "decoder/arch.go", "decoder/config.go", "decoder/config/config.go", "decoder/registry.go", "decoder/arch_llama.go", "decoder/gemma12.go", "decoder/config/config_flint.go",
		"decoder/arch/program.go", "decoder/arch/program_alias.go", "decoder/arch/registry.go", "decoder/arch/features.go", "decoder/arch/residency.go", "decoder/arch/zz_config_alias.go"} {
		if !BuilderFile(p) {
			t.Errorf("%s is a builder", p)
		}
	}
	for _, p := range []string{"decoder/program_cpu.go", "decoder/arch/program_cpu.go", "decoder/arch/arch.go", "decoder/arch/kvgeometry.go", "decoder/attention.go", "decoder/arch_llama_test.go", "decoder/weights.go", "decoder/lfm2.go", "scripts/arch_x.go", "decoder/config/sampling.go", "decoder/config/config_test.go", "decoder/config/config_flint_test.go"} {
		if BuilderFile(p) {
			t.Errorf("%s is not a builder", p)
		}
	}
	if !BuilderFile(ProgramTypesFile) {
		t.Errorf("%s is a builder: the program fingerprints hash the values its types hold", ProgramTypesFile)
	}
	if BuilderFile("internal/runtime/program/methods.go") {
		t.Error("internal/runtime/program/methods.go is not a builder: no program fingerprint sees a method's body")
	}
	if BuilderFile("internal/runtime/program/values.go") {
		t.Error("internal/runtime/program/values.go is not a builder: no program fingerprint sees what a constant means to its readers")
	}
}

// TestBuilderFile_programTypesDeclareOnly holds ProgramTypesFile to what makes it a builder. It allows type declarations only:
// the shapes a program's values take, which its fingerprint hashes. A func or method, a var, an import (another package's type
// brings that package's methods, and an import runs its init) and a const (a constant a builder or an executor reads changes what
// runs while every program stays the same; the constants live in values.go, in every key) each fail it, and so does a directive
// comment (//go:..., //line, // +build), which can change what is compiled or linked without a declaration.
func TestBuilderFile_programTypesDeclareOnly(t *testing.T) {
	path := filepath.Join("..", "..", "..", ProgramTypesFile)
	f, err := parser.ParseFile(token.NewFileSet(), path, nil, parser.ParseComments)
	if err != nil {
		t.Fatal(err)
	}
	for _, d := range f.Decls {
		switch d := d.(type) {
		case *ast.FuncDecl:
			t.Errorf("%s declares func %s: move it to methods.go, which stays in every key", ProgramTypesFile, d.Name.Name)
		case *ast.GenDecl:
			if d.Tok != token.TYPE {
				t.Errorf("%s has a declaration of kind %s: it may declare only types", ProgramTypesFile, d.Tok)
			}
		default:
			t.Errorf("%s has a %T declaration: it may declare only types", ProgramTypesFile, d)
		}
	}
	for _, g := range f.Comments {
		for _, c := range g.List {
			if strings.HasPrefix(c.Text, "//go:") || strings.HasPrefix(c.Text, "//line ") || strings.HasPrefix(c.Text, "/*line ") || strings.HasPrefix(c.Text, "// +build") {
				t.Errorf("%s carries the directive %q: it may declare only types", ProgramTypesFile, c.Text)
			}
		}
	}
}

// TestKey_onTheTree hashes every family of the working tree with both keys, so a manifest or table the package cannot
// read fails here rather than in the shadow job.
func TestKey_onTheTree(t *testing.T) {
	src := Dir("../../..")
	s, err := LoadSide(src)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(s.Tail, KernelTailPrefix) {
		t.Errorf("today's tail %q: the tree's key is not on its kernel table", s.Tail)
	}
	if s.Definition != DefinitionLoaders {
		t.Errorf("the tree's key definition is %q, want %q", s.Definition, DefinitionLoaders)
	}
	// Under DefinitionLoaders today's key includes both the builder rule and the loader rule, so today's key equals the shadow key for every family.
	ruled := 0
	for name := range s.Today {
		if len(s.Loaders[name]) > 0 {
			ruled++
		}
		if s.Today[name] != s.Shadow[name] {
			t.Errorf("%s: today's key %s != shadow key %s under %q", name, s.Today[name], s.Shadow[name], s.Definition)
		}
	}
	if ruled == 0 {
		t.Fatal("no family is under the loader rule")
	}
}

// TestManifestJSON_legacyTree reads a tree from before the records (one testdata/parity_manifest.json) unchanged, so
// gate shadow and the VK0 replay still compare a push that crosses the change.
func TestManifestJSON_legacyTree(t *testing.T) {
	dir := t.TempDir()
	legacy := []byte(`{"shared_sets": {"core": ["a.go"]}, "families": {"f": {"uses": ["core"]}}}`)
	if err := os.MkdirAll(filepath.Join(dir, "testdata"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, LegacyManifestPath), legacy, 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := ManifestJSON(Dir(dir))
	if err != nil || string(got) != string(legacy) {
		t.Fatalf("legacy tree: %q, %v", got, err)
	}
	if _, err := ManifestJSON(Dir(t.TempDir())); err == nil {
		t.Fatal("a tree with neither layout read as a manifest")
	}
}

// TestTodayTail_pinOutOfKey computes today's key with Key and TodayTail over a small tree: under a kernel table, changing
// only go.mod's aikit pin leaves the key unchanged and changing a fingerprint moves it; in a tree without the table, the
// pin is the tail and moves it.
func TestTodayTail_pinOutOfKey(t *testing.T) {
	dir := t.TempDir()
	write := func(path, body string) {
		t.Helper()
		p := filepath.Join(dir, path)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	gomod := func(pin string) {
		write("go.mod", "module m\n\nrequire (\n\tgithub.com/townsendmerino/aikit "+pin+"\n)\n")
	}
	write(SharedSetsFile, `{"core": ["decoder/attention.go"]}`)
	write(RecordsDir+"/f.json", `{"uses": ["core"], "own": [], "deps_hash": "", "status": "validated"}`)
	write("decoder/attention.go", "package decoder\n\nvar x = 1\n")
	key := func() string {
		t.Helper()
		src := Dir(dir)
		m, err := ReadManifest(src)
		if err != nil {
			t.Fatal(err)
		}
		tail, err := TodayTail(src)
		if err != nil {
			t.Fatal(err)
		}
		k, err := Key(src, m, m.Families["f"], tail)
		if err != nil {
			t.Fatal(err)
		}
		return k
	}

	gomod("v1.0.0")
	write(KernelTablePath, `{"amd64[avx2]": {"k": "sha256:aa"}}`)
	k1 := key()
	gomod("v2.0.0")
	if key() != k1 {
		t.Error("under the kernel table, changing only the aikit pin moved today's key")
	}
	write(KernelTablePath, `{"amd64[avx2]": {"k": "sha256:ab"}}`)
	if key() == k1 {
		t.Error("changing a kernel fingerprint left today's key unchanged")
	}

	if err := os.Remove(filepath.Join(dir, KernelTablePath)); err != nil {
		t.Fatal(err)
	}
	k2 := key()
	gomod("v3.0.0")
	if key() == k2 {
		t.Error("in a tree without the kernel table, changing the aikit pin left today's key unchanged")
	}
}

// TestTodayKey_builderRule is the builder switch's rule on a tree: with the key marker, a builder edit leaves a family with
// programs fresh and re-stales one without, a fingerprint edit re-stales the family with programs, and without the marker a
// builder edit re-stales both. A marker with any other value is an error.
func TestTodayKey_builderRule(t *testing.T) {
	dir := t.TempDir()
	write := func(path, body string) {
		t.Helper()
		p := filepath.Join(dir, path)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write(SharedSetsFile, `{"core": ["decoder/attention.go", "decoder/arch.go"]}`)
	write(RecordsDir+"/p.json", `{"uses": ["core"], "own": [], "programs": ["testdata/p-tiny"], "deps_hash": "", "status": "validated"}`)
	write(RecordsDir+"/n.json", `{"uses": ["core"], "own": [], "deps_hash": "", "status": "validated"}`)
	write("decoder/attention.go", "package decoder\n\nvar x = 1\n")
	write("decoder/arch.go", "package decoder\n\nvar a = 1\n")
	write(KernelTablePath, `{"amd64[avx2]": {"k": "sha256:aa"}}`)
	write(ProgramTablePath, `{"amd64": {"testdata/p-tiny": "sha256:p1"}}`)
	keys := func() (p, n string) {
		t.Helper()
		src := Dir(dir)
		m, err := ReadManifest(src)
		if err != nil {
			t.Fatal(err)
		}
		tail, err := TodayTail(src)
		if err != nil {
			t.Fatal(err)
		}
		def, err := TodayDefinition(src)
		if err != nil {
			t.Fatal(err)
		}
		progs, err := ReadProgramTable(src)
		if err != nil {
			t.Fatal(err)
		}
		if p, err = TodayKey(src, m, m.Families["p"], def, tail, progs); err != nil {
			t.Fatal(err)
		}
		if n, err = TodayKey(src, m, m.Families["n"], def, tail, progs); err != nil {
			t.Fatal(err)
		}
		return p, n
	}

	write(KeyDefinitionPath, `{"today": "programs"}`)
	p1, n1 := keys()
	write("decoder/arch.go", "package decoder\n\nvar a = 2\n")
	p2, n2 := keys()
	if p2 != p1 {
		t.Error("under the marker, a builder edit moved the key of a family with programs")
	}
	if n2 == n1 {
		t.Error("under the marker, a builder edit left the key of a family with no programs unchanged")
	}
	write(ProgramTablePath, `{"amd64": {"testdata/p-tiny": "sha256:p2"}}`)
	if p3, _ := keys(); p3 == p2 {
		t.Error("under the marker, a program fingerprint edit left the key of a family with programs unchanged")
	}

	if err := os.Remove(filepath.Join(dir, KeyDefinitionPath)); err != nil {
		t.Fatal(err)
	}
	p4, _ := keys()
	write("decoder/arch.go", "package decoder\n\nvar a = 3\n")
	if p5, _ := keys(); p5 == p4 {
		t.Error("without the marker, a builder edit left the key of a family with programs unchanged")
	}

	if _, err := TodayKey(Dir(dir), &Manifest{}, Family{Programs: []string{"testdata/p-tiny"}}, "programz", "t", nil); err == nil {
		t.Error("TodayKey keyed a family under an unknown definition, want an error")
	}

	write(KeyDefinitionPath, `{"today": "program"}`)
	if def, err := TodayDefinition(Dir(dir)); err == nil {
		t.Errorf("a marker naming %q read as %q, want an error", "program", def)
	}
}

// TestTodayKey_loaderRule verifies DefinitionLoaders: a family under LoaderRule drops decoder/weights.go (and decoder/gguf.go
// when a GGUF fixture is present) in favour of LoaderDigest, matching ShadowKey.
func TestTodayKey_loaderRule(t *testing.T) {
	dir := t.TempDir()
	write := func(path, body string) {
		t.Helper()
		p := filepath.Join(dir, path)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write(SharedSetsFile, `{"core": ["decoder/attention.go", "decoder/arch/program.go", "decoder/weights.go", "decoder/gguf.go"]}`)
	write(RecordsDir+"/g.json", `{"uses": ["core"], "own": [], "programs": ["testdata/g-tiny"], "deps_hash": "", "status": "validated"}`)
	write(RecordsDir+"/d.json", `{"uses": ["core"], "own": [], "programs": ["testdata/d-tiny"], "deps_hash": "", "status": "validated"}`)
	write(RecordsDir+"/m.json", `{"uses": ["core"], "own": [], "programs": ["testdata/m-config"], "deps_hash": "", "status": "validated"}`)
	write("decoder/attention.go", "package decoder\n\nvar x = 1\n")
	write("decoder/arch/program.go", "package arch\n\nvar p = 1\n")
	write("decoder/weights.go", "package decoder\n\nvar w = 1\n")
	write("decoder/gguf.go", "package decoder\n\nvar gg = 1\n")
	write(KernelTablePath, `{"amd64[avx2]": {"k": "sha256:aa"}}`)
	write(ProgramTablePath, `{"amd64": {"testdata/g-tiny": "sha256:pg", "testdata/d-tiny": "sha256:pd", "testdata/m-config": "sha256:pm"}}`)
	write(LoaderTablePath, `{"amd64": {"testdata/g-tiny": {"f32": "1"}, "testdata/g-tiny.gguf": {"f32": "2"}, "testdata/d-tiny": {"f32": "3"}}}`)
	write(KeyDefinitionPath, `{"today": "loaders"}`)

	src := Dir(dir)
	readKeys := func() (g, d, m string) {
		t.Helper()
		s, err := LoadSide(src)
		if err != nil {
			t.Fatal(err)
		}
		for _, k := range []string{"g", "d", "m"} {
			if s.Today[k] != s.Shadow[k] {
				t.Fatalf("%s: today %s != shadow %s", k, s.Today[k], s.Shadow[k])
			}
		}
		return s.Today["g"], s.Today["d"], s.Today["m"]
	}

	g1, d1, m1 := readKeys()
	// Builder edit in decoder/arch/program.go leaves all three program families unchanged.
	write("decoder/arch/program.go", "package arch\n\nvar p = 2\n")
	if g2, d2, m2 := readKeys(); g2 != g1 || d2 != d1 || m2 != m1 {
		t.Errorf("builder edit moved keys: g=%v d=%v m=%v", g2 != g1, d2 != d1, m2 != m1)
	}
	// Editing decoder/weights.go leaves g and d (both in LoaderRule) unchanged, and moves m (config-only).
	write("decoder/weights.go", "package decoder\n\nvar w = 2\n")
	g3, d3, m3 := readKeys()
	if g3 != g1 || d3 != d1 {
		t.Errorf("weights.go edit moved loader-covered family: g=%v d=%v", g3 != g1, d3 != d1)
	}
	if m3 == m1 {
		t.Error("weights.go edit left config-only family m unchanged")
	}
	// Editing decoder/gguf.go leaves g (has .gguf fixture) unchanged, and moves d and m.
	write("decoder/gguf.go", "package decoder\n\nvar gg = 2\n")
	g4, d4, m4 := readKeys()
	if g4 != g3 {
		t.Error("gguf.go edit moved GGUF-covered family g")
	}
	if d4 == d3 || m4 == m3 {
		t.Errorf("gguf.go edit left non-GGUF family unchanged: d=%v m=%v", d4 == d3, m4 == m3)
	}
	// Moving g's loader identity moves g alone.
	write(LoaderTablePath, `{"amd64": {"testdata/g-tiny": {"f32": "1"}, "testdata/g-tiny.gguf": {"f32": "9"}, "testdata/d-tiny": {"f32": "3"}}}`)
	g5, d5, m5 := readKeys()
	if g5 == g4 || d5 != d4 || m5 != m4 {
		t.Errorf("g.gguf loader identity edit: gMoved=%v dMoved=%v mMoved=%v", g5 != g4, d5 != d4, m5 != m4)
	}
}

// TestProgramsDigest_needsATable: a family with programs and no table to read them from is an error, never the digest of
// nothing.
func TestProgramsDigest_needsATable(t *testing.T) {
	for _, tab := range []map[string]map[string]string{nil, {}} {
		if d, err := ProgramsDigest([]string{"testdata/llama-tiny"}, tab); err == nil {
			t.Errorf("table %v: digest %q, want an error", tab, d)
		}
	}
}

// TestLoaderDigest is SB4's shadow input: the digest reads every GOARCH and mode of the listed fixtures, in any order,
// moves when one mode's entry moves, ignores fixtures not listed, and refuses an empty table or a missing fixture. The
// committed table holds every program fixture that has weights.
func TestLoaderDigest(t *testing.T) {
	tab := map[string]map[string]map[string]string{
		"amd64": {"a": {"f32": "1", "int8": "2"}, "b": {"f32": "3"}, "c": {"f32": "9"}},
		"arm64": {"a": {"f32": "1", "int8": "2"}, "b": {"f32": "3"}},
	}
	d1, err := LoaderDigest([]string{"a", "b"}, tab)
	if err != nil {
		t.Fatal(err)
	}
	if d2, _ := LoaderDigest([]string{"b", "a"}, tab); d2 != d1 {
		t.Error("the digest depends on the fixtures' order")
	}
	tab["amd64"]["c"]["f32"] = "10"
	if d2, _ := LoaderDigest([]string{"a", "b"}, tab); d2 != d1 {
		t.Error("a fixture not listed moved the digest")
	}
	tab["arm64"]["a"]["int8"] = "4"
	if d2, _ := LoaderDigest([]string{"a", "b"}, tab); d2 == d1 {
		t.Error("one mode's entry moved and the digest did not")
	}
	if _, err := LoaderDigest([]string{"a", "c"}, tab); err == nil {
		t.Error("c has no arm64 entry, and the digest took it")
	}
	if _, err := LoaderDigest(nil, tab); err == nil {
		t.Error("an empty fixture list gave a digest")
	}
	for _, empty := range []map[string]map[string]map[string]string{nil, {}} {
		if _, err := LoaderDigest([]string{"a"}, empty); err == nil {
			t.Error("an empty table gave a digest")
		}
	}

	src := Dir("../../..")
	real, err := ReadLoaderTable(src)
	if err != nil || real == nil {
		t.Fatalf("read %s: %v", LoaderTablePath, err)
	}
	m, err := ReadManifest(src)
	if err != nil {
		t.Fatal(err)
	}
	checked, gguf := 0, 0
	for name, fam := range m.Families {
		var withWeights []string
		for _, p := range fam.Programs {
			if _, err := os.Stat(filepath.Join("../../..", p, "model.safetensors")); err == nil {
				withWeights = append(withWeights, p)
			}
			if _, err := os.Stat(filepath.Join("../../..", p+".gguf")); err == nil {
				withWeights = append(withWeights, p+".gguf")
				gguf++
			}
		}
		if len(withWeights) == 0 {
			continue
		}
		if _, err := LoaderDigest(withWeights, real); err != nil {
			t.Errorf("%s: %v", name, err)
		}
		checked++
	}
	if checked == 0 || gguf == 0 {
		t.Fatalf("checked %d families, %d GGUF fixtures: the committed table was not exercised", checked, gguf)
	}
	t.Logf("%d families, %d of their fixtures GGUF", checked, gguf)
}

// TestLoaderRule: a family qualifies only with programs all in the table, for every GOARCH; a GGUF fixture beside a program fixture joins
// its list and lets gguf.go go too.
func TestLoaderRule(t *testing.T) {
	entry := map[string]string{"f32": "1"}
	tab := map[string]map[string]map[string]string{
		"amd64": {"a": entry, "b": entry, "b.gguf": entry, "only-amd64": entry},
		"arm64": {"a": entry, "b": entry, "b.gguf": entry},
	}
	const weights, gguf = "decoder/weights.go", "decoder/gguf.go"
	for _, c := range []struct {
		name     string
		programs []string
		fixtures []string
		dropped  []string
	}{
		{"no programs", nil, nil, nil},
		{"a directory fixture", []string{"a"}, []string{"a"}, []string{weights}},
		{"a GGUF beside it", []string{"b", "a"}, []string{"a", "b", "b.gguf"}, []string{weights, gguf}},
		{"a fixture with no entry", []string{"a", "config-only"}, nil, nil},
		{"a fixture on one GOARCH only", []string{"only-amd64"}, nil, nil},
	} {
		fx, dr := LoaderRule(Family{Programs: c.programs}, tab)
		if strings.Join(fx, ",") != strings.Join(c.fixtures, ",") || strings.Join(dr, ",") != strings.Join(c.dropped, ",") {
			t.Errorf("%s: fixtures %v, dropped %v; want %v, %v", c.name, fx, dr, c.fixtures, c.dropped)
		}
	}
}
