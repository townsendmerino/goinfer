package decoder

import (
	"encoding/json"
	"go/ast"
	"go/build"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"os"
	"path/filepath"
	"reflect"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"testing"
)

// TestParityManifest_adapterFilesOwned is VK2's census: every parity
// family's key covers the file holding its registry adapter, and the arch_*.go file of every adapter or helper that
// adapter reaches, so an edit to a family's adapter re-stales that family and an edit to another's does not reach it.
// The adapter is found through the live registry map, the calls by parsing the adapters' files.
func TestParityManifest_adapterFilesOwned(t *testing.T) {
	raw, err := parityManifestJSON()
	if err != nil {
		t.Fatal(err)
	}
	var m parityManifest
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}

	// Every top-level function in decoder's non-test files, by name, with its file and declaration.
	fset := token.NewFileSet()
	paths, err := filepath.Glob("../internal/runtime/families/*.go")
	if err != nil {
		t.Fatal(err)
	}
	declFile := map[string]string{}
	decls := map[string]*ast.FuncDecl{}
	for _, p := range paths {
		if strings.HasSuffix(p, "_test.go") {
			continue
		}
		f, err := parser.ParseFile(fset, p, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		for _, d := range f.Decls {
			if fd, ok := d.(*ast.FuncDecl); ok && fd.Recv == nil && fd.Body != nil {
				declFile[fd.Name.Name] = "internal/runtime/families/" + filepath.Base(p)
				decls[fd.Name.Name] = fd
			}
		}
	}
	// reach is the arch_*.go files an adapter's body reaches through calls, transitively through those files' functions.
	reach := func(name string) []string {
		seen, files := map[string]bool{}, map[string]bool{}
		var walk func(string)
		walk = func(n string) {
			fd := decls[n]
			if seen[n] || fd == nil {
				return
			}
			seen[n] = true
			ast.Inspect(fd.Body, func(x ast.Node) bool {
				if id, ok := x.(*ast.Ident); ok && decls[id.Name] != nil && strings.HasPrefix(filepath.Base(declFile[id.Name]), "arch_") {
					files[declFile[id.Name]] = true
					walk(id.Name)
				}
				return true
			})
		}
		walk(name)
		out := make([]string, 0, len(files))
		for f := range files {
			out = append(out, f)
		}
		slices.Sort(out)
		return out
	}

	for fam, fp := range m.Families {
		adapter, ok := registry[strings.ReplaceAll(fam, "-", "_")]
		if !ok {
			t.Errorf("%s: no registry entry for the family (model_type %q)", fam, strings.ReplaceAll(fam, "-", "_"))
			continue
		}
		fn := runtime.FuncForPC(reflect.ValueOf(adapter).Pointer())
		file, _ := fn.FileLine(fn.Entry())
		name := fn.Name()[strings.LastIndex(fn.Name(), ".")+1:]
		covered := familyDepFiles(&m, fp)
		need := append([]string{"internal/runtime/families/" + filepath.Base(file)}, reach(name)...)
		for _, f := range need {
			if !slices.Contains(covered, f) {
				t.Errorf("%s: %s reaches %s, which the family's key does not cover (add it to its own list)", fam, name, f)
			}
		}
	}
}

// configFamilyFile reports whether path (repo-relative) is one of decoder/config's per-family config_<family>.go files.
func configFamilyFile(path string) bool {
	return strings.HasPrefix(path, "decoder/config/config_") && strings.HasSuffix(path, ".go") && !strings.HasSuffix(path, "_test.go")
}

// TestParityManifest_configFilesOwned is the census of decoder/config's per-family files. A family reaches a
// config_<family>.go file when a go/types walk from its registry adapter (through internal/runtime/families and
// decoder/config, following calls, references to types, and the UnmarshalJSON/UnmarshalText hooks encoding/json runs)
// lands on a declaration in it. Every family also reaches what families.Resolve and decoder/config's shared files
// (config.go, the JSON decode of Config) reach. Rules:
//   - each file a family reaches is in that family's key (a shared set it uses, or its own list);
//   - no config_<family>.go sits in a shared set unless every parity family reaches it;
//   - every config_<family>.go is reached by some registry adapter, and its declarations are named nowhere outside
//     decoder/config and internal/runtime/families, so the walk sees every path into it.
func TestParityManifest_configFilesOwned(t *testing.T) {
	t.Parallel()
	raw, err := parityManifestJSON()
	if err != nil {
		t.Fatal(err)
	}
	var m parityManifest
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	root, err := filepath.Abs("..")
	if err != nil {
		t.Fatal(err)
	}
	const (
		modPath = "github.com/townsendmerino/goinfer"
		famPath = modPath + "/internal/runtime/families"
		cfgPath = modPath + "/decoder/config"
	)
	fset := token.NewFileSet()
	imp := importer.ForCompiler(fset, "source", nil)
	posKey := func(p token.Pos) string { return fset.Position(p).String() }
	rel := func(p token.Pos) string {
		name := fset.Position(p).Filename
		if !filepath.IsAbs(name) {
			name, _ = filepath.Abs(name)
		}
		r, err := filepath.Rel(root, name)
		if err != nil || strings.HasPrefix(r, "..") {
			return ""
		}
		return filepath.ToSlash(r)
	}
	type node struct {
		n    ast.Node // a *ast.FuncDecl or an *ast.TypeSpec
		info *types.Info
	}
	decls := map[string]node{} // by the position of the declared name
	type parsed struct {
		files []*ast.File
		info  *types.Info
	}
	load := func(ip string) parsed {
		dir := filepath.Join(root, strings.TrimPrefix(ip, modPath+"/"))
		ents, err := os.ReadDir(dir)
		if err != nil {
			t.Fatal(err)
		}
		var files []*ast.File
		for _, e := range ents {
			n := e.Name()
			if !strings.HasSuffix(n, ".go") || strings.HasSuffix(n, "_test.go") {
				continue
			}
			if ok, err := build.Default.MatchFile(dir, n); err != nil || !ok {
				continue
			}
			f, err := parser.ParseFile(fset, filepath.Join(dir, n), nil, 0)
			if err != nil {
				t.Fatal(err)
			}
			files = append(files, f)
		}
		info := &types.Info{Uses: map[*ast.Ident]types.Object{}, Defs: map[*ast.Ident]types.Object{}}
		if _, err := (&types.Config{Importer: imp}).Check(ip, fset, files, info); err != nil {
			t.Fatalf("type-checking %s: %v", ip, err)
		}
		for _, f := range files {
			for _, d := range f.Decls {
				switch d := d.(type) {
				case *ast.FuncDecl:
					decls[posKey(d.Name.Pos())] = node{d, info}
				case *ast.GenDecl:
					for _, s := range d.Specs {
						if ts, ok := s.(*ast.TypeSpec); ok {
							decls[posKey(ts.Name.Pos())] = node{ts, info}
						}
					}
				}
			}
		}
		return parsed{files, info}
	}
	fam, cfg := load(famPath), load(cfgPath)

	// reach walks from roots and returns each config_<family>.go file it lands on, with the declaration that first named it.
	reach := func(roots []node) map[string]string {
		seen, files := map[string]bool{}, map[string]string{}
		var visit func(nd node, from string)
		visit = func(nd node, from string) {
			var body ast.Node
			switch d := nd.n.(type) {
			case *ast.FuncDecl:
				if d.Body == nil {
					return
				}
				body = d.Body
			case *ast.TypeSpec:
				body = d.Type
				if tn, ok := nd.info.Defs[d.Name].(*types.TypeName); ok {
					ms := types.NewMethodSet(types.NewPointer(tn.Type()))
					for i := 0; i < ms.Len(); i++ {
						if fn := ms.At(i).Obj(); fn.Name() == "UnmarshalJSON" || fn.Name() == "UnmarshalText" {
							if k := posKey(fn.Pos()); !seen[k] && decls[k].n != nil {
								seen[k] = true
								visit(decls[k], d.Name.Name+"."+fn.Name())
							}
						}
					}
				}
			}
			ast.Inspect(body, func(x ast.Node) bool {
				id, ok := x.(*ast.Ident)
				if !ok {
					return true
				}
				obj := nd.info.Uses[id]
				if obj == nil || obj.Pkg() == nil || (obj.Pkg().Path() != famPath && obj.Pkg().Path() != cfgPath) {
					return true
				}
				if f := rel(obj.Pos()); configFamilyFile(f) && files[f] == "" {
					files[f] = from + " names " + id.Name
				}
				if _, isVar := obj.(*types.Var); isVar { // a var (Registry, say) is not followed: its initializer is not this path
					return true
				}
				k := posKey(obj.Pos())
				if seen[k] || decls[k].n == nil {
					return true
				}
				seen[k] = true
				visit(decls[k], id.Name)
				return true
			})
		}
		for _, r := range roots {
			name := ""
			switch d := r.n.(type) {
			case *ast.FuncDecl:
				name = d.Name.Name
				seen[posKey(d.Name.Pos())] = true
			case *ast.TypeSpec:
				name = d.Name.Name
				seen[posKey(d.Name.Pos())] = true
			}
			visit(r, name)
		}
		return files
	}

	// The shared roots: families.Resolve, and every declaration in decoder/config outside its config_<family>.go files.
	var shared []node
	topFunc := map[string]node{} // families' top-level functions by name
	for _, f := range fam.files {
		for _, d := range f.Decls {
			if fd, ok := d.(*ast.FuncDecl); ok && fd.Recv == nil {
				topFunc[fd.Name.Name] = node{fd, fam.info}
			}
		}
	}
	if r, ok := topFunc["Resolve"]; ok {
		shared = append(shared, r)
	} else {
		t.Fatal("families.Resolve not found: the shared walk would start nowhere")
	}
	for _, f := range cfg.files {
		if configFamilyFile(rel(f.Pos())) {
			continue
		}
		for _, d := range f.Decls {
			switch d := d.(type) {
			case *ast.FuncDecl:
				shared = append(shared, node{d, cfg.info})
			case *ast.GenDecl:
				for _, s := range d.Specs {
					if ts, ok := s.(*ast.TypeSpec); ok {
						shared = append(shared, node{ts, cfg.info})
					}
				}
			}
		}
	}
	sharedReach := reach(shared)

	// Per registry entry: the adapter's own reach.
	adapterReach := map[string]map[string]string{}
	for mt, adapter := range registry {
		fn := runtime.FuncForPC(reflect.ValueOf(adapter).Pointer())
		name := fn.Name()[strings.LastIndex(fn.Name(), ".")+1:]
		r, ok := topFunc[name]
		if !ok {
			t.Errorf("registry[%q]: adapter %s is not a top-level function in internal/runtime/families; the walk cannot start", mt, fn.Name())
			continue
		}
		adapterReach[mt] = reach([]node{r})
	}

	// Rule 1: each family's key covers every config_<family>.go file it reaches.
	reachedBy := map[string][]string{} // config file -> parity families that reach it
	for famName, fp := range m.Families {
		mt := strings.ReplaceAll(famName, "-", "_")
		ar, ok := adapterReach[mt]
		if !ok {
			t.Errorf("%s: no registry adapter for model_type %q", famName, mt)
			continue
		}
		covered := familyDepFiles(&m, fp)
		need := map[string]string{}
		for f, why := range sharedReach {
			need[f] = "every family (" + why + ")"
		}
		for f, why := range ar {
			if need[f] == "" {
				need[f] = why
			}
		}
		for f, why := range need {
			reachedBy[f] = append(reachedBy[f], famName)
			if !slices.Contains(covered, f) {
				t.Errorf("%s reaches %s (%s), which the family's key does not cover: add it to the family's own list", famName, f, why)
			}
		}
	}

	// Rule 2: a shared set holds a config_<family>.go file only when every parity family reaches it.
	var everyFamily []string
	for set, files := range m.SharedSets {
		for _, f := range files {
			if !configFamilyFile(f) {
				continue
			}
			if by := reachedBy[f]; len(by) != len(m.Families) {
				slices.Sort(by)
				t.Errorf("shared set %q holds %s, which %d of %d parity families reach (%s): move it to those families' own lists",
					set, f, len(by), len(m.Families), strings.Join(by, ", "))
			} else if !slices.Contains(everyFamily, f) {
				everyFamily = append(everyFamily, f)
			}
		}
	}

	// Rule 3: the walk sees every path into the per-family files.
	cfgFiles, err := filepath.Glob(filepath.Join(root, "decoder", "config", "config_*.go"))
	if err != nil {
		t.Fatal(err)
	}
	var names []string // declarations in per-family files that only the walk's packages may name
	for _, f := range cfg.files {
		p := rel(f.Pos())
		if !configFamilyFile(p) {
			continue
		}
		if sharedReach[p] != "" {
			continue // every family reaches it already, so another caller adds no family
		}
		for _, d := range f.Decls {
			switch d := d.(type) {
			case *ast.FuncDecl:
				names = append(names, d.Name.Name)
			case *ast.GenDecl:
				for _, s := range d.Specs {
					if ts, ok := s.(*ast.TypeSpec); ok {
						names = append(names, ts.Name.Name)
					}
				}
			}
		}
	}
	for _, abs := range cfgFiles {
		p := filepath.ToSlash(strings.TrimPrefix(abs, root+string(filepath.Separator)))
		if !configFamilyFile(p) || sharedReach[p] != "" {
			continue
		}
		hit := false
		for _, ar := range adapterReach {
			if ar[p] != "" {
				hit = true
				break
			}
		}
		if !hit {
			t.Errorf("%s is reached by no registry adapter and not by the shared path: the census cannot place it", p)
		}
	}
	if len(names) == 0 {
		t.Fatal("no per-family declarations found: the outside-caller check would cover nothing")
	}
	named := regexp.MustCompile(`\.(` + strings.Join(names, "|") + `)\b`)
	skip := map[string]bool{"decoder/config": true, "internal/runtime/families": true}
	err = filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		r := filepath.ToSlash(strings.TrimPrefix(path, root+string(filepath.Separator)))
		if d.IsDir() {
			if path != root && (strings.HasPrefix(d.Name(), ".") || d.Name() == "testdata" || skip[r]) {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(r, ".go") || strings.HasSuffix(r, "_test.go") {
			return nil
		}
		b, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		if !named.Match(b) {
			return nil
		}
		f, err := parser.ParseFile(token.NewFileSet(), path, b, parser.SkipObjectResolution) // code only: a comment naming one is no path
		if err != nil {
			return err
		}
		ast.Inspect(f, func(x ast.Node) bool {
			if se, ok := x.(*ast.SelectorExpr); ok && slices.Contains(names, se.Sel.Name) {
				t.Errorf("%s names %s, a declaration in a per-family config file, from outside the census's packages: extend the walk to follow it", r, se.Sel.Name)
			}
			return true
		})
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	slices.Sort(everyFamily)
	t.Logf("%d registry adapters walked; config files every family reaches: %v; per-family files in a shared set by right: %v", len(adapterReach), sortedKeys(sharedReach), everyFamily)
}
