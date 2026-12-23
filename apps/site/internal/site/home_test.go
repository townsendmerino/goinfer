package site

import (
	"go/ast"
	"go/parser"
	"go/token"
	"html"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// The home page's struct example must be a complete, syntactically valid Go program matching the README's opening Go
// block verbatim, and every infer.<Name> symbol it references must exist in package infer.
func TestHome_heroCodeIsFromTheExample(t *testing.T) {
	needRepo(t)
	tpl, err := templateFS.ReadFile("templates/home.html")
	if err != nil {
		t.Fatal(err)
	}
	m := regexp.MustCompile(`(?s)<figure class="herocode">\s*<pre><code>(.*?)</code></pre>`).FindSubmatch(tpl)
	if m == nil {
		t.Fatal("home.html has no herocode block")
	}
	code := strings.TrimSpace(html.UnescapeString(string(m[1])))

	fset := token.NewFileSet()
	file, err := parser.ParseFile(fset, "hero.go", code, parser.AllErrors)
	if err != nil {
		t.Fatalf("home.html herocode is not a complete valid Go program: %v\n%s", err, code)
	}
	if file.Name.Name != "main" {
		t.Errorf("herocode package is %q, want main", file.Name.Name)
	}
	for _, want := range []string{"infer.Open(", "infer.GenerateStruct[Person]("} {
		if !strings.Contains(code, want) {
			t.Errorf("herocode missing %q", want)
		}
	}

	readme, err := os.ReadFile(filepath.Join(repoRoot, "README.md"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(readme), "```go\n"+code+"\n```") {
		t.Errorf("home.html herocode does not match README.md's Go block verbatim")
	}

	// Verify every infer.<Sel> referenced in the hero program is exported by repoRoot/infer.
	inferFiles, err := filepath.Glob(filepath.Join(repoRoot, "infer", "*.go"))
	if err != nil || len(inferFiles) == 0 {
		t.Fatalf("infer/*.go: %v", err)
	}
	exported := map[string]bool{}
	for _, p := range inferFiles {
		if strings.HasSuffix(p, "_test.go") {
			continue
		}
		af, err := parser.ParseFile(token.NewFileSet(), p, nil, 0)
		if err != nil {
			t.Fatalf("%s: %v", p, err)
		}
		for _, d := range af.Decls {
			switch d := d.(type) {
			case *ast.FuncDecl:
				if d.Recv == nil && d.Name.IsExported() {
					exported[d.Name.Name] = true
				}
			case *ast.GenDecl:
				for _, sp := range d.Specs {
					switch sp := sp.(type) {
					case *ast.TypeSpec:
						if sp.Name.IsExported() {
							exported[sp.Name.Name] = true
						}
					case *ast.ValueSpec:
						for _, n := range sp.Names {
							if n.IsExported() {
								exported[n.Name] = true
							}
						}
					}
				}
			}
		}
	}
	ast.Inspect(file, func(n ast.Node) bool {
		sel, ok := n.(*ast.SelectorExpr)
		if !ok {
			return true
		}
		if id, ok := sel.X.(*ast.Ident); ok && id.Name == "infer" {
			if !exported[sel.Sel.Name] {
				t.Errorf("herocode references infer.%s, which is not exported by package infer", sel.Sel.Name)
			}
		}
		return true
	})
}
