package serveapp

import (
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// S8: every family docs/multimodal.md's support
// table lists has a tower loader. towerload.Attach (the loader serve and goinfer-chat share) dispatches on the
// checkpoint's model_type (`case "..."` clauses of its switch on mt), and every other model_type falls through to Gemma 3's
// SigLIP tower. A speech model has its own loader: serve's isWhisperDir (`visionModelType(path) == "..."`). A listed
// model_type must be one of those or gemma3 itself.

// visionDispatchTypes returns the model_type literals towerload.Attach dispatches on, and those isWhisperDir compares
// visionModelType's result against.
func visionDispatchTypes(t *testing.T) map[string]bool {
	t.Helper()
	fset := token.NewFileSet()
	af, err := parser.ParseFile(fset, "towerload/towerload.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	types := map[string]bool{}
	add := func(e ast.Expr) {
		if lit, ok := e.(*ast.BasicLit); ok && lit.Kind == token.STRING {
			if s, err := strconv.Unquote(lit.Value); err == nil {
				types[s] = true
			}
		}
	}
	isMT := func(e ast.Expr) bool { id, ok := e.(*ast.Ident); return ok && id.Name == "mt" }
	ast.Inspect(af, func(n ast.Node) bool {
		fn, ok := n.(*ast.FuncDecl)
		if !ok || fn.Name.Name != "Attach" {
			return true
		}
		ast.Inspect(fn, func(n ast.Node) bool {
			switch n := n.(type) {
			case *ast.SwitchStmt:
				if isMT(n.Tag) {
					for _, c := range n.Body.List {
						for _, e := range c.(*ast.CaseClause).List {
							add(e)
						}
					}
				}
			case *ast.BinaryExpr:
				if n.Op == token.EQL && isMT(n.X) {
					add(n.Y)
				}
			}
			return true
		})
		return false
	})
	if len(types) == 0 {
		t.Fatal("towerload.Attach dispatches mt on no literal: this check is watching nothing")
	}
	speech, err := parser.ParseFile(fset, "speech.go", nil, 0)
	if err != nil {
		t.Fatal(err)
	}
	before := len(types)
	ast.Inspect(speech, func(n ast.Node) bool {
		fn, ok := n.(*ast.FuncDecl)
		if !ok || fn.Name.Name != "isWhisperDir" {
			return true
		}
		ast.Inspect(fn, func(n ast.Node) bool {
			if be, ok := n.(*ast.BinaryExpr); ok && be.Op == token.EQL {
				if c, ok := be.X.(*ast.CallExpr); ok {
					if id, ok := c.Fun.(*ast.Ident); ok && id.Name == "visionModelType" {
						add(be.Y)
					}
				}
			}
			return true
		})
		return false
	})
	if len(types) == before {
		t.Fatal("isWhisperDir compares visionModelType against no literal: this check is watching nothing")
	}
	return types
}

// tableModelTypes returns the model_types of the support table's rows in docs/multimodal.md.
func tableModelTypes(t *testing.T) []string {
	t.Helper()
	raw, err := os.ReadFile("../../../docs/multimodal.md")
	if err != nil {
		t.Fatal(err)
	}
	doc := string(raw)
	i, j := strings.Index(doc, "<!-- BEGIN images-and-audio support table"), strings.Index(doc, "<!-- END images-and-audio support table -->")
	if i < 0 || j < i {
		t.Fatal("docs/multimodal.md has no support-table block")
	}
	var out []string
	re := regexp.MustCompile("^\\| [^|]*\\(`([a-z0-9_]+)`\\) \\|")
	for ln := range strings.SplitSeq(doc[i:j], "\n") {
		if m := re.FindStringSubmatch(ln); m != nil && m[1] != "model_type" { // not the header row
			out = append(out, m[1])
		}
	}
	if len(out) == 0 {
		t.Fatal("the support table has no rows")
	}
	return out
}

// unloaded returns the model_types with no towerload.Attach case (gemma3 is the fallback's).
func unloaded(types []string, dispatch map[string]bool) []string {
	var miss []string
	for _, mt := range types {
		if mt != "gemma3" && !dispatch[mt] {
			miss = append(miss, mt)
		}
	}
	return miss
}

// TestSupportTable_everyFamilyHasALoader (G-S8a's serve half, and G-S8b's planted "a row with no loader").
func TestSupportTable_everyFamilyHasALoader(t *testing.T) {
	dispatch := visionDispatchTypes(t)
	types := tableModelTypes(t)
	if miss := unloaded(types, dispatch); len(miss) > 0 {
		t.Errorf("the support table lists model_types with no loader: %v (towerload.Attach and isWhisperDir dispatch on %v, gemma3 by fallback)", miss, dispatch)
	}
	// Planted: a family the table might grow before serve does (LLaVA-NeXT, which Ollama's llava tag needs) must be reported.
	if miss := unloaded(append(types, "llava_next"), dispatch); len(miss) != 1 || miss[0] != "llava_next" {
		t.Errorf("a planted row with no loader was not reported: %v", miss)
	}
}
