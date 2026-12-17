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
// table lists has a serve loader. loadVisionTower dispatches on the checkpoint's model_type (`mt == "..."` branches),
// and every other model_type falls through to Gemma 3's SigLIP tower; a speech model is served by its own loader
// (isWhisperDir: `visionModelType(path) == "..."`). A listed model_type must be one of those branches or gemma3 itself.

// visionDispatchTypes returns the model_type literals loadVisionTower compares mt against, and those isWhisperDir
// compares visionModelType's result against.
func visionDispatchTypes(t *testing.T) map[string]bool {
	t.Helper()
	types := map[string]bool{}
	scan := func(file, fnName string, subject func(ast.Expr) bool) {
		fset := token.NewFileSet()
		af, err := parser.ParseFile(fset, file, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		found := false
		ast.Inspect(af, func(n ast.Node) bool {
			fn, ok := n.(*ast.FuncDecl)
			if !ok || fn.Name.Name != fnName {
				return true
			}
			ast.Inspect(fn, func(n ast.Node) bool {
				be, ok := n.(*ast.BinaryExpr)
				if !ok || be.Op != token.EQL || !subject(be.X) {
					return true
				}
				if lit, ok := be.Y.(*ast.BasicLit); ok && lit.Kind == token.STRING {
					if s, err := strconv.Unquote(lit.Value); err == nil {
						types[s], found = true, true
					}
				}
				return true
			})
			return false
		})
		if !found {
			t.Fatalf("%s's %s compares no model_type against a literal: this check is watching nothing", file, fnName)
		}
	}
	scan("towers_load.go", "loadVisionTower", func(x ast.Expr) bool {
		id, ok := x.(*ast.Ident)
		return ok && id.Name == "mt"
	})
	scan("speech.go", "isWhisperDir", func(x ast.Expr) bool {
		c, ok := x.(*ast.CallExpr)
		if !ok {
			return false
		}
		id, ok := c.Fun.(*ast.Ident)
		return ok && id.Name == "visionModelType"
	})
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

// unloaded returns the model_types with no loadVisionTower branch (gemma3 is the fallback's).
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
		t.Errorf("the support table lists model_types serve has no loader for: %v (loadVisionTower and isWhisperDir dispatch on %v, gemma3 by fallback)", miss, dispatch)
	}
	// Planted: a family the table might grow before serve does (LLaVA-NeXT, which Ollama's llava tag needs) must be reported.
	if miss := unloaded(append(types, "llava_next"), dispatch); len(miss) != 1 || miss[0] != "llava_next" {
		t.Errorf("a planted row with no loader was not reported: %v", miss)
	}
}
