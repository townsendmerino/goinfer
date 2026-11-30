//go:build gpu && goinfer_testhooks

package webgpu

import (
	"go/ast"
	"go/parser"
	"go/printer"
	"go/token"
	"os"
	"slices"
	"strings"
	"testing"
)

// srcOf reads one of this package's files for the source-level guards below. Several of these
// defects have no reachable behavioural test on this machine — they need a Nemotron or DeltaNet
// model resident on a GPU — and a test that skipped would be the "a skip is not a pass" trap
// rather than coverage.
func srcOf(t *testing.T, name string) string {
	t.Helper()
	b, err := os.ReadFile(name)
	if err != nil {
		t.Fatalf("read %s: %v", name, err)
	}
	return string(b)
}

// TestNemotronBlockKind_hasADefault pins, on the source, that BuildResident's block-kind switch
// for Nemotron has a default. BuildResident admits Nemotron regardless of DecodeRunnerEligible
// (decoder/residency.go calls that predicate "the one predicate every backend's admission funnels
// through"), so this switch is the last place the shape is checked, and an unhandled kind
// (nemoMoE) would append a layer with nil weights that decoderunner.go's gemv nil-dereferences on
// the first token. Reachable through the exported ResidencyBackend.BuildResident.
func TestNemotronBlockKind_hasADefault(t *testing.T) {
	fset := token.NewFileSet()
	var found, hasDefault bool
	for _, file := range []string{"residency.go", "residency_layer.go"} {
		af, err := parser.ParseFile(fset, file, nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", file, err)
		}
		ast.Inspect(af, func(n ast.Node) bool {
			sw, ok := n.(*ast.SwitchStmt)
			if !ok || sw.Tag == nil {
				return true
			}
			var tag strings.Builder
			_ = printer.Fprint(&tag, fset, sw.Tag)
			if !strings.Contains(tag.String(), "NemotronBlockKind") {
				return true
			}
			found = true
			for _, st := range sw.Body.List {
				if cc, ok := st.(*ast.CaseClause); ok && cc.List == nil {
					hasDefault = true
				}
			}
			return true
		})
	}
	if !found {
		t.Fatal("no switch on NemotronBlockKind — this guard is watching nothing")
	}
	if !hasDefault {
		t.Error("the NemotronBlockKind switch has no default: an unhandled kind appends a layer " +
			"with nil weights and nil-derefs at the first token (N-12)")
	}
}

// TestEnsureAttnWide_guardsOnTheLastPipeline pins, on the source, that ensureAttnWide guards on
// the LAST of the three variants it compiles (f32, f16 KV, int8 KV): returning early when the
// first exists would leave the others nil after a partial failure while the next call reports
// success, and a kvF16/kvI8 plan would then bind a nil pipeline.
func TestEnsureAttnWide_guardsOnTheLastPipeline(t *testing.T) {
	src := srcOf(t, "internal/kernels/attention.go")
	i := strings.Index(src, "func (c *Context) ensureAttnWide()")
	if i < 0 {
		t.Fatal("ensureAttnWide not found")
	}
	head := src[i:min(i+700, len(src))]
	if strings.Contains(head, "if c.attnWidePipeline != nil {") {
		t.Error("ensureAttnWide early-returns on attnWidePipeline, the FIRST of three variants: " +
			"a failure on the f16 or int8 variant leaves it nil while the next call reports " +
			"success (N-14)")
	}
	if !strings.Contains(head, "if c.attnI8WidePipeline != nil {") {
		t.Error("ensureAttnWide does not guard on the LAST variant it assigns")
	}
}

// TestGPU_deviceBoundaryErrorsAreNotDropped pins, on the source, that device-boundary errors
// surface. DecodeRunner.ReadMambaCap is exported and must return a failed buffer map as an error
// rather than panic ("test-only" is a comment, not a compiler constraint). residentDecoder.Reset
// must not drop WriteBuffer errors: a failed re-zero would leave the previous sequence's
// recurrent state in place and the next generation would continue from it silently.
func TestGPU_deviceBoundaryErrorsAreNotDropped(t *testing.T) {
	dr := srcOf(t, "internal/kernels/decoderunner.go")
	i := strings.Index(dr, "func (r *DecodeRunner) ReadMambaCap")
	if i < 0 {
		t.Fatal("ReadMambaCap not found")
	}
	body := dr[i:min(i+2000, len(dr))]
	if strings.Contains(body, `panic("ReadMambaCap`) {
		t.Error("ReadMambaCap still panics on a failed map; it is exported, so that takes the " +
			"caller's process down (N-15)")
	}
	if !strings.Contains(dr[i:min(i+200, len(dr))], "err error)") {
		t.Error("ReadMambaCap does not return an error")
	}

	rs := srcOf(t, "residency.go")
	j := strings.Index(rs, "func (rd *residentDecoder) Reset()")
	if j < 0 {
		t.Fatal("residentDecoder.Reset not found")
	}
	reset := rs[j:min(j+1600, len(rs))]
	for ln := range strings.SplitSeq(reset, "\n") {
		s := strings.TrimSpace(ln)
		if strings.HasPrefix(s, "//") {
			continue
		}
		if strings.HasPrefix(s, "(*kernels.ContextQueue(rd.c)).WriteBuffer(") {
			t.Errorf("Reset drops a WriteBuffer error: %s\n"+
				"a failed re-zero leaves the previous sequence's recurrent state resident and "+
				"the next generation continues from it (N-15)", s)
		}
	}
	if !strings.Contains(reset, "rd.resetErr") {
		t.Error("Reset records no error; it cannot return one (the cross-backend interface " +
			"returns nothing), so it must record for Forward to surface")
	}
	// And Forward/ForwardN must actually surface it — recording without surfacing is the same
	// silent failure with an extra field.
	if strings.Count(rs, "return nil, rd.resetErr") < 2 {
		t.Error("resetErr is recorded but not surfaced by both Forward and ForwardN")
	}
}

// modelInterfaces are the narrow model interfaces this package declares; every method of each must be called, in production
// code, on a value of one of them.
var modelInterfaces = []string{"residentModel", "slotModel"}

// TestResidentModel_everyMethodIsCalled holds residentModel (and slotModel, which it embeds) to the honest list: it fails on a
// method that no production code in this package calls on a value of either interface. Such a value is a parameter typed as
// one, the build's field (bs.m, a *webgpuBuild's m), or a local assigned from that field.
func TestResidentModel_everyMethodIsCalled(t *testing.T) {
	entries, err := os.ReadDir(".")
	if err != nil {
		t.Fatal(err)
	}
	fset := token.NewFileSet()
	var files []*ast.File
	for _, e := range entries {
		n := e.Name()
		if !strings.HasSuffix(n, ".go") || strings.HasSuffix(n, "_test.go") {
			continue
		}
		af, err := parser.ParseFile(fset, n, nil, 0)
		if err != nil {
			t.Fatalf("parse %s: %v", n, err)
		}
		files = append(files, af)
	}
	declared, uncalled := uncalledModelMethods(files)
	for _, name := range modelInterfaces {
		if len(declared[name]) == 0 {
			t.Fatalf("no methods found for interface %s: this guard is watching nothing", name)
		}
	}
	if len(declared["residentModel"]) <= len(declared["slotModel"]) {
		t.Fatalf("residentModel has %d methods, slotModel %d: residentModel should embed slotModel and add its own",
			len(declared["residentModel"]), len(declared["slotModel"]))
	}
	for _, m := range uncalled {
		t.Errorf("%s is declared on a model interface but no production code calls it through one: drop it", m)
	}
	if direct := directModelCalls(files, "BuildResident"); len(direct) > 0 {
		t.Errorf("BuildResident calls %v on its *decoder.Model directly: read it through residentModel (add the method there)", direct)
	}
}

// directModelCalls lists the methods the named function calls on its parameter m.
func directModelCalls(files []*ast.File, fn string) []string {
	var out []string
	found := false
	for _, af := range files {
		for _, d := range af.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Name.Name != fn || fd.Body == nil {
				continue
			}
			found = true
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				if ce, ok := n.(*ast.CallExpr); ok {
					if se, ok := ce.Fun.(*ast.SelectorExpr); ok {
						if id, ok := se.X.(*ast.Ident); ok && id.Name == "m" {
							out = append(out, se.Sel.Name)
						}
					}
				}
				return true
			})
		}
	}
	if !found {
		return []string{"(" + fn + " not found: this guard is watching nothing)"}
	}
	return out
}

// TestResidentModel_scanGoesRed is the scan's plant: a declared method nobody calls is reported, and one called through each
// kind of value (a parameter, bs.m, a local from bs.m) is not.
func TestResidentModel_scanGoesRed(t *testing.T) {
	const src = `package webgpu
type slotModel interface { A() int }
type residentModel interface {
	slotModel
	B() int
	C() int
	D() int
	Unused() int
}
type webgpuBuild struct{ m residentModel }
func f(m slotModel) int { return m.A() }
func (bs *webgpuBuild) g() int { x := bs.m; return x.B() + bs.m.C() }
func h(m residentModel) { _ = func() int { return m.D() } }
type other struct{}
func (other) Unused() int { return 0 }
func k(o other) int { return o.Unused() }
`
	af, err := parser.ParseFile(token.NewFileSet(), "plant.go", src, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, uncalled := uncalledModelMethods([]*ast.File{af})
	if !slices.Equal(uncalled, []string{"residentModel.Unused"}) {
		t.Fatalf("plant: uncalled = %v, want [residentModel.Unused]", uncalled)
	}
	if got := directModelCalls([]*ast.File{af}, "k"); got != nil {
		t.Fatalf("plant: k calls nothing on an m, got %v", got)
	}
	if got := directModelCalls([]*ast.File{af}, "f"); !slices.Equal(got, []string{"A"}) {
		t.Fatalf("plant: f calls A on m, got %v", got)
	}
}

// uncalledModelMethods returns each model interface's method set (embedded interfaces expanded) and the methods, as
// "Interface.Method", that no call in files makes on a model-interface value.
func uncalledModelMethods(files []*ast.File) (declared map[string][]string, uncalled []string) {
	own := map[string][]string{}
	embeds := map[string][]string{}
	for _, af := range files {
		ast.Inspect(af, func(n ast.Node) bool {
			ts, ok := n.(*ast.TypeSpec)
			if !ok || !slices.Contains(modelInterfaces, ts.Name.Name) {
				return true
			}
			it, ok := ts.Type.(*ast.InterfaceType)
			if !ok {
				return true
			}
			for _, f := range it.Methods.List {
				if len(f.Names) == 0 {
					if id, ok := f.Type.(*ast.Ident); ok {
						embeds[ts.Name.Name] = append(embeds[ts.Name.Name], id.Name)
					}
					continue
				}
				for _, nm := range f.Names {
					own[ts.Name.Name] = append(own[ts.Name.Name], nm.Name)
				}
			}
			return false
		})
	}
	declared = map[string][]string{}
	for _, name := range modelInterfaces {
		declared[name] = append(declared[name], own[name]...)
		for _, e := range embeds[name] {
			declared[name] = append(declared[name], own[e]...)
		}
	}

	isModelType := func(e ast.Expr) bool {
		id, ok := e.(*ast.Ident)
		return ok && slices.Contains(modelInterfaces, id.Name)
	}
	isBuildType := func(e ast.Expr) bool {
		if st, ok := e.(*ast.StarExpr); ok {
			e = st.X
		}
		id, ok := e.(*ast.Ident)
		return ok && id.Name == "webgpuBuild"
	}
	called := map[string]bool{}
	for _, af := range files {
		for _, d := range af.Decls {
			fd, ok := d.(*ast.FuncDecl)
			if !ok || fd.Body == nil {
				continue
			}
			models, builds := map[string]bool{}, map[string]bool{}
			addParams := func(fl *ast.FieldList) {
				if fl == nil {
					return
				}
				for _, f := range fl.List {
					for _, nm := range f.Names {
						if isModelType(f.Type) {
							models[nm.Name] = true
						}
						if isBuildType(f.Type) {
							builds[nm.Name] = true
						}
					}
				}
			}
			addParams(fd.Recv)
			addParams(fd.Type.Params)
			isBuildField := func(e ast.Expr) bool {
				se, ok := e.(*ast.SelectorExpr)
				if !ok || se.Sel.Name != "m" {
					return false
				}
				id, ok := se.X.(*ast.Ident)
				return ok && builds[id.Name]
			}
			ast.Inspect(fd.Body, func(n ast.Node) bool {
				switch n := n.(type) {
				case *ast.FuncLit:
					addParams(n.Type.Params)
				case *ast.AssignStmt:
					if len(n.Lhs) == len(n.Rhs) {
						for i, r := range n.Rhs {
							if id, ok := n.Lhs[i].(*ast.Ident); ok && isBuildField(r) {
								models[id.Name] = true
							}
						}
					}
				case *ast.CallExpr:
					se, ok := n.Fun.(*ast.SelectorExpr)
					if !ok {
						return true
					}
					if id, ok := se.X.(*ast.Ident); (ok && models[id.Name]) || isBuildField(se.X) {
						called[se.Sel.Name] = true
					}
				}
				return true
			})
		}
	}
	for _, name := range modelInterfaces {
		for _, m := range own[name] {
			if !called[m] {
				uncalled = append(uncalled, name+"."+m)
			}
		}
	}
	return declared, uncalled
}
