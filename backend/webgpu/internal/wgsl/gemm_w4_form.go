package wgsl

import (
	"fmt"
	"strings"
)

// W4Dot is how the tiled int4 kernel computes a weight group's integer dot products.
type W4Dot int

const (
	W4DotUnpacked W4Dot = iota // four sign-extended lanes in integer ALU ops
	W4DotPacked                // the dot4I8Packed builtin
	// W4DotFloat unpacks to f32 and uses dot(). It is exact, not approximate: a group is 32 products of an int8 and a
	// value in [-8, 7], so every partial sum is an integer of magnitude at most 32768, far below f32's 2^24.
	W4DotFloat
)

// W4Tree is where the tiled int4 kernel keeps finished subtrees of a row's sum until their siblings are done.
type W4Tree int

const (
	W4TreeStack W4Tree = iota // an array indexed by level
	W4TreeNamed               // one variable a level and row block, behind an if chain
)

// W4TiledForm picks one of the tiled int4 kernel's forms. The form changes speed only: every form adds the same floats
// in the same order, so all give the same bits.
type W4TiledForm struct {
	Dot  W4Dot
	Tree W4Tree
}

func (f W4TiledForm) String() string {
	return [...]string{"unpacked", "packed", "float"}[f.Dot] + "-" + [...]string{"stack", "named"}[f.Tree]
}

// W4TiledForms is every form.
func W4TiledForms() []W4TiledForm {
	var fs []W4TiledForm
	for _, d := range []W4Dot{W4DotUnpacked, W4DotPacked, W4DotFloat} {
		for _, t := range []W4Tree{W4TreeStack, W4TreeNamed} {
			fs = append(fs, W4TiledForm{Dot: d, Tree: t})
		}
	}
	return fs
}

const w4DotFloatWGSL = `
fn dot4(a: u32, b: u32) -> f32 {
    return dot(vec4<f32>(unpack4xI8(a)), vec4<f32>(unpack4xI8(b)));
}
`

const (
	w4StackDecl = `    var st: array<vec4<f32>, 28>;   // [7 levels][4 row blocks]: finished subtrees waiting for their siblings
`
	w4StackStep = `        // This lane is a finished leaf: add it to every finished sibling subtree of its own size, smallest first.
        var cnt = leaf + 1u;
        var lvl: u32 = 0u;
        loop {
            if ((cnt & 1u) != 0u) { break; }
            f0 = st[lvl * 4u] + f0;
            f1 = st[lvl * 4u + 1u] + f1;
            f2 = st[lvl * 4u + 2u] + f2;
            f3 = st[lvl * 4u + 3u] + f3;
            lvl = lvl + 1u;
            cnt = cnt >> 1u;
        }
        st[lvl * 4u] = f0;
        st[lvl * 4u + 1u] = f1;
        st[lvl * 4u + 2u] = f2;
        st[lvl * 4u + 3u] = f3;
`
	w4StackRoot = `    let root0 = st[24];
    let root1 = st[25];
    let root2 = st[26];
    let root3 = st[27];
`
)

// w4NamedTree is the stack's tree with a variable for each slot. Bit l of a leaf's index says which child its subtree of
// 2^l leaves is: a left child waits in its level's variables, a right child adds the waiting one and moves up a level.
func w4NamedTree() (decl, step string) {
	const levels = 6 // 64 leaves
	var d, s strings.Builder
	for r := range 4 {
		fmt.Fprintf(&d, "    var root%d = vec4<f32>(0.0);\n", r)
		for l := range levels {
			fmt.Fprintf(&d, "    var l%dr%d = vec4<f32>(0.0);\n", l, r)
		}
	}
	for l := range levels {
		in := strings.Repeat("    ", l+2)
		fmt.Fprintf(&s, "%sif ((leaf & %du) == 0u) {\n", in, 1<<l)
		for r := range 4 {
			fmt.Fprintf(&s, "%s    l%dr%d = f%d;\n", in, l, r, r)
		}
		fmt.Fprintf(&s, "%s} else {\n", in)
		for r := range 4 {
			fmt.Fprintf(&s, "%s    f%d = l%dr%d + f%d;\n", in, r, l, r, r)
		}
	}
	in := strings.Repeat("    ", levels+2)
	for r := range 4 {
		fmt.Fprintf(&s, "%sroot%d = f%d;\n", in, r, r)
	}
	for l := levels - 1; l >= 0; l-- {
		s.WriteString(strings.Repeat("    ", l+2) + "}\n")
	}
	return d.String(), s.String()
}

// MatmulTiledW4A8 is the tiled int4 kernel in form f.
func MatmulTiledW4A8(f W4TiledForm) string {
	dot := Dot4UnpackedWGSL + "alias Sum4 = vec4<i32>;\n"
	switch f.Dot {
	case W4DotPacked:
		dot = Dot4PackedWGSL + "alias Sum4 = vec4<i32>;\n"
	case W4DotFloat:
		dot = w4DotFloatWGSL + "alias Sum4 = vec4<f32>;\n"
	}
	decl, step, root := w4StackDecl, w4StackStep, w4StackRoot
	if f.Tree == W4TreeNamed {
		decl, step = w4NamedTree()
		root = ""
	}
	return fmt.Sprintf(matmulTiledW4A8KernelWGSL, dot, decl, step, root)
}
