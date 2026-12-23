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
	// W4DotFloat stages both operands as pairs of f16 and uses dot() on f32, so a value is converted once a tile, not once a
	// use. It is exact, not approximate: f16 holds every int8, and a group is 32 products of an int8 and a value in [-8, 7],
	// so every partial sum is an integer of magnitude at most 32768, far below f32's 2^24. pack2x16float is core WGSL: the
	// form needs no shader-f16.
	W4DotFloat
)

// W4Tree is where the tiled int4 kernel keeps finished subtrees of a row's sum until their siblings are done.
type W4Tree int

const (
	W4TreeStack W4Tree = iota // an array indexed by level
	W4TreeNamed               // one variable a level and row block, behind an if chain
	// W4InOrder has no tree: it adds the groups in index order into one running sum. Its bits differ from the trees', so it is
	// not one of W4TiledForms.
	W4InOrder
)

// W4TiledForm picks one of the tiled int4 kernel's forms. With either tree the form changes speed only: they add the same
// floats in the same order, so all give the same bits. The W4InOrder forms add the same floats in another order, and all
// give each other's bits.
type W4TiledForm struct {
	Dot  W4Dot
	Tree W4Tree
	Tall bool // a thread computes an 8×4 block and a workgroup has 128 threads, not 4×4 and 256
	Pair bool // two weight groups are staged between barriers, not one; for W4InOrder, whose groups follow each other
}

func (f W4TiledForm) String() string {
	s := [...]string{"unpacked", "packed", "float"}[f.Dot] + "-" + [...]string{"stack", "named", "inorder"}[f.Tree]
	if f.Tall {
		s += "-tall"
	}
	if f.Pair {
		s += "-pair"
	}
	return s
}

// W4TiledForms is every form that gives the single-row kernel's bits.
func W4TiledForms() []W4TiledForm {
	var fs []W4TiledForm
	for _, d := range []W4Dot{W4DotUnpacked, W4DotPacked, W4DotFloat} {
		for _, t := range []W4Tree{W4TreeStack, W4TreeNamed} {
			fs = append(fs, W4TiledForm{Dot: d, Tree: t}, W4TiledForm{Dot: d, Tree: t, Tall: true})
		}
	}
	return fs
}

// W4InOrderForms is every form that gives the row-shaped in-order kernel's bits (GemmRowsW4A8InOrderShaderWGSL).
func W4InOrderForms() []W4TiledForm {
	var fs []W4TiledForm
	for _, d := range []W4Dot{W4DotUnpacked, W4DotPacked, W4DotFloat} {
		for _, pair := range []bool{false, true} {
			if pair && d == W4DotFloat { // two groups of f16 pairs exceed WebGPU's default 16 KiB of workgroup memory
				continue
			}
			for _, tall := range []bool{false, true} {
				fs = append(fs, W4TiledForm{Dot: d, Tree: W4InOrder, Tall: tall, Pair: pair})
			}
		}
	}
	return fs
}

// The tiled kernel's Word is a staged operand's four values, Vals what a thread reads them back as, and Sum4 four columns of
// a group's sum.
const (
	w4IntWords = `
alias Word = u32;
alias Vals = u32;
alias Sum4 = vec4<i32>;
fn staged(x: u32) -> Word { return x; }
fn vals(x: Word) -> Vals { return x; }
`
	w4FloatWords = `
alias Word = vec2<u32>;
alias Vals = vec4<f32>;
alias Sum4 = vec4<f32>;
fn staged(x: u32) -> Word {
    let v = vec4<f32>(unpack4xI8(x));
    return Word(pack2x16float(v.xy), pack2x16float(v.zw));
}
fn vals(x: Word) -> Vals { return vec4<f32>(unpack2x16float(x.x), unpack2x16float(x.y)); }
fn dot4(a: Vals, b: Vals) -> f32 { return dot(a, b); }
`
)

// w4Tree is the text a tree puts around the loop over a lane's groups, for a thread that owns blocks blocks of four columns:
// decl opens the loop over lanes, step closes it by adding the lane's sums f0, f1, … to the tree, and root names the results
// root0, root1, ….
type w4Tree struct{ decl, step, root string }

const w4LeafLoop = `    for (var leaf: u32 = 0u; leaf < 64u; leaf = leaf + 1u) {
        let lane = reverseBits(leaf) >> 26u;
`

func w4InOrderTree(blocks int) w4Tree {
	var d, s strings.Builder
	for r := range blocks {
		fmt.Fprintf(&d, "    var root%d: vec4<f32>;\n", r)
		fmt.Fprintf(&s, "        root%d = f%d;\n", r, r)
	}
	return w4Tree{decl: d.String() + "    {\n        let lane = 0u;\n", step: s.String() + "    }\n"}
}

func w4StackTree(blocks int) w4Tree {
	const levels = 7 // a leaf, and the sums of 2, 4, … 64 leaves
	var add, put, root strings.Builder
	for r := range blocks {
		fmt.Fprintf(&add, "            f%d = st[lvl * %du + %du] + f%d;\n", r, blocks, r, r)
		fmt.Fprintf(&put, "        st[lvl * %du + %du] = f%d;\n", blocks, r, r)
		fmt.Fprintf(&root, "    let root%d = st[%d];\n", r, (levels-1)*blocks+r)
	}
	return w4Tree{
		decl: fmt.Sprintf("    var st: array<vec4<f32>, %d>;   // [level][row block]: finished subtrees waiting for their siblings\n", levels*blocks) + w4LeafLoop,
		step: `        // This lane is a finished leaf: add it to every finished sibling subtree of its own size, smallest first.
        var cnt = leaf + 1u;
        var lvl: u32 = 0u;
        loop {
            if ((cnt & 1u) != 0u) { break; }
` + add.String() + `            lvl = lvl + 1u;
            cnt = cnt >> 1u;
        }
` + put.String() + "    }\n",
		root: root.String(),
	}
}

// w4NamedTree is the stack's tree with a variable for each slot. Bit l of a leaf's index says which child its subtree of
// 2^l leaves is: a left child waits in its level's variables, a right child adds the waiting one and moves up a level.
func w4NamedTree(blocks int) w4Tree {
	const levels = 6 // 64 leaves
	var d, s strings.Builder
	for r := range blocks {
		fmt.Fprintf(&d, "    var root%d = vec4<f32>(0.0);\n", r)
		for l := range levels {
			fmt.Fprintf(&d, "    var l%dr%d = vec4<f32>(0.0);\n", l, r)
		}
	}
	for l := range levels {
		in := strings.Repeat("    ", l+2)
		fmt.Fprintf(&s, "%sif ((leaf & %du) == 0u) {\n", in, 1<<l)
		for r := range blocks {
			fmt.Fprintf(&s, "%s    l%dr%d = f%d;\n", in, l, r, r)
		}
		fmt.Fprintf(&s, "%s} else {\n", in)
		for r := range blocks {
			fmt.Fprintf(&s, "%s    f%d = l%dr%d + f%d;\n", in, r, l, r, r)
		}
	}
	in := strings.Repeat("    ", levels+2)
	for r := range blocks {
		fmt.Fprintf(&s, "%sroot%d = f%d;\n", in, r, r)
	}
	for l := levels - 1; l >= 0; l-- {
		s.WriteString(strings.Repeat("    ", l+2) + "}\n")
	}
	return w4Tree{decl: d.String() + w4LeafLoop, step: s.String() + "    }\n"}
}

// MatmulTiledW4A8 is the tiled int4 kernel in form f: MatmulRB64W8A8KernelWGSL's shape for int4 weights. A workgroup
// computes a 64×64 output tile, each thread a strided block of it, with both operands staged into workgroup memory once per
// 32-wide weight group. A group's integer sum is exact and is scaled by that group's f16 scale as the group ends.
//
// Outside W4InOrder the groups are visited in the order that reproduces GemvW4A8ShaderWGSL's float sum. That kernel gives
// lane t the groups t, t+64, …, summed in turn, then adds the 64 lanes pairwise: lanes 32 apart first, then 16, down to 1.
// Here the lanes are taken in bit-reversed order, which is that tree's leaves from left to right, and each finished subtree
// is added to its sibling. Every output is then the single-row kernel's own additions in its own pairing, so a row's output
// equals GemvW4A8ShaderWGSL's bit for bit.
func MatmulTiledW4A8(f W4TiledForm) string {
	blocks, threads, groups, stride := 4, 256, 1, 64
	if f.Tall {
		blocks, threads = 8, 128
	}
	if f.Pair {
		groups = 2
	}
	words := Dot4UnpackedWGSL + w4IntWords
	switch f.Dot {
	case W4DotPacked:
		words = Dot4PackedWGSL + w4IntWords
	case W4DotFloat:
		words = w4FloatWords
	}
	var tree w4Tree
	switch f.Tree {
	case W4TreeStack:
		tree = w4StackTree(blocks)
	case W4TreeNamed:
		tree = w4NamedTree(blocks)
	case W4InOrder:
		tree, stride = w4InOrderTree(blocks), 1
	}

	var sums, read, dots, scale, store strings.Builder
	for r := range blocks {
		fmt.Fprintf(&sums, "        var f%d = vec4<f32>(0.0);\n", r)
		fmt.Fprintf(&read, "                var i%d = Sum4();\n", r)
		fmt.Fprintf(&dots, "                    let a%[1]d = vals(As[ab + %[2]du]);\n                    i%[1]d = i%[1]d + Sum4(dot4(a%[1]d, b0), dot4(a%[1]d, b1), dot4(a%[1]d, b2), dot4(a%[1]d, b3));\n", r, r*64/blocks)
		fmt.Fprintf(&scale, "                f%[1]d = f%[1]d + vec4<f32>(i%[1]d) * s4;\n", r)
		fmt.Fprintf(&store, "    store4(root%d, rowBase + lid.y + %du, colBase + lid.x);\n", r, r*64/blocks)
	}
	var b strings.Builder
	b.WriteString(w4TiledHead)
	b.WriteString(words)
	fmt.Fprintf(&b, `
const THREADS: u32 = %du;
const GROUPS: u32 = %du;   // weight groups staged between barriers
const STRIDE: u32 = %du;   // from one of a lane's groups to its next
const AW: u32 = BK * GROUPS;   // staged words of an activation row
const NW: u32 = 4u * GROUPS;   // staged nibble words of a weight row
var<workgroup> As: array<Word, LD * AW>;       // As[w*LD + r]
var<workgroup> Bs: array<Word, LD * AW>;       // Bs[w*LD + c], the nibbles unpacked
var<workgroup> Ss: array<f32, BN * GROUPS>;    // Ss[v*BN + c]: group v's scale for each of the tile's columns
`, threads, groups, stride)
	b.WriteString(w4TiledFuncs)
	fmt.Fprintf(&b, "@compute @workgroup_size(16, %d)\n", threads/16)
	b.WriteString(w4TiledStart)
	b.WriteString(tree.decl + sums.String() + w4TiledStage)
	b.WriteString("            for (var v: u32 = 0u; v < GROUPS; v = v + 1u) {\n" + read.String() + w4TiledCols + dots.String())
	b.WriteString("                }\n" + w4TiledScale + scale.String() + "            }\n            workgroupBarrier();\n        }\n")
	b.WriteString(tree.step + tree.root + store.String() + "}\n")
	return b.String()
}

const (
	w4TiledHead = `
struct Dims { m: u32, kp: u32, n: u32, _pad: u32 };

@group(0) @binding(0) var<storage, read>       aq:      array<u32>;  // [M, kp/4] packed int8
@group(0) @binding(1) var<storage, read>       bq:      array<u32>;  // [N, kp/8] packed nibbles
@group(0) @binding(2) var<storage, read>       aScales: array<f32>;  // [M]
@group(0) @binding(3) var<storage, read>       bScales: array<u32>;  // [N, kp/32] f16 group scales, 2/u32
@group(0) @binding(4) var<storage, read_write> dst:     array<f32>;  // [M, N]
@group(0) @binding(5) var<uniform>             dims:    Dims;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 8u;    // packed int8 words per weight group
const LD: u32 = 65u;   // padded row stride of the word-major shared tiles
`
	w4TiledFuncs = `
// nib4 turns four nibbles (value + 8, in the low 16 bits) into four little-endian int8 bytes.
fn nib4(x16: u32) -> u32 {
    var x = (x16 | (x16 << 8u)) & 0x00FF00FFu;
    x = (x | (x << 4u)) & 0x0F0F0F0Fu;
    let y = x ^ 0x08080808u;
    return y | (((y >> 3u) & 0x01010101u) * 0xF0u);
}

fn store4(acc: vec4<f32>, row: u32, col0: u32) {
    if (row >= dims.m) { return; }
    let base = row * dims.n;
    let sa = aScales[row];
    if (col0        < dims.n) { dst[base + col0]        = acc.x * sa; }
    if (col0 + 16u  < dims.n) { dst[base + col0 + 16u]  = acc.y * sa; }
    if (col0 + 32u  < dims.n) { dst[base + col0 + 32u]  = acc.z * sa; }
    if (col0 + 48u  < dims.n) { dst[base + col0 + 48u]  = acc.w * sa; }
}

`
	w4TiledStart = `fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let kw = dims.kp / 4u;    // packed int8 words in an activation row
    let nwr = dims.kp / 8u;   // nibble words in a weight row
    let ng = dims.kp / 32u;   // groups in a weight row
    let rowBase = wid.y * BM;
    let colBase = wid.x * BN;
    let t = lid.y * 16u + lid.x;
`
	// A group past the row's last is staged as zeros with a zero scale, so it adds nothing.
	w4TiledStage = `        for (var g: u32 = lane; g < ng; g = g + STRIDE * GROUPS) {
            for (var q: u32 = t; q < BM * AW; q = q + THREADS) {
                let r = q / AW;
                let w = q % AW;
                var aw: u32 = 0u;
                let ar = rowBase + r;
                if (ar < dims.m && g * BK + w < kw) { aw = aq[ar * kw + g * BK + w]; }
                As[w * LD + r] = staged(aw);
            }
            for (var q: u32 = t; q < BN * NW; q = q + THREADS) {
                let c = q / NW;
                let nw = q % NW;
                var lo: u32 = 0u;
                var hi: u32 = 0u;
                let bc = colBase + c;
                if (bc < dims.n && g * 4u + nw < nwr) {
                    let ww = bq[bc * nwr + g * 4u + nw];
                    lo = nib4(ww & 0xFFFFu);
                    hi = nib4(ww >> 16u);
                }
                Bs[(2u * nw) * LD + c] = staged(lo);
                Bs[(2u * nw + 1u) * LD + c] = staged(hi);
            }
            if (t < BN * GROUPS) {
                let bc = colBase + t % BN;
                let gs = g + t / BN;
                var sc: f32 = 0.0;
                if (bc < dims.n && gs < ng) {
                    let si = bc * ng + gs;
                    let pair = unpack2x16float(bScales[si >> 1u]);
                    sc = select(pair.x, pair.y, (si & 1u) == 1u);
                }
                Ss[t] = sc;
            }
            workgroupBarrier();
`
	w4TiledCols = `                for (var w: u32 = v * BK; w < v * BK + BK; w = w + 1u) {
                    let ab = w * LD + lid.y;
                    let bb = w * LD + lid.x;
                    let b0 = vals(Bs[bb]);
                    let b1 = vals(Bs[bb + 16u]);
                    let b2 = vals(Bs[bb + 32u]);
                    let b3 = vals(Bs[bb + 48u]);
`
	w4TiledScale = `                let sb = v * BN + lid.x;
                let s4 = vec4<f32>(Ss[sb], Ss[sb + 16u], Ss[sb + 32u], Ss[sb + 48u]);
`
)
