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
	// W4DotHalf is W4DotFloat with both operands staged as pairs of f16, so a value is converted once a tile, not once a use.
	// f16 holds every int8. pack2x16float is core WGSL: the form needs no shader-f16.
	W4DotHalf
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
}

func (f W4TiledForm) String() string {
	return [...]string{"unpacked", "packed", "float", "half"}[f.Dot] + "-" + [...]string{"stack", "named", "inorder"}[f.Tree]
}

func w4Forms(trees ...W4Tree) []W4TiledForm {
	var fs []W4TiledForm
	for _, d := range []W4Dot{W4DotUnpacked, W4DotPacked, W4DotFloat, W4DotHalf} {
		for _, t := range trees {
			fs = append(fs, W4TiledForm{Dot: d, Tree: t})
		}
	}
	return fs
}

// W4TiledForms is every form that gives the single-row kernel's bits.
func W4TiledForms() []W4TiledForm { return w4Forms(W4TreeStack, W4TreeNamed) }

// W4InOrderForms is every form that gives the row-shaped in-order kernel's bits (GemmRowsW4A8InOrderShaderWGSL).
func W4InOrderForms() []W4TiledForm { return w4Forms(W4InOrder) }

// The tiled kernel's Word is a staged operand's four values, Vals what a thread reads them back as, and Sum4 four columns of
// a group's sum.
const (
	w4PackedWords = `
alias Word = u32;
alias Vals = u32;
fn staged(x: u32) -> Word { return x; }
fn vals(x: Word) -> Vals { return x; }
`
	w4IntWords   = w4PackedWords + "alias Sum4 = vec4<i32>;\n"
	w4FloatWords = w4PackedWords + `alias Sum4 = vec4<f32>;
fn dot4(a: Vals, b: Vals) -> f32 { return dot(vec4<f32>(unpack4xI8(a)), vec4<f32>(unpack4xI8(b))); }
`
	w4HalfWords = `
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
// A thread's block is 4×4. In index order, where a thread holds one partial sum an output and not a tree of them, there is
// room for more: W4DotHalf takes an 8×4 block and half the threads, and the integer dots stage two groups between barriers.
// Two groups of f16 pairs would exceed the 16 KiB of workgroup memory every WebGPU adapter has. The integer dots keep 256
// threads because an RTX 2070 SUPER falls to a quarter of its speed for seconds at a time when it runs the 128-thread shape
// without a pause (docs/measurements/webgpu-prefill-staging-2026-12).
//
// Outside W4InOrder the groups are visited in the order that reproduces GemvW4A8ShaderWGSL's float sum. That kernel gives
// lane t the groups t, t+64, …, summed in turn, then adds the 64 lanes pairwise: lanes 32 apart first, then 16, down to 1.
// Here the lanes are taken in bit-reversed order, which is that tree's leaves from left to right, and each finished subtree
// is added to its sibling. Every output is then the single-row kernel's own additions in its own pairing, so a row's output
// equals GemvW4A8ShaderWGSL's bit for bit.
func MatmulTiledW4A8(f W4TiledForm) string {
	blocks, threads, groups, stride := 4, 256, 1, 64
	if f.Tree == W4InOrder {
		stride = 1
		if f.Dot == W4DotHalf {
			blocks, threads = 8, 128
		} else {
			groups = 2
		}
	}
	words := Dot4UnpackedWGSL + w4IntWords
	switch f.Dot {
	case W4DotPacked:
		words = Dot4PackedWGSL + w4IntWords
	case W4DotFloat:
		words = w4FloatWords
	case W4DotHalf:
		words = w4HalfWords
	}
	var tree w4Tree
	switch f.Tree {
	case W4TreeStack:
		tree = w4StackTree(blocks)
	case W4TreeNamed:
		tree = w4NamedTree(blocks)
	case W4InOrder:
		tree = w4InOrderTree(blocks)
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
const AV: u32 = 2u * GROUPS;   // staged vec4s of an activation row; a weight row has one a group
var<workgroup> As: array<Word, LD * BK * GROUPS>;   // As[w*LD + r]
var<workgroup> Bs: array<Word, LD * BK * GROUPS>;   // Bs[w*LD + c], the nibbles unpacked
var<workgroup> Ss: array<f32, BN * GROUPS>;          // Ss[v*BN + c]: group v's scale for each of the tile's columns
`, threads, groups, stride)
	b.WriteString(w4TiledFuncs)
	fmt.Fprintf(&b, "@compute @workgroup_size(16, %d)\n", threads/16)
	b.WriteString(w4TiledStart)
	b.WriteString(tree.decl + sums.String() + w4TiledStage)
	open := "            {\n                const v = 0u;\n" // not a loop of one: Metal's compiler keeps it
	if groups > 1 {
		open = "            for (var v: u32 = 0u; v < GROUPS; v = v + 1u) {\n"
	}
	b.WriteString(open + read.String() + w4TiledCols + dots.String() + "                }\n" + w4TiledScale + scale.String() + "            }\n")
	b.WriteString("            workgroupBarrier();\n        }\n")
	b.WriteString(tree.step + tree.root + store.String() + "}\n")
	return b.String()
}

const (
	w4TiledHead = `
struct Dims { m: u32, kp: u32, n: u32, _pad: u32 };

@group(0) @binding(0) var<storage, read>       aq:      array<vec4<u32>>;  // [M, kp/16] packed int8
@group(0) @binding(1) var<storage, read>       bq:      array<vec4<u32>>;  // [N, kp/32] packed nibbles, a vec4 a group
@group(0) @binding(2) var<storage, read>       aScales: array<f32>;        // [M]
@group(0) @binding(3) var<storage, read>       bScales: array<u32>;        // [N, kp/32] f16 group scales, 2/u32
@group(0) @binding(4) var<storage, read_write> dst:     array<f32>;        // [M, N]
@group(0) @binding(5) var<uniform>             dims:    Dims;

const BM: u32 = 64u;
const BN: u32 = 64u;
const BK: u32 = 8u;    // packed int8 words per weight group
const LD: u32 = 65u;   // padded row stride of the word-major shared tiles
`
	w4TiledFuncs = `
// nib4 turns four nibbles (value + 8, in the low 16 bits of an element) into four little-endian int8 bytes.
fn nib4(x16: vec4<u32>) -> vec4<u32> {
    var x = (x16 | (x16 << vec4<u32>(8u))) & vec4<u32>(0x00FF00FFu);
    x = (x | (x << vec4<u32>(4u))) & vec4<u32>(0x0F0F0F0Fu);
    let y = x ^ vec4<u32>(0x08080808u);
    return y | (((y >> vec4<u32>(3u)) & vec4<u32>(0x01010101u)) * 0xF0u);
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
    let ng = dims.kp / 32u;   // groups in a weight row
    let rowBase = wid.y * BM;
    let colBase = wid.x * BN;
    let t = lid.y * 16u + lid.x;
`
	// A group past the row's last is staged as zeros with a zero scale, so it adds nothing.
	w4TiledStage = `        for (var g: u32 = lane; g < ng; g = g + STRIDE * GROUPS) {
            for (var k: u32 = 0u; k < (BM * AV + THREADS - 1u) / THREADS; k = k + 1u) {
                let q = t + k * THREADS;
                if (q < BM * AV) {
                    let r = q / AV;
                    let v = q % AV;
                    let ar = rowBase + r;
                    var aw = vec4<u32>(0u);
                    if (ar < dims.m && g + v / 2u < ng) { aw = aq[(ar * ng + g) * 2u + v]; }
                    As[(v * 4u) * LD + r] = staged(aw.x);
                    As[(v * 4u + 1u) * LD + r] = staged(aw.y);
                    As[(v * 4u + 2u) * LD + r] = staged(aw.z);
                    As[(v * 4u + 3u) * LD + r] = staged(aw.w);
                }
            }
            if (t < BN * GROUPS) {
                let c = t % BN;
                let v = t / BN;
                let bc = colBase + c;
                let gs = g + v;
                var ww = vec4<u32>(0x88888888u);   // nibbles of value 0
                var sc: f32 = 0.0;
                if (bc < dims.n && gs < ng) {
                    let si = bc * ng + gs;
                    ww = bq[si];
                    let pair = unpack2x16float(bScales[si >> 1u]);
                    sc = select(pair.x, pair.y, (si & 1u) == 1u);
                }
                let lo = nib4(ww & vec4<u32>(0xFFFFu));
                let hi = nib4(ww >> vec4<u32>(16u));
                let w0 = v * BK;
                Bs[w0 * LD + c] = staged(lo.x);
                Bs[(w0 + 1u) * LD + c] = staged(hi.x);
                Bs[(w0 + 2u) * LD + c] = staged(lo.y);
                Bs[(w0 + 3u) * LD + c] = staged(hi.y);
                Bs[(w0 + 4u) * LD + c] = staged(lo.z);
                Bs[(w0 + 5u) * LD + c] = staged(hi.z);
                Bs[(w0 + 6u) * LD + c] = staged(lo.w);
                Bs[(w0 + 7u) * LD + c] = staged(hi.w);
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
