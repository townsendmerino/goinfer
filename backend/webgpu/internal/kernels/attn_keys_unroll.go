//go:build gpu

package kernels

import (
	"fmt"
	"regexp"
	"strings"

	"github.com/oliverbestmann/webgpu/wgpu"
)

// The widths attnKeysUnrolled unrolls to: vec4 pairs a step of the score loop, and keys a step of the V-sum. A head of 64
// dimensions is exactly one score step, so a wider step would leave it in the remainder loop.
const (
	attnKeysScoreUnroll = 16
	attnKeysVSumUnroll  = 32
)

var (
	attnKeysScoreLoop = regexp.MustCompile(`(?m)^ *for \(var i: u32 = 0u; i < hd4; i = i \+ 1u\) \{\n((?:.*\n){6}?) *\}\n`)
	attnKeysVSumLoop  = regexp.MustCompile(`(?m)^ *for \(var s: u32 = tileStart; s < tileEnd; s = s \+ 1u\) \{\n *a = a \+ sc\[s - tileStart\] \* vals\[s \* kvDim \+ kvbase \+ ([td])\];\n *\}\n`)
)

// attnKeysUnrolled unrolls the two inner loops of a key-split attention shader: the q·k dot over a head's vec4s and the
// V-sum over a tile's keys. wgpu adds an iteration counter and its test to every WGSL loop, and in loops this short that
// is most of their time. Each unrolled loop adds the same terms in the same order, so the result is the plain loop's, and
// a remainder loop takes what does not fill a step. It refuses a source without exactly one of each loop.
//
// The WGSL sources keep the plain loops, because the wide and rows forms are derived from their text. Unroll last, on
// what is about to be compiled.
func attnKeysUnrolled(label, src string) (string, error) {
	score, vsum := attnKeysScoreLoop.FindAllStringSubmatch(src, -1), attnKeysVSumLoop.FindAllStringSubmatch(src, -1)
	if len(score) != 1 || len(vsum) != 1 {
		return "", fmt.Errorf("gpu: %s: found %d score loops and %d V-sum loops to unroll, not one of each", label, len(score), len(vsum))
	}
	var b strings.Builder
	fmt.Fprintf(&b, "            var i: u32 = 0u;\n            for (; i + %du <= hd4; i = i + %[1]du) {\n", attnKeysScoreUnroll)
	for j := range attnKeysScoreUnroll {
		fmt.Fprintf(&b, "                let qu%d = q4[qb4 + i + %[1]du]; let ku%[1]d = k4[kb + i + %[1]du];\n", j)
	}
	for j := range attnKeysScoreUnroll {
		b.WriteString("               ")
		for _, x := range "xyzw" {
			fmt.Fprintf(&b, " dot = dot + qu%d.%c * ku%[1]d.%[2]c;", j, x)
		}
		b.WriteString("\n")
	}
	fmt.Fprintf(&b, "            }\n            for (; i < hd4; i = i + 1u) {\n%s            }\n", score[0][1])
	src = strings.Replace(src, score[0][0], b.String(), 1)

	b.Reset()
	dim := vsum[0][1]
	fmt.Fprintf(&b, "            var s: u32 = tileStart;\n            for (; s + %du <= tileEnd; s = s + %[1]du) {\n", attnKeysVSumUnroll)
	for j := range attnKeysVSumUnroll {
		fmt.Fprintf(&b, "                let v%d = vals[(s + %[1]du) * kvDim + kvbase + %s];\n", j, dim)
	}
	for j := range attnKeysVSumUnroll {
		fmt.Fprintf(&b, "                a = a + sc[s - tileStart + %du] * v%[1]d;\n", j)
	}
	fmt.Fprintf(&b, "            }\n            for (; s < tileEnd; s = s + 1u) { a = a + sc[s - tileStart] * vals[s * kvDim + kvbase + %s]; }\n", dim)
	return strings.Replace(src, vsum[0][0], b.String(), 1), nil
}

// mkAttnKeysPipeline is mkPipeline for a key-split attention shader, unrolled.
func (c *Context) mkAttnKeysPipeline(label, src string) (*wgpu.ShaderModule, *wgpu.ComputePipeline, *wgpu.BindGroupLayout, error) {
	src, err := attnKeysUnrolled(label, src)
	if err != nil {
		return nil, nil, nil, err
	}
	return c.mkPipeline(label, src)
}
