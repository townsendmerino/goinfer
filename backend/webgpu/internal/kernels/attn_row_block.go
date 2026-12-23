//go:build gpu

package kernels

import (
	"cmp"

	"github.com/townsendmerino/goinfer/backend/webgpu/internal/wgsl"

	"github.com/oliverbestmann/webgpu/wgpu"
)

// attnRowBlock is a Context's block attention for batched int4 prefill: whether it is on, and its pipelines, by head width and
// rows a block. pinRows, when not 0, is the block size of every pass, for the tests that compare the sizes.
type attnRowBlock struct {
	on      bool
	pinRows int
	pipes   map[[2]int]tiledPipes
}

// attnRowBlockFor reports whether an adapter's int4 prefill attends a block of rows at a time (wgsl.AttnRowBlockShaderWGSL). The
// block kernel rounds differently from the per-row one, so it is on only where it passed its fidelity gate against the float32
// model (docs/measurements/webgpu-prefill-attention-block-2026-12).
func attnRowBlockFor(backend wgpu.BackendType, vendor uint32) bool {
	return backend == wgpu.BackendTypeMetal || backend == wgpu.BackendTypeVulkan && vendor == vendorNVIDIA
}

// takesAttnRowBlock reports whether a batched pass's full-attention layer of this geometry runs the block kernel. The answer
// never depends on how many rows the pass has, so a prompt's K/V does not depend on how it was cut. It is for the passes that
// already give their rows other low bits than decode's, the in-order int4 ones: no other pass promises less than decode's own.
func (c *Context) takesAttnRowBlock(int4 bool, hd int, kvF16 bool) bool {
	return c.attnRowBlock.on && int4 && c.w4InOrder && !kvF16 && wgsl.AttnRowBlockTakes(hd)
}

// attnRowBlockPipe is the block kernel for a head width and a pass of M rows, compiled once, and the rows of its blocks.
func (c *Context) attnRowBlockPipe(hd, M int) (tiledPipes, int, error) {
	rows := cmp.Or(c.attnRowBlock.pinRows, wgsl.AttnRowBlockForm(M))
	key := [2]int{hd, rows}
	if p, ok := c.attnRowBlock.pipes[key]; ok {
		return p, rows, nil
	}
	sh, pl, layout, err := c.mkPipeline("attn-row-block", wgsl.AttnRowBlockShaderWGSL(hd, rows))
	if err != nil {
		return tiledPipes{}, 0, err
	}
	if c.attnRowBlock.pipes == nil {
		c.attnRowBlock.pipes = map[[2]int]tiledPipes{}
	}
	p := tiledPipes{sh: sh, Pl: pl, Layout: layout}
	c.attnRowBlock.pipes[key] = p
	return p, rows, nil
}

// attnFull encodes one full-attention layer of the pass, every row in one dispatch: the block kernel where the pass takes it,
// else attnBatchedKernel's per-row one. The two bind alike.
func (pa *prefillPass) attnFull(l prefillLayer, q, ctxv *wgpu.Buffer, basePos int, scale float32) {
	c, M := pa.c, pa.M
	pl, ly := c.attnBatchedKernel(l.lhd, l.lkvDim, pa.m.KVF16)
	groups := M
	if !pa.pp.RowAttn && c.takesAttnRowBlock(pa.pp.Int4(), l.lhd, pa.m.KVF16) {
		p, rows, err := c.attnRowBlockPipe(l.lhd, M)
		if err != nil {
			pa.buildErr = err
			return
		}
		pl, ly, groups = p.Pl, p.Layout, (M+rows-1)/rows
	}
	up := pa.uni([]uint32{uint32(pa.nH), uint32(l.lnKV), uint32(l.lhd), uint32(basePos), uint32(pa.nH / l.lnKV), F32bits(scale), uint32(M), 0})
	pa.disp(pl, pa.bind(ly, q, l.kCache, l.vCache, ctxv, up), uint32(pa.nH), uint32(groups))
}
