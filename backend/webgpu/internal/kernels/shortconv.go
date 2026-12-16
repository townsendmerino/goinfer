//go:build gpu

package kernels

import (
	"fmt"

	"github.com/oliverbestmann/webgpu/wgpu"
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/wgsl"
)

// shortConvPipes holds the Context's resident LFM2/LFM3 gated short-convolution pipeline.
type shortConvPipes struct {
	shortConvShader   *wgpu.ShaderModule
	shortConvPipeline *wgpu.ComputePipeline
	shortConvLayout   *wgpu.BindGroupLayout
}

func (c *Context) ensureShortConv() error {
	if c.shortConvPipeline != nil {
		return nil
	}
	sh, err := c.device.TryCreateShaderModule(&wgpu.ShaderModuleDescriptor{
		Label: "shortConvStep", WGSLSource: &wgpu.ShaderSourceWGSL{Code: wgsl.ShortConvStepShaderWGSL},
	})
	if err != nil {
		return fmt.Errorf("gpu: compile shortConvStep: %w", err)
	}
	pl, err := c.device.TryCreateComputePipeline(&wgpu.ComputePipelineDescriptor{
		Label: "shortConvStep", Compute: wgpu.ProgrammableStageDescriptor{Module: sh, EntryPoint: "main"},
	})
	if err != nil {
		sh.Release()
		return fmt.Errorf("gpu: pipeline shortConvStep: %w", err)
	}
	c.track(sh.Release, pl.Release)
	c.shortConvShader, c.shortConvPipeline, c.shortConvLayout = sh, pl, c.bgl(pl)
	return nil
}
