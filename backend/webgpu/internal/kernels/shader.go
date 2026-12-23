//go:build gpu

package kernels

import (
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/shadermod"

	"github.com/oliverbestmann/webgpu/wgpu"
)

// vendorNVIDIA is the PCI vendor id WebGPU adapters report for NVIDIA.
const vendorNVIDIA = 0x10DE

// bareLoopsFor reports whether shaders compile without wgpu's loop counters (shadermod) on an adapter: only where the whole
// test suite ran that way and every logit kept its bits. Metal's compiler reorders float sums once the counters are gone.
func bareLoopsFor(backend wgpu.BackendType, vendor uint32) bool {
	return backend == wgpu.BackendTypeVulkan && vendor == vendorNVIDIA
}

// newShader compiles one of this module's WGSL shaders, without loop counters where bareLoops says so. Each of their loops
// must end by itself (TestShaderLoops_end). The first compile is the one that reports an error in the source.
func (c *Context) newShader(desc *wgpu.ShaderModuleDescriptor) (*wgpu.ShaderModule, error) {
	sm, err := c.device.TryCreateShaderModule(desc)
	if err != nil || !c.bareLoops {
		return sm, err
	}
	if bare := shadermod.WithoutLoopGuards(c.device, desc.Label, desc.WGSLSource.Code); bare != nil {
		sm.Release()
		return bare, nil
	}
	return sm, nil
}
