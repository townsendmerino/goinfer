//go:build gpu

package kernels

import (
	"github.com/oliverbestmann/webgpu/wgpu"
	"github.com/townsendmerino/goinfer/backend/webgpu/internal/wgsl"
)

// ensureLayerNorm compiles LayerNormQuantWGSL once per Context.
func (c *Context) ensureLayerNorm() error {
	if c.layerNormQuant.pl != nil {
		return nil
	}
	_, pl, ly, err := c.mkPipeline("layerNormQuant", wgsl.LayerNormQuantWGSL)
	if err != nil {
		return err
	}
	c.layerNormQuant = layerNormPipe{pl, ly}
	return nil
}

// ensureLayerNormBias compiles LayerNormBiasQuantWGSL once per Context.
func (c *Context) ensureLayerNormBias() error {
	if c.layerNormBiasQuant.pl != nil {
		return nil
	}
	_, pl, ly, err := c.mkPipeline("layerNormBiasQuant", wgsl.LayerNormBiasQuantWGSL)
	if err != nil {
		return err
	}
	c.layerNormBiasQuant = layerNormPipe{pl, ly}
	return nil
}

// ensureGeluTanhQuant compiles GeluTanhQuantWGSL once per Context.
func (c *Context) ensureGeluTanhQuant() error {
	if c.geluTanhQuant.pl != nil {
		return nil
	}
	_, pl, ly, err := c.mkPipeline("geluTanhQuant", wgsl.GeluTanhQuantWGSL)
	if err != nil {
		return err
	}
	c.geluTanhQuant = layerNormPipe{pl, ly}
	return nil
}

// ensureGegluErfQuant compiles GegluErfQuantWGSL once per Context.
func (c *Context) ensureGegluErfQuant() error {
	if c.gegluErfQuant.pl != nil {
		return nil
	}
	_, pl, ly, err := c.mkPipeline("gegluErfQuant", wgsl.GegluErfQuantWGSL)
	if err != nil {
		return err
	}
	c.gegluErfQuant = layerNormPipe{pl, ly}
	return nil
}

// layerNormPipe is a compiled compute pipeline and its bind-group layout.
type layerNormPipe struct {
	pl *wgpu.ComputePipeline
	ly *wgpu.BindGroupLayout
}
