//go:build cuda

package cuda

import (
	"fmt"

	gc "github.com/eitamring/gocudrv/cuda"
)

// ptxTargetMajor/Minor: every PTX file in this package targets sm_75 (Turing), JIT-compiled forward by the driver on a newer card. A card
// OLDER than that cannot load the kernels at all, and the report says so.
const ptxTargetMajor, ptxTargetMinor = 7, 5

// cudaHardwareInfo is the device facts `check --hardware` prints for the CUDA backend. It opens the device only when asked, and says so plainly when there is none.
func cudaHardwareInfo() []string {
	dev, err := CreateSystemDefaultDevice()
	if err != nil {
		return []string{"no usable device: " + err.Error()}
	}
	defer dev.ReleaseObjects()
	ctx := dev.Context()
	d := ctx.Device()
	out := []string{"device: " + dev.Name()}
	maj, e1 := d.Attribute(gc.DeviceAttributeComputeCapabilityMajor)
	min, e2 := d.Attribute(gc.DeviceAttributeComputeCapabilityMinor)
	if e1 == nil && e2 == nil {
		how := "PTX targets sm_75 and is JIT-compiled forward by the driver for this card"
		switch {
		case maj == ptxTargetMajor && min == ptxTargetMinor:
			how = "PTX targets sm_75: this card's own architecture"
		case maj < ptxTargetMajor || (maj == ptxTargetMajor && min < ptxTargetMinor):
			how = "OLDER than the sm_75 these kernels are built for: they cannot load on it"
		}
		out = append(out, fmt.Sprintf("compute capability: %d.%d (%s)", maj, min, how))
	}
	if n := dev.SMCount(); n > 0 {
		out = append(out, fmt.Sprintf("multiprocessors: %d", n))
	}
	if free, total, err := ctx.MemInfo(); err == nil {
		out = append(out, fmt.Sprintf("memory: %.1f GiB total, %.1f GiB free", float64(total)/(1<<30), float64(free)/(1<<30)))
	}
	if v, err := gc.DriverVersion(); err == nil {
		out = append(out, fmt.Sprintf("driver supports CUDA %d.%d", v/1000, (v%1000)/10))
	}
	return out
}

// computeAtLeast reports whether r's device is of compute capability major.minor or newer; false when the driver cannot say.
func (r *cudaResident) computeAtLeast(major, minor int) bool {
	d := r.dev.Context().Device()
	maj, e1 := d.Attribute(gc.DeviceAttributeComputeCapabilityMajor)
	min, e2 := d.Attribute(gc.DeviceAttributeComputeCapabilityMinor)
	return e1 == nil && e2 == nil && (maj > major || maj == major && min >= minor)
}

// tc80Module compiles gemm_w4a8_tc80's module on a device of compute capability 8.0 or newer. Its PTX targets compute_80, so an
// older device is not asked to JIT it at all; false there, and where the module does not compile.
func (r *cudaResident) tc80Module() (Library, bool) {
	if !r.computeAtLeast(8, 0) {
		return Library{}, false
	}
	m, err := r.dev.CompileLibrary(gemmTC80PTX)
	return m, err == nil
}
