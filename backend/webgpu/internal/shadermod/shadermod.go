//go:build gpu

// Package shadermod compiles a WGSL module without the iteration counter wgpu adds to every loop.
//
// wgpu guards each loop with a 64-bit counter, so that a shader that never ends is still defined behavior. The counter costs
// more than the body of a short hot loop. wgpu-native can leave it out (wgpuDeviceCreateShaderModuleTrusted), but the Go
// binding does not wrap that call, so this package makes it on the binding's own handles.
package shadermod

/*
#include <stddef.h>
#include <stdint.h>

// The part of webgpu.h and wgpu.h this call needs, declared here because the binding's headers are inside its own module.
typedef struct { char const *data; size_t length; } gi_string;
typedef struct gi_chained { struct gi_chained const *next; uint32_t sType; } gi_chained;
typedef struct { gi_chained chain; gi_string code; } gi_wgsl;
typedef struct { gi_chained const *next; gi_string label; } gi_module_desc;

extern void *wgpuDeviceCreateShaderModuleTrusted(void *device, gi_module_desc const *desc, uint64_t checks);

static void *gi_create(void *device, char const *label, size_t labelLen, char const *code, size_t codeLen, uint64_t checks) {
	gi_wgsl src = {{NULL, 2}, {code, codeLen}}; // 2 is WGPUSType_ShaderSourceWGSL
	gi_module_desc desc = {&src.chain, {label, labelLen}};
	return wgpuDeviceCreateShaderModuleTrusted(device, &desc, checks);
}
*/
import "C"

import (
	"reflect"
	"runtime"
	"unsafe"

	"github.com/oliverbestmann/webgpu/wgpu"
)

// keptChecks is every WGPUShaderRuntimeChecks bit but ForceLoopBounding (0x2): out-of-bounds reads and writes stay defined.
const keptChecks = 0x1 | 0x4 | 0x8 | 0x10

// WithoutLoopGuards compiles code on dev with every runtime check but the loop counter. The caller owns the module, and must
// have compiled the same code through the binding first: an error here is not reported. Only pass a shader whose loops all
// end, since one that does not hangs the device. It returns nil when the binding's types are not laid out as this package
// expects, and the caller keeps the module it has.
func WithoutLoopGuards(dev *wgpu.Device, label, code string) *wgpu.ShaderModule {
	devAt, ok1 := refOffset(reflect.TypeFor[wgpu.Device]())
	modAt, ok2 := refOffset(reflect.TypeFor[wgpu.ShaderModule]())
	if !ok1 || !ok2 || !dev.IsValid() || code == "" || label == "" {
		return nil
	}
	ref := C.gi_create(*(*unsafe.Pointer)(unsafe.Add(unsafe.Pointer(dev), devAt)),
		(*C.char)(unsafe.Pointer(unsafe.StringData(label))), C.size_t(len(label)),
		(*C.char)(unsafe.Pointer(unsafe.StringData(code))), C.size_t(len(code)), keptChecks)
	runtime.KeepAlive(dev)
	if ref == nil {
		return nil
	}
	sm := new(wgpu.ShaderModule)
	*(*unsafe.Pointer)(unsafe.Add(unsafe.Pointer(sm), modAt)) = ref
	runtime.SetFinalizer(sm, (*wgpu.ShaderModule).Release) // as the binding does for its own
	return sm
}

// refOffset is where a binding type keeps its native handle.
func refOffset(t reflect.Type) (uintptr, bool) {
	f, ok := t.FieldByName("ref")
	return f.Offset, ok && f.Type.Kind() == reflect.Pointer
}
