//go:build linux

// Command nvrtc-compile compiles a .cu file to PTX via libnvrtc.so using purego
// (no host compiler, no cgo, no Python).
//
// Usage:
//
//	nvrtc-compile <src.cu> <out.ptx> <arch> [include-dir] [-DNAME ...]
//
// The NVRTC shared object is taken from $NVRTC_SO, else libnvrtc.so.12.
package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/ebitengine/purego"
)

func cstr(s string) []byte {
	b := make([]byte, len(s)+1)
	copy(b, s)
	return b
}

func main() {
	if len(os.Args) < 4 {
		fmt.Fprintln(os.Stderr, "usage: nvrtc-compile <src.cu> <out.ptx> <arch> [include-dir] [-DNAME ...]")
		os.Exit(2)
	}
	srcPath, outPath, arch := os.Args[1], os.Args[2], os.Args[3]
	srcBytes, err := os.ReadFile(srcPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "nvrtc-compile: read %s: %v\n", srcPath, err)
		os.Exit(1)
	}
	srcBuf := make([]byte, len(srcBytes)+1)
	copy(srcBuf, srcBytes)

	soPath := os.Getenv("NVRTC_SO")
	if soPath == "" {
		soPath = "libnvrtc.so.12"
	}
	lib, err := purego.Dlopen(soPath, purego.RTLD_NOW|purego.RTLD_LOCAL)
	if err != nil {
		fmt.Fprintf(os.Stderr, "nvrtc-compile: dlopen %s: %v\n", soPath, err)
		os.Exit(1)
	}

	var (
		nvrtcGetErrorString  func(int32) string
		nvrtcCreateProgram   func(*uintptr, *byte, *byte, int32, uintptr, uintptr) int32
		nvrtcCompileProgram  func(uintptr, int32, **byte) int32
		nvrtcGetProgramLogSz func(uintptr, *uintptr) int32
		nvrtcGetProgramLog   func(uintptr, *byte) int32
		nvrtcGetPTXSize      func(uintptr, *uintptr) int32
		nvrtcGetPTX          func(uintptr, *byte) int32
		nvrtcDestroyProgram  func(*uintptr) int32
	)
	purego.RegisterLibFunc(&nvrtcGetErrorString, lib, "nvrtcGetErrorString")
	purego.RegisterLibFunc(&nvrtcCreateProgram, lib, "nvrtcCreateProgram")
	purego.RegisterLibFunc(&nvrtcCompileProgram, lib, "nvrtcCompileProgram")
	purego.RegisterLibFunc(&nvrtcGetProgramLogSz, lib, "nvrtcGetProgramLogSize")
	purego.RegisterLibFunc(&nvrtcGetProgramLog, lib, "nvrtcGetProgramLog")
	purego.RegisterLibFunc(&nvrtcGetPTXSize, lib, "nvrtcGetPTXSize")
	purego.RegisterLibFunc(&nvrtcGetPTX, lib, "nvrtcGetPTX")
	purego.RegisterLibFunc(&nvrtcDestroyProgram, lib, "nvrtcDestroyProgram")

	fail := func(rc int32, where string) {
		fmt.Fprintf(os.Stderr, "NVRTC %s failed: %s\n", where, nvrtcGetErrorString(rc))
		os.Exit(1)
	}

	nameBuf := cstr(srcPath)
	var prog uintptr
	if rc := nvrtcCreateProgram(&prog, &srcBuf[0], &nameBuf[0], 0, 0, 0); rc != 0 {
		fail(rc, "create")
	}
	defer nvrtcDestroyProgram(&prog)

	absSrc, err := filepath.Abs(srcPath)
	if err != nil {
		absSrc = srcPath
	}
	optStrings := []string{
		"--gpu-architecture=" + arch,
		"-default-device",
		"--include-path=" + filepath.Dir(absSrc),
	}
	if len(os.Args) > 4 && os.Args[4] != "" {
		optStrings = append(optStrings, "--include-path="+os.Args[4])
	}
	for _, a := range os.Args[5:] {
		if strings.HasPrefix(a, "-D") {
			optStrings = append(optStrings, a)
		}
	}
	optBufs := make([][]byte, len(optStrings))
	optPtrs := make([]*byte, len(optStrings))
	for i, s := range optStrings {
		optBufs[i] = cstr(s)
		optPtrs[i] = &optBufs[i][0]
	}

	rc := nvrtcCompileProgram(prog, int32(len(optPtrs)), &optPtrs[0])
	runtime.KeepAlive(optBufs)
	runtime.KeepAlive(optPtrs)
	runtime.KeepAlive(srcBuf)
	runtime.KeepAlive(nameBuf)

	var logSz uintptr
	nvrtcGetProgramLogSz(prog, &logSz)
	if logSz > 1 {
		logBuf := make([]byte, logSz)
		nvrtcGetProgramLog(prog, &logBuf[0])
		if txt := strings.TrimSpace(string(bytes.TrimRight(logBuf, "\x00"))); txt != "" {
			fmt.Fprintf(os.Stderr, "=== NVRTC log ===\n%s\n", txt)
		}
	}
	if rc != 0 {
		fail(rc, "compile")
	}

	var ptxSz uintptr
	if rc := nvrtcGetPTXSize(prog, &ptxSz); rc != 0 {
		fail(rc, "get PTX size")
	}
	ptxBuf := make([]byte, ptxSz)
	if rc := nvrtcGetPTX(prog, &ptxBuf[0]); rc != 0 {
		fail(rc, "get PTX")
	}
	if err := os.WriteFile(outPath, bytes.TrimRight(ptxBuf, "\x00"), 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "nvrtc-compile: write %s: %v\n", outPath, err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stdout, "OK: wrote %s (%d bytes)\n", outPath, ptxSz)
}
