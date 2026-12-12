//go:build !windows

package main

import (
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

const bpCMakeCacheSample = `# This is the CMakeCache file.
CMAKE_BUILD_TYPE:STRING=Release
CMAKE_CXX_FLAGS:STRING=
CMAKE_C_FLAGS:STRING=-march=native
CMAKE_INSTALL_PREFIX:PATH=/usr/local
GGML_CUDA:BOOL=ON
GGML_VULKAN:BOOL=OFF
GGML_NATIVE:BOOL=ON
GGML_CUDA_COMPRESSION_MODE:STRING=size
GGML_BACKEND_DIR:STRING=/opt/backends
LLAMA_BUILD_SERVER:BOOL=ON
LLAMA_CURL:BOOL=OFF
LLAMA_BIN_INSTALL_DIR:STRING=bin
//ADVANCED property for variable: CMAKE_AR
CMAKE_AR-ADVANCED:INTERNAL=1
`

// TestBPLlamaCppIdent identifies a llama.cpp build laid out as an in-tree build leaves it: the server in build/bin with
// its shared libraries beside it and CMakeCache.txt one directory up.
func TestBPLlamaCppIdent(t *testing.T) {
	// The identity reports paths with symbolic links resolved, and a temporary directory can sit behind one.
	build, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	bin := filepath.Join(build, "bin")
	if err := os.MkdirAll(bin, 0o755); err != nil {
		t.Fatal(err)
	}
	server := filepath.Join(bin, "llama-server")
	script := "#!/bin/sh\necho 'version: 0.7.0-dev (build 988, commit a37cc46)' >&2\necho 'built with GNU 16.2.1 for Linux x86_64' >&2\n"
	if err := os.WriteFile(server, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	for name, body := range map[string]string{"libllama.so": "llama", "libggml-cuda.so": "ggml-cuda", "libmtmd.so.0": "x", "README": "no"} {
		if err := os.WriteFile(filepath.Join(bin, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	cache := filepath.Join(build, "CMakeCache.txt")
	if err := os.WriteFile(cache, []byte(bpCMakeCacheSample), 0o644); err != nil {
		t.Fatal(err)
	}

	id := bpLlamaCppIdent(server, "")
	if id["version"] != "0.7.0-dev (build 988, commit a37cc46)" {
		t.Errorf("version = %v", id["version"])
	}
	if text, _ := id["version_text"].(string); !strings.Contains(text, "built with GNU 16.2.1") {
		t.Errorf("version_text = %q, want the build line too", text)
	}
	if id["sha256"] != bpFileSHA256(server) || id["sha256"] == nil {
		t.Errorf("sha256 = %v, want the server file's", id["sha256"])
	}
	libs, _ := id["libs_sha256"].(map[string]any)
	if len(libs) != 2 || libs["libllama.so"] != bpFileSHA256(filepath.Join(bin, "libllama.so")) || libs["libggml-cuda.so"] == nil {
		t.Errorf("libs_sha256 = %v, want libllama.so and libggml-cuda.so by hash", libs)
	}
	wantFlags := map[string]any{
		"CMAKE_BUILD_TYPE": "Release", "CMAKE_C_FLAGS": "-march=native", "GGML_CUDA": "ON", "GGML_NATIVE": "ON",
		"GGML_CUDA_COMPRESSION_MODE": "size", "LLAMA_BUILD_SERVER": "ON",
	}
	if !reflect.DeepEqual(id["build_flags"], wantFlags) || id["cmake_cache"] != cache {
		t.Errorf("build_flags = %v from %v\nwant %v from %s", id["build_flags"], id["cmake_cache"], wantFlags, cache)
	}

	other := filepath.Join(t.TempDir(), "CMakeCache.txt")
	if err := os.WriteFile(other, []byte("GGML_METAL:BOOL=ON\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if id := bpLlamaCppIdent(server, other); !reflect.DeepEqual(id["build_flags"], map[string]any{"GGML_METAL": "ON"}) {
		t.Errorf("with -llamacpp-cmake-cache: build_flags = %v, want that file's", id["build_flags"])
	}
	if id := bpLlamaCppIdent(filepath.Join(build, "missing"), ""); id["sha256"] != nil || id["build_flags"] != nil || id["version"] != nil {
		t.Errorf("a binary that does not exist was identified: %v", id)
	}
}

func TestBPSystemInfo(t *testing.T) {
	log := "main: server is listening\nsystem_info: n_threads = 16 (n_threads_batch = 16) / 32 | CUDA : ARCHS = 750 | CPU : AVX2 = 1 | \nsrv  load_model: ok\n"
	if got := bpSystemInfo(log); got != "n_threads = 16 (n_threads_batch = 16) / 32 | CUDA : ARCHS = 750 | CPU : AVX2 = 1 |" {
		t.Errorf("system_info = %q", got)
	}
	if got := bpSystemInfo("no such line\n"); got != "" {
		t.Errorf("system_info of a log without one = %q", got)
	}
}

// TestBPMlxAndServeIdent: an mlx-lm server script is identified by its hash and by what the interpreter on its first line
// reports, and a goinfer serve binary by its hash and its --version text.
func TestBPMlxAndServeIdent(t *testing.T) {
	dir := t.TempDir()
	interp := filepath.Join(dir, "python")
	if err := os.WriteFile(interp, []byte("#!/bin/sh\necho mlx-lm 0.32.2 mlx 0.30.1\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	server := filepath.Join(dir, "mlx_lm.server")
	if err := os.WriteFile(server, []byte("#!"+interp+"\nimport sys\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if id := bpMlxIdent(server); id["version"] != "mlx-lm 0.32.2 mlx 0.30.1" || id["sha256"] != bpFileSHA256(server) {
		t.Errorf("mlx ident = %v", id)
	}
	serve := filepath.Join(dir, "serve")
	if err := os.WriteFile(serve, []byte("#!/bin/sh\necho goinfer v0.27.0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if id := bpServeIdent(serve); id["version"] != "goinfer v0.27.0" || id["sha256"] != bpFileSHA256(serve) || id["mtime"] == nil {
		t.Errorf("serve ident = %v", id)
	}
}

// TestBPOllamaIdent identifies an Ollama install laid out as its Linux archive unpacks: bin/ollama, and the inference
// libraries its runner loads under lib/ollama.
func TestBPOllamaIdent(t *testing.T) {
	root := t.TempDir()
	for _, d := range []string{"bin", "lib/ollama/cuda_v12"} {
		if err := os.MkdirAll(filepath.Join(root, d), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	bin := filepath.Join(root, "bin", "ollama")
	if err := os.WriteFile(bin, []byte("#!/bin/sh\necho 'ollama version is 0.40.22'\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	for name, body := range map[string]string{"libggml-base.so": "base", "cuda_v12/libggml-cuda.so": "cuda", "cuda_v12/libcublas.so.12": "vendor"} {
		if err := os.WriteFile(filepath.Join(root, "lib", "ollama", name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	id := bpOllamaIdent(bin)
	libs, _ := id["libs_sha256"].(map[string]any)
	if id["version"] != "0.40.22" || id["sha256"] != bpFileSHA256(bin) || len(libs) != 2 ||
		libs["libggml-base.so"] != bpFileSHA256(filepath.Join(root, "lib", "ollama", "libggml-base.so")) || libs[filepath.Join("cuda_v12", "libggml-cuda.so")] == nil {
		t.Errorf("ollama ident = %v; want version 0.40.22, the binary's hash and the two ggml libraries by hash", id)
	}
}
