package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
)

// bpRealBin resolves a binary name through PATH and its symlinks, so the file hashed is the file run.
func bpRealBin(bin string) string {
	if bin == "" {
		return ""
	}
	p, err := exec.LookPath(bin)
	if err != nil {
		return ""
	}
	if real, err := filepath.EvalSymlinks(p); err == nil {
		return real
	}
	return p
}

// bpFileSHA256 is the hex sha256 of a file's contents, or nil when it cannot be read.
func bpFileSHA256(path string) any {
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return nil
	}
	return hex.EncodeToString(h.Sum(nil))
}

func bpBinSHA256(bin string) any {
	if real := bpRealBin(bin); real != "" {
		return bpFileSHA256(real)
	}
	return nil
}

// bpOllamaIdent identifies an Ollama install: its version, the hash of the binary, and the hashes of the inference
// libraries it ships beside it (lib/ollama under the install's root), which hold the code its runner executes.
func bpOllamaIdent(bin string) map[string]any {
	out := map[string]any{"ollama_bin": bin, "version": bpOllamaVersion(bin), "sha256": bpBinSHA256(bin), "libs_sha256": nil}
	real := bpRealBin(bin)
	if real == "" {
		return out
	}
	libs := map[string]any{}
	root := filepath.Join(filepath.Dir(real), "..", "lib", "ollama")
	_ = filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() && bpLlamaLibRe.MatchString(d.Name()) {
			rel, _ := filepath.Rel(root, path)
			libs[rel] = bpFileSHA256(path)
		}
		return nil
	})
	if len(libs) > 0 {
		out["libs_sha256"] = libs
	}
	return out
}

// bpIdentityGaps lists what the provenance record could not say about the engines a session runs: for each, the
// version, build and binary hash the peer refresh pins before a timed cell.
func bpIdentityGaps(prov map[string]any, engines, backends []string) []string {
	var gaps []string
	need := func(who string, rec any, fields ...string) {
		m, _ := rec.(map[string]any)
		for _, f := range fields {
			if m[f] == nil {
				gaps = append(gaps, who+": no "+f)
			}
		}
	}
	for _, e := range engines {
		switch e {
		case "goinfer", "goinfer_exact", "goinfer_old":
			key := "serve_binaries"
			if e == "goinfer_old" {
				key = "serve_binaries_old"
			}
			bins, _ := prov[key].(map[string]any)
			for _, be := range backends {
				need(e+" ("+be+")", bins[be], "sha256", "version")
			}
		case "ollama":
			need(e, prov["peer"], "version", "sha256")
		case "ollama_old":
			need(e, prov["peer_old"], "version", "sha256")
		case "llamacpp":
			need(e, prov["peer_llamacpp"], "version", "sha256", "build_flags")
		case "mlx":
			need(e, prov["peer_mlx"], "version", "sha256")
		}
	}
	return slices.Compact(gaps)
}

// bpRequireIdentity refuses a session whose provenance has identity gaps, unless the session allows them.
func bpRequireIdentity(cfg *bpConfig, prov map[string]any, engines, backends []string) error {
	gaps := bpIdentityGaps(prov, engines, backends)
	if len(gaps) == 0 {
		return nil
	}
	if cfg.AllowNoIdentity {
		prov["identity_gaps"] = gaps
		fmt.Fprintf(os.Stdout, "# identity gaps allowed (-allow-missing-identity): %s\n", strings.Join(gaps, "; "))
		return nil
	}
	return fmt.Errorf("REFUSED: the record cannot identify every engine: %s. Fix the paths (for llama.cpp's build options, -llamacpp-cmake-cache), or pass -allow-missing-identity for an untimed smoke cell", strings.Join(gaps, "; "))
}

var (
	bpLlamaLibRe    = regexp.MustCompile(`^lib(?:llama|ggml|mtmd|ollama)[\w.-]*\.(?:so|dylib)$`)
	bpCMakeFlagRe   = regexp.MustCompile(`^(CMAKE_BUILD_TYPE|CMAKE_C_FLAGS|CMAKE_CXX_FLAGS|CMAKE_CUDA_FLAGS|GGML_\w+|LLAMA_\w+):(BOOL|STRING)=(.*)$`)
	bpSystemInfoRe  = regexp.MustCompile(`(?m)^.*system_info:\s*(.+)$`)
	bpSkipCMakeDirs = []string{"_INSTALL_DIR", "_BACKEND_DIR"}
)

// bpLlamaCppIdent identifies a llama.cpp server: its version text, the hash of the binary and of the llama.cpp shared
// libraries beside it (a default build keeps the server's code in them), and the build's options from its CMakeCache.txt.
// cmakeCache names that file; empty looks in the binary's directory and its parent, where an in-tree build leaves it.
func bpLlamaCppIdent(bin, cmakeCache string) map[string]any {
	out := map[string]any{
		"bin": bin, "version": bpLlamaCppVersion(bin), "version_text": nil, "sha256": bpBinSHA256(bin),
		"libs_sha256": nil, "build_flags": nil, "cmake_cache": nil,
	}
	if b, err := exec.Command(bin, "--version").CombinedOutput(); err == nil || len(b) > 0 {
		if t := strings.TrimSpace(string(b)); t != "" {
			out["version_text"] = t
		}
	}
	real := bpRealBin(bin)
	if real == "" {
		return out
	}
	dir := filepath.Dir(real)
	libs := map[string]any{}
	for _, d := range []string{dir, filepath.Join(dir, "..", "lib"), filepath.Join(dir, "..", "lib64")} {
		ents, err := os.ReadDir(d)
		if err != nil {
			continue
		}
		for _, e := range ents {
			if bpLlamaLibRe.MatchString(e.Name()) {
				if _, dup := libs[e.Name()]; !dup {
					libs[e.Name()] = bpFileSHA256(filepath.Join(d, e.Name()))
				}
			}
		}
	}
	if len(libs) > 0 {
		out["libs_sha256"] = libs
	}
	candidates := []string{filepath.Join(dir, "CMakeCache.txt"), filepath.Join(dir, "..", "CMakeCache.txt")}
	if cmakeCache != "" {
		candidates = []string{cmakeCache}
	}
	for _, c := range candidates {
		if flags := bpCMakeFlags(c); flags != nil {
			out["build_flags"], out["cmake_cache"] = flags, filepath.Clean(c)
			break
		}
	}
	return out
}

// bpCMakeFlags reads a CMakeCache.txt's build type, compiler flags and GGML_/LLAMA_ options: the switches that are ON and
// the strings that are set. It returns nil when the file cannot be read.
func bpCMakeFlags(path string) map[string]any {
	f, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer f.Close()
	out := map[string]any{}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		m := bpCMakeFlagRe.FindStringSubmatch(strings.TrimSpace(sc.Text()))
		if m == nil || m[3] == "" || (m[2] == "BOOL" && m[3] != "ON") {
			continue
		}
		if !slices.ContainsFunc(bpSkipCMakeDirs, func(suf string) bool { return strings.HasSuffix(m[1], suf) }) {
			out[m[1]] = m[3]
		}
	}
	return out
}

// bpSystemInfo is the last `system_info:` line of a llama.cpp server's log: the backends and CPU features that build
// runs with. It is empty when the log has none.
func bpSystemInfo(logText string) string {
	m := bpSystemInfoRe.FindAllStringSubmatch(logText, -1)
	if len(m) == 0 {
		return ""
	}
	return strings.TrimSpace(m[len(m)-1][1])
}

// bpMlxIdent identifies an mlx-lm server script: its hash, and the mlx-lm and mlx versions its own interpreter imports,
// asked of the interpreter its first line names.
func bpMlxIdent(bin string) map[string]any {
	out := map[string]any{"bin": bin, "sha256": bpBinSHA256(bin), "version": nil}
	real := bpRealBin(bin)
	if real == "" {
		return out
	}
	f, err := os.Open(real)
	if err != nil {
		return out
	}
	defer f.Close()
	line, _ := bufio.NewReader(io.LimitReader(f, 4096)).ReadString('\n')
	interp, ok := strings.CutPrefix(strings.TrimSpace(line), "#!")
	argv := strings.Fields(interp)
	if !ok || len(argv) == 0 {
		return out
	}
	argv = append(argv, "-c", `import mlx_lm, mlx.core as mx; print("mlx-lm", mlx_lm.__version__, "mlx", mx.__version__)`)
	if v := bpSh(argv...); v != "" {
		out["version"] = v
	}
	return out
}

// bpServeIdent identifies a goinfer serve binary: its hash and what its --version prints.
func bpServeIdent(path string) map[string]any {
	var mtime, version any
	if st, err := os.Stat(path); err == nil {
		mtime = st.ModTime().UTC().Format("2006-01-02T15:04:05Z")
		if v := bpSh(path, "--version"); v != "" {
			version = v
		}
	}
	return map[string]any{"path": path, "mtime": mtime, "sha256": bpFileSHA256(path), "version": version}
}
