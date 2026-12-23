package pullcmd

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/pull"
)

func TestPull_helpExitsZeroOnStdoutAndUpdatesAnonymousOnly(t *testing.T) {
	code, stdout, stderr := run(t, Run, "-h")
	if code != 0 || stderr != "" {
		t.Fatalf("pull -h: code=%d stderr=%q", code, stderr)
	}
	if strings.Contains(stdout, "Anonymous only.") {
		t.Errorf("pull -h still claims 'Anonymous only.':\n%s", stdout)
	}
	if !strings.Contains(stdout, "HF_TOKEN") {
		t.Errorf("pull -h should mention HF_TOKEN for gated repos:\n%s", stdout)
	}
}

func TestPull_usesInvokedBinaryNameInErrors(t *testing.T) {
	orig0 := os.Args[0]
	os.Args[0] = "/usr/local/bin/goinfer-serve"
	t.Cleanup(func() { os.Args[0] = orig0 })

	h := &hub{repos: map[string]map[string]hubFile{}}
	_, runHub := withHub(t, h)
	code, _, stderr := run(t, runHub, "no-such-short-name")
	if code != 2 {
		t.Fatalf("code = %d, want 2", code)
	}
	if !strings.Contains(stderr, "goinfer-serve pull:") || strings.Contains(stderr, "goinfer-chat pull:") {
		t.Errorf("stderr used hardcoded binary name:\n%s", stderr)
	}
}

func TestPull_embedPreflightsRepoRootBeforeDownloading(t *testing.T) {
	q4 := []byte("q4 weights that should not download when outside a repo checkout")
	h := &hub{repos: map[string]map[string]hubFile{"o/r": {"m-Q4_K_M.gguf": {q4, digest(q4)}}}}
	_, runHub := withHub(t, h)

	prev, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	outside := t.TempDir()
	if err := os.Chdir(outside); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(prev) })

	code, _, stderr := run(t, runHub, "o/r:q4_k_m", "-embed", "-o", t.TempDir())
	if code == 0 || !strings.Contains(stderr, "source checkout") {
		t.Fatalf("code=%d stderr:\n%s", code, stderr)
	}
	if h.asked("/o/r/resolve/") {
		t.Errorf("-embed downloaded weights before checking repoRoot: %v", h.asks)
	}
}

func TestRunCache_helpAndRm(t *testing.T) {
	h := &hub{repos: map[string]map[string]hubFile{}}
	_, _ = withHub(t, h)

	// cache -h exits 0 on stdout.
	if code, stdout, stderr := run(t, runCacheV17, "-h"); code != 0 || stderr != "" || !strings.Contains(stdout, "cache rm") {
		t.Fatalf("cache -h: code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}

	root, err := pull.CacheRoot()
	if err != nil {
		t.Fatal(err)
	}
	write := func(p string, n int) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, make([]byte, n), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	// 1. GGUF + .sha256 + sidecar + .verified removed by full path.
	ggDir := filepath.Join(root, "o", "gguf-repo")
	ggPath := filepath.Join(ggDir, "m-Q4_K_M.gguf")
	write(ggPath, 100)
	write(filepath.Join(ggDir, ".m-Q4_K_M.gguf.sha256"), 20)
	write(filepath.Join(ggDir, "m-Q4_K_M.int4.metal.v17.giw"), 50)
	write(filepath.Join(ggDir, "m-Q4_K_M.int4.metal.v17.giw.verified"), 2)

	code, stdout, stderr := run(t, runCacheV17, "rm", ggPath)
	if code != 0 || !strings.Contains(stdout, "removed") {
		t.Fatalf("cache rm gguf path: code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	if _, err := os.Stat(ggDir); !os.IsNotExist(err) {
		entries, _ := os.ReadDir(ggDir)
		t.Errorf("ggDir still has files after cache rm: %v (err=%v)", entries, err)
	}

	// 2. Safetensors checkpoint + sibling .giw sidecar + .verified removed by short name or owner/repo.
	cDir, ok := pull.Recommended("qwen3-vl-2b")
	if !ok {
		t.Fatal("qwen3-vl-2b not in registry")
	}
	ckDir := filepath.Join(root, filepath.FromSlash(cDir.Repo))
	write(filepath.Join(ckDir, "model.safetensors"), 120)
	mb, _ := json.Marshal(map[string]any{"repo": cDir.Repo, "files": []map[string]any{{"Path": "model.safetensors", "Size": 120}}})
	if err := os.WriteFile(filepath.Join(ckDir, ".goinfer-checkpoint.json"), mb, 0o644); err != nil {
		t.Fatal(err)
	}
	side := ckDir + ".int4.e4h.metal.v17.giw"
	write(side, 80)
	write(side+".verified", 2)

	code, stdout, stderr = run(t, runCacheV17, "rm", "qwen3-vl-2b")
	if code != 0 {
		t.Fatalf("cache rm short name: code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	for _, p := range []string{ckDir, side, side + ".verified"} {
		if _, err := os.Lstat(p); !os.IsNotExist(err) {
			t.Errorf("%s remained after cache rm", p)
		}
	}

	// 3. Split GGUF removed by owner/repo.
	spDir := filepath.Join(root, "o", "split-repo")
	for i := 1; i <= 2; i++ {
		s := filepath.Join(spDir, fmt.Sprintf("big-Q8_0-%05d-of-00002.gguf", i))
		write(s, 40)
		write(filepath.Join(spDir, fmt.Sprintf(".big-Q8_0-%05d-of-00002.gguf.sha256", i)), 10)
	}
	write(filepath.Join(spDir, "big-Q8_0-00001-of-00002.int4.cpu.v17.giw"), 30)
	if code, _, stderr := run(t, runCacheV17, "rm", "o/split-repo"); code != 0 {
		t.Fatalf("cache rm owner/repo: code=%d stderr=%q", code, stderr)
	}
	if _, err := os.Stat(spDir); !os.IsNotExist(err) {
		t.Errorf("spDir remained after cache rm: %v", err)
	}

	// 4. Path outside pull.CacheRoot() MUST be refused without deleting it.
	outside := filepath.Join(t.TempDir(), "precious.gguf")
	if err := os.WriteFile(outside, []byte("keep me"), 0o644); err != nil {
		t.Fatal(err)
	}
	if code, _, _ := run(t, runCacheV17, "rm", outside); code == 0 {
		t.Errorf("cache rm allowed a path outside CacheRoot: %s", outside)
	}
	if _, err := os.Stat(outside); err != nil {
		t.Errorf("cache rm deleted a file outside CacheRoot: %v", err)
	}
}
