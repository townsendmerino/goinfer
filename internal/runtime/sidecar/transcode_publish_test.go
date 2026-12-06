package sidecar

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"hash/crc32"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/townsendmerino/goinfer/internal/runtime/giwcodec"
)

// bundleBody is a fake transcode body the read-back accepts: its bytes followed by their CRC.
func bundleBody(s string) []byte {
	return binary.LittleEndian.AppendUint32([]byte(s), crc32.ChecksumIEEE([]byte(s)))
}

func writeAdapter(t *testing.T, dir, weights string) string {
	t.Helper()
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "adapter_model.safetensors"), []byte(weights), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

func fakeDirOps(stream func(ctx context.Context, w io.Writer, lora string) (int64, error)) Ops {
	return Ops{
		ResidentDirBody: func(ctx context.Context, w io.Writer, _, lora, _ string, _ bool, _ giwcodec.Target, _ string) (int64, error) {
			return stream(ctx, w, lora)
		},
		StreamDir: func(ctx context.Context, _ string, w io.Writer, _ string, _ bool, _ giwcodec.Target, _ string) (int64, error) {
			return stream(ctx, w, "")
		},
		IsDirNoStream:    func(error) bool { return false },
		SelfCheck:        func(context.Context, string) error { return nil },
		HostRAM:          func() int64 { return 0 },
		VerifyMarkerPath: func(p string) string { return p + ".verified" },
	}
}

// TestTranscodeDir_rebuildNeverKeepsTheOldAdapterRecord: a rebuild at the same path with another adapter, whose new
// record cannot be written (a full disk after a multi-GB bundle; here a read-only directory entry), leaves the new
// bundle with no record rather than beside the old adapter's, which AdapterLoRA would accept for a bundle merged with
// another adapter.
func TestTranscodeDir_rebuildNeverKeepsTheOldAdapterRecord(t *testing.T) {
	root := t.TempDir()
	model := filepath.Join(root, "model")
	if err := os.MkdirAll(model, 0o755); err != nil {
		t.Fatal(err)
	}
	a := writeAdapter(t, filepath.Join(root, "adapterA"), "weights of A")
	b := writeAdapter(t, filepath.Join(root, "adapterB"), "weights of B")
	out := filepath.Join(root, "m.giw")
	ops := fakeDirOps(func(_ context.Context, w io.Writer, lora string) (int64, error) {
		n, err := w.Write(bundleBody("bundle merged with " + lora))
		return int64(n), err
	})
	if _, err := TranscodeDir(ops, context.Background(), model, a, out, "int8", false, giwcodec.TargetNone); err != nil {
		t.Fatalf("build with adapter A: %v", err)
	}
	if lora, err := AdapterLoRA(a, out); err != nil || lora != "" {
		t.Fatalf("after building with A, AdapterLoRA(A) = (%q, %v), want accepted", lora, err)
	}
	// The new record's temp name is taken by a directory, so its write fails after the bundle is published.
	if err := os.Mkdir(LoraSidecar(out)+".tmp", 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := TranscodeDir(ops, context.Background(), model, b, out, "int8", false, giwcodec.TargetNone); err == nil {
		t.Fatal("the rebuild with adapter B reported success with its record unwritten")
	}
	if lora, err := AdapterLoRA(a, out); err == nil && lora == "" {
		t.Error("the bundle is now merged with adapter B, but AdapterLoRA(A) still accepts it: the old record survived the rebuild")
	}
	if _, err := AdapterLoRA(b, out); err == nil {
		t.Error("a bundle whose record was never written is accepted for adapter B")
	}
}

// TestCacheFresh_generationConfigBesideTheGGUF: a GGUF sidecar bakes in the EOS set resolved from the
// generation_config.json beside the GGUF and records that file's stamp, so a file added, edited or deleted after the
// build makes it stale, whatever its mtime.
func TestCacheFresh_generationConfigBesideTheGGUF(t *testing.T) {
	dir := t.TempDir()
	src, cache := filepath.Join(dir, "m.gguf"), filepath.Join(dir, "m.int4.v19.giw")
	for _, p := range []string{src, cache} {
		if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	old, mid := time.Now().Add(-2*time.Hour), time.Now().Add(-time.Hour)
	if err := os.Chtimes(src, old, old); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(cache, mid, mid); err != nil {
		t.Fatal(err)
	}
	built := "" // the stamp the bundle's header holds
	ops := Ops{
		SelfCheck:              func(context.Context, string) error { return nil },
		GGUFShards:             func(p string) ([]string, error) { return []string{p}, nil },
		AppliedScales:          func(string) ([]string, error) { return nil, nil },
		BundleGenerationConfig: func(string) (string, error) { return built, nil },
	}
	if !CacheFresh(ops, cache, src) {
		t.Fatal("a sidecar newer than its GGUF, with no generation_config.json beside it, is not fresh")
	}
	gc := filepath.Join(dir, "generation_config.json")
	write := func(body string) {
		t.Helper()
		if err := os.WriteFile(gc, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Chtimes(gc, old, old); err != nil {
			t.Fatal(err)
		}
	}
	write(`{"eos_token_id":[151645,151643]}`)
	if CacheFresh(ops, cache, src) {
		t.Error("a generation_config.json added beside the GGUF after the build (with an older mtime) left the sidecar fresh")
	}
	sum := sha256.Sum256([]byte(`{"eos_token_id":[151645,151643]}`)) // the stamp is the file's hex SHA-256
	built = hex.EncodeToString(sum[:])
	if !CacheFresh(ops, cache, src) {
		t.Fatal("a sidecar built with the generation_config.json beside it is not fresh")
	}
	write(`{"eos_token_id":[151645]}`)
	if CacheFresh(ops, cache, src) {
		t.Error("a generation_config.json edited under its old mtime left the sidecar fresh")
	}
	if err := os.Remove(gc); err != nil {
		t.Fatal(err)
	}
	if CacheFresh(ops, cache, src) {
		t.Error("the generation_config.json the sidecar was built with was deleted, but the sidecar is fresh")
	}
}

// TestMarkWritten_countsEveryShard: the bundle plus every shard the transcode maps must fit in memory for the bundle to
// skip its CRC on later loads; the first shard alone undercounts a split GGUF.
func TestMarkWritten_countsEveryShard(t *testing.T) {
	dir := t.TempDir()
	s1 := filepath.Join(dir, "m-00001-of-00002.gguf")
	s2 := filepath.Join(dir, "m-00002-of-00002.gguf")
	tmp := filepath.Join(dir, "m.tmp.giw")
	for p, n := range map[string]int{s1: 100, s2: 100, tmp: 50} {
		if err := os.WriteFile(p, make([]byte, n), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range []struct {
		ram  int64
		want bool
	}{{200, false}, {250, true}} {
		marked := false
		ops := Ops{
			HostRAM:        func() int64 { return tc.ram },
			MarkGIWWritten: func(string) { marked = true },
			GGUFShards:     func(string) ([]string, error) { return []string{s1, s2}, nil },
		}
		MarkWritten(ops, tmp, s1)
		if marked != tc.want {
			t.Errorf("a 50 B bundle from a 2×100 B split GGUF on a %d B host: marked %v, want %v", tc.ram, marked, tc.want)
		}
	}
}

// TestTranscodeDir_concurrentBuildsDoNotShareATempFile: two builds of one sidecar (two processes starting cold on one
// model) write separate temp files. With one fixed temp name, build B truncated the file build A was writing, verified
// and published it, and A then wrote on into the published bundle.
func TestTranscodeDir_concurrentBuildsDoNotShareATempFile(t *testing.T) {
	root := t.TempDir()
	model := filepath.Join(root, "model")
	if err := os.MkdirAll(model, 0o755); err != nil {
		t.Fatal(err)
	}
	out := filepath.Join(root, "m.giw")
	type who struct{}
	aStarted, bDone := make(chan struct{}), make(chan struct{})
	var mu sync.Mutex
	verified := map[string]bool{} // every bundle a self-check passed
	ops := fakeDirOps(func(ctx context.Context, w io.Writer, _ string) (int64, error) {
		if ctx.Value(who{}) == "A" {
			close(aStarted)
			<-bDone // B builds, verifies and publishes meanwhile
			n, err := w.Write(bundleBody("bundle written by build A, long enough to overrun B"))
			return int64(n), err
		}
		n, err := w.Write(bundleBody("bundle B"))
		return int64(n), err
	})
	ops.SelfCheck = func(_ context.Context, p string) error {
		b, err := os.ReadFile(p)
		mu.Lock()
		verified[string(b)] = true
		mu.Unlock()
		return err
	}
	errA := make(chan error, 1)
	go func() {
		_, err := TranscodeDir(ops, context.WithValue(context.Background(), who{}, "A"), model, "", out, "int8", false, giwcodec.TargetNone)
		errA <- err
	}()
	<-aStarted
	if _, err := TranscodeDir(ops, context.Background(), model, "", out, "int8", false, giwcodec.TargetNone); err != nil {
		t.Fatalf("build B: %v", err)
	}
	afterB, _ := os.ReadFile(out)
	close(bDone)
	if err := <-errA; err != nil {
		t.Fatalf("build A: %v", err)
	}
	final, _ := os.ReadFile(out)
	if !verified[string(afterB)] {
		t.Errorf("after build B the published bundle (%d bytes) is not one a self-check verified", len(afterB))
	}
	if !verified[string(final)] || !strings.Contains(string(final), "build A") {
		t.Errorf("after both builds the published bundle (%d bytes) is not build A's verified bundle", len(final))
	}
	if left, _ := filepath.Glob(filepath.Join(root, "*.tmp.giw")); len(left) != 0 {
		t.Errorf("temp files left after both builds: %v", left)
	}
}

// TestSweepTempGIW: a temp bundle of a process that has exited, and the fixed-name temp an earlier version wrote, are
// removed with their markers; a temp of a running process (this one), and a file of another bundle, are kept.
func TestSweepTempGIW(t *testing.T) {
	dir := t.TempDir()
	out := filepath.Join(dir, "m.int4.v18.giw")
	dead := filepath.Join(dir, "m.int4.v18.2147483646-9e3779b97f4a7c15.tmp.giw") // no such pid
	legacy := filepath.Join(dir, "m.int4.v18.tmp.giw")
	live := TempGIWPath(out)
	other := filepath.Join(dir, "m.int4.v18.extra.giw")
	otherTmp := filepath.Join(dir, "n.int4.v18.1-9e3779b97f4a7c15.tmp.giw")
	for _, p := range []string{dead, dead + ".verified", legacy, live, other, otherTmp} {
		if err := os.WriteFile(p, []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	SweepTempGIW(Ops{VerifyMarkerPath: func(p string) string { return p + ".verified" }}, out)
	for p, want := range map[string]bool{dead: false, dead + ".verified": false, legacy: false, live: true, other: true, otherTmp: true} {
		_, err := os.Stat(p)
		if got := err == nil; got != want {
			t.Errorf("%s: present %v, want %v", filepath.Base(p), got, want)
		}
	}
}

// Two servers in separate containers on one model volume commonly share a pid, so a temp name unique only by pid and
// sequence would collide; the random part keeps them apart, and opening a name that exists fails instead of truncating.
func TestTempGIWPath_uniqueAcrossEqualPids(t *testing.T) {
	dir := t.TempDir()
	out := filepath.Join(dir, "m.int4.v18.giw")
	a, b := tempGIWPath(out, 1), tempGIWPath(out, 1)
	if a == b {
		t.Fatalf("two temp names for pid 1 are both %s", filepath.Base(a))
	}
	if dead := filepath.Base(tempGIWPath(out, 2147483646)); !orphanedTemp(dead, "m.int4.v18") {
		t.Errorf("SweepTempGIW does not read the exited pid back from %s", dead)
	}
	f, err := createTempGIW(a)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := f.WriteString("first build"); err != nil {
		t.Fatal(err)
	}
	f.Close()
	if g, err := createTempGIW(a); !errors.Is(err, os.ErrExist) {
		if g != nil {
			g.Close()
		}
		t.Fatalf("opening an existing temp: err %v, want os.ErrExist", err)
	}
	if got, _ := os.ReadFile(a); string(got) != "first build" {
		t.Errorf("existing temp now holds %q, want it untouched", got)
	}
}
