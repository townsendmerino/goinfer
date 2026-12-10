// Package modzip holds the test that keeps test data out of the root module's zip, which is what `go get` downloads.
// It has no non-test code.
package modzip

import (
	"os/exec"
	"path"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/internal/testpath"
)

// excluded are the directories that carry their own go.mod only so that the root module's zip leaves them out. Tests
// in a checkout still read their files.
var excluded = []string{
	"docs",
	"testdata",
	"decoder/testdata",
	"tokenizer/testdata",
	"internal/clef/testdata",
	"internal/vision/testdata",
}

// embedded is the one directory whose model files ship: the library embeds them for the GPU backends' self-test.
const embedded = "decoder/selftestdata/"

// modelFile reports whether a file name looks like model weights to a scanner that goes by extension.
func modelFile(name string) bool {
	base := path.Base(name)
	if strings.HasSuffix(base, ".json") {
		return false // a shard index or metadata beside the weights
	}
	for _, ext := range []string{".safetensors", ".gguf", ".bin", ".onnx", ".pt", ".pth", ".ckpt", ".h5", ".pkl", ".giw", ".npy", ".npz"} {
		if strings.HasSuffix(base, ext) || strings.Contains(base, ext+".") {
			return true
		}
	}
	return false
}

func TestModuleZip_shipsNoTestModels(t *testing.T) {
	out, err := exec.Command("git", "-C", testpath.Root(t), "ls-files", "-z").Output()
	if err != nil {
		t.Skipf("git ls-files: %v", err)
	}
	files := strings.Split(strings.TrimSuffix(string(out), "\x00"), "\x00")

	// A directory below the root that holds a go.mod is another module: the zip rule leaves all of it out.
	nested := map[string]bool{}
	for _, f := range files {
		if path.Base(f) == "go.mod" && path.Dir(f) != "." {
			nested[path.Dir(f)] = true
		}
	}
	for _, dir := range excluded {
		if !nested[dir] {
			t.Errorf("%s has no tracked go.mod, so the module zip includes it", dir)
		}
	}

	ships := func(f string) bool {
		for d := path.Dir(f); d != "."; d = path.Dir(d) {
			if nested[d] {
				return false
			}
		}
		return true
	}
	var shipped, selfTest int
	for _, f := range files {
		if !ships(f) {
			continue
		}
		shipped++
		if !modelFile(f) {
			continue
		}
		if strings.HasPrefix(f, embedded) {
			selfTest++
			continue
		}
		t.Errorf("%s ships in the module zip: move it under a testdata directory that has a go.mod", f)
	}
	if shipped < 1000 || selfTest == 0 {
		t.Fatalf("saw %d shipped files and %d self-test fixtures: the listing read too little to mean anything", shipped, selfTest)
	}
}
