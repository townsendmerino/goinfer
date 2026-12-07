package fitcmd

import (
	"bytes"
	"os"
	"strings"
	"testing"

	"github.com/townsendmerino/goinfer/pull"
)

// fit takes the short names pull takes; one not downloaded yet is refused with the pull command, before anything loads
// or downloads (a pinned name resolves without the network).
func TestRun_aShortNameNotDownloadedNamesThePull(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("XDG_CACHE_HOME", "")
	t.Setenv("LocalAppData", home)
	name := pull.RecommendedNames()[0]
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	orig := os.Stderr
	os.Stderr = w
	code := Run([]string{name})
	w.Close()
	os.Stderr = orig
	var stderr bytes.Buffer
	_, _ = stderr.ReadFrom(r)
	if code != 1 || !strings.Contains(stderr.String(), "is not downloaded") || !strings.Contains(stderr.String(), "pull "+name) {
		t.Errorf("exit %d, stderr:\n%s", code, stderr.String())
	}
	if strings.Contains(stderr.String(), "config.json") {
		t.Errorf("the name was opened as a path:\n%s", stderr.String())
	}
}
