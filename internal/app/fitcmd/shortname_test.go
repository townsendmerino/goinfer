package fitcmd

import (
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
	var code int
	stderr := captureStderr(t, func() { code = Run([]string{name}) })
	if code != 1 || !strings.Contains(stderr, "is not downloaded") || !strings.Contains(stderr, "pull "+name) {
		t.Errorf("exit %d, stderr:\n%s", code, stderr)
	}
	if strings.Contains(stderr, "config.json") {
		t.Errorf("the name was opened as a path:\n%s", stderr)
	}
}
