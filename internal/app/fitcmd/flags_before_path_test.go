package fitcmd

import (
	"os"
	"path/filepath"
	"testing"
)

func TestRun_acceptsFlagsBeforeCheckpointPath(t *testing.T) {
	// Pass a valid flag before a checkpoint path; Run must parse the path from fs.Arg(0)
	// rather than exiting 2 with "fit needs a checkpoint path".
	profile := filepath.Join("..", "..", "..", "testdata", "machines", "mac-m1pro-16gb.json")
	if _, err := os.Stat(profile); err != nil {
		// Pick any recorded machine profile in testdata/machines.
		matches, _ := filepath.Glob(filepath.Join("..", "..", "..", "testdata", "machines", "*.json"))
		if len(matches) == 0 {
			t.Skip("no machine profile found in testdata/machines")
		}
		profile = matches[0]
	}
	ckpt := filepath.Join("..", "..", "..", "testdata", "llama-tiny")
	rc := Run([]string{"-profile", profile, ckpt})
	if rc == 2 {
		t.Fatalf("Run([-profile %s %s]) returned exit code 2 (rejected flag before path)", profile, ckpt)
	}
}
