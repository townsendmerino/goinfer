package pullcmd

import (
	"bytes"
	"encoding/binary"
	"runtime"
	"strings"
	"testing"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/goinfer/internal/config"
	"github.com/townsendmerino/goinfer/internal/runtime/sidecar"
	"github.com/townsendmerino/goinfer/pull"
)

// tinyGGUF is a GGUF v3 image with no metadata and one 2-D f32 tensor of rows×cols, its data section zeros.
func tinyGGUF(rows, cols uint64) []byte {
	var b bytes.Buffer
	w := func(v any) { _ = binary.Write(&b, binary.LittleEndian, v) }
	w(uint32(0x46554747)) // "GGUF"
	w(uint32(3))
	w(uint64(1)) // tensors
	w(uint64(0)) // metadata entries
	name := "blk.0.ffn_up.weight"
	w(uint64(len(name)))
	b.WriteString(name)
	w(uint32(2))
	w(cols)
	w(rows)
	w(uint32(0)) // f32
	w(uint64(0)) // offset
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	b.Write(make([]byte, rows*cols*4))
	return b.Bytes()
}

// pull's note prices the sidecar with the projection the load's own disk check uses, over the header it fetched first.
func TestRun_notesTheSidecarBeforeFetching(t *testing.T) {
	body := tinyGGUF(64, 256)
	_, runHub := withHub(t, &hub{repos: map[string]map[string]hubFile{"o/r": {"m-Q4_K_M.gguf": {body, digest(body)}}}})
	g, err := gguf.OpenGGUFBytes(body)
	if err != nil {
		t.Fatal(err)
	}
	want, ok := sidecar.ProjectedGGUFSidecarBytes(g, config.Lookup("quant").DefaultFor(runtime.GOOS))
	if !ok {
		t.Fatal("projection of the fixture failed")
	}
	code, _, stderr := run(t, runHub, "o/r:q4_k_m", "-o", t.TempDir())
	if code != 0 {
		t.Fatalf("exit %d, stderr:\n%s", code, stderr)
	}
	if !strings.Contains(stderr, "writes a sidecar .giw of ~"+pull.HumanBytes(want)+" beside it") || strings.Contains(stderr, "estimated") {
		t.Errorf("stderr has no exact sidecar projection of %s:\n%s", pull.HumanBytes(want), stderr)
	}
}

func TestSidecarFitNote(t *testing.T) {
	const gb = int64(1e9)
	for _, tc := range []struct {
		name             string
		projected, after int64
		estimate         string
		known, warn      bool
	}{
		{"fits", 14 * gb, 20 * gb, "", true, false},
		{"exactly fits", 14 * gb, 14 * gb, "", true, false},
		{"short after the download", 14 * gb, 2 * gb, "", true, true},
		{"free space unknown", 14 * gb, 0, "", false, false},
		{"estimated and short", 14 * gb, 2 * gb, estimateNoHeader, true, true},
		{"split set", 14 * gb, 20 * gb, estimateSplit, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := sidecarFitNote(tc.projected, tc.estimate, "int4", tc.after, tc.known)
			if !strings.Contains(got, "writes a sidecar .giw of ~") {
				t.Errorf("no projection in %q", got)
			}
			if warned := strings.Contains(got, "warning:"); warned != tc.warn {
				t.Errorf("warned=%v, want %v:\n%s", warned, tc.warn, got)
			}
			if tc.warn && !strings.Contains(got, "-direct-load") {
				t.Errorf("warning names no way out:\n%s", got)
			}
			if estimated := strings.Contains(got, "(estimated: "+tc.estimate+")"); estimated != (tc.estimate != "") {
				t.Errorf("estimated=%v with estimate %q:\n%s", estimated, tc.estimate, got)
			}
			if !strings.Contains(got, "one sidecar per backend") || !strings.Contains(got, "cache prune-sidecars") {
				t.Errorf("the note does not say sidecars are per backend, or how to reclaim them:\n%s", got)
			}
		})
	}
}

// A split set is estimated without a header read (a shard's header lists only its own tensors), and says so.
func TestSidecarProjection_splitSetSaysSo(t *testing.T) {
	set := []pull.File{{Path: "m-00001-of-00002.gguf", Size: 5}, {Path: "m-00002-of-00002.gguf", Size: 7}}
	b, estimate := sidecarProjection(t.Context(), "o/r", set, "int4")
	if b != 12 || estimate != estimateSplit {
		t.Errorf("sidecarProjection = %d, %q; want 12, %q", b, estimate, estimateSplit)
	}
	if got := sidecarFitNote(b, estimate, "int4", 0, false); !strings.Contains(got, "(estimated: split set)") || strings.Contains(got, "header could not be read") {
		t.Errorf("split-set note: %q", got)
	}
}
