package pullcmd

import (
	"context"
	"fmt"
	"runtime"
	"strings"

	"github.com/townsendmerino/aikit/v2/gguf"
	"github.com/townsendmerino/goinfer/internal/config"
	"github.com/townsendmerino/goinfer/internal/runtime/sidecar"
	"github.com/townsendmerino/goinfer/pull"
)

// headReads are the prefixes sidecarProjection fetches, in turn, to parse a GGUF header: most headers end inside the
// first, and a large vocabulary needs the second.
var headReads = []int64{16 << 20, 128 << 20}

// The reasons sidecarProjection gives for an estimate.
const (
	estimateSplit    = "split set"
	estimateNoHeader = "the header could not be read"
)

// sidecarProjection is the size of the sidecar .giw that the first --model load of set writes beside it at quant, priced
// by the same projection that load's own disk check uses (sidecar.ProjectedGGUFSidecarBytes) over the header of the first
// file, fetched before the transfer. estimate is "" for that exact projection, or why the set's size stands in for it
// (the proxy the load falls back to): estimateSplit (a shard's header lists only its own tensors) or estimateNoHeader. It
// prices the default quant: a load that picks another (activationSafeQuant's q4k) or skips the sidecar (native experts) differs.
func sidecarProjection(ctx context.Context, repo string, set []pull.File, quant string) (bytes int64, estimate string) {
	if len(set) > 1 {
		return pull.SetBytes(set), estimateSplit
	}
	if len(set) == 1 {
		for _, n := range headReads {
			head, err := pull.Head(ctx, repo, set[0], n)
			if err != nil {
				break
			}
			if g, err := gguf.OpenGGUFBytes(head); err == nil {
				if b, ok := sidecar.ProjectedGGUFSidecarBytes(g, quant); ok {
					return b, ""
				}
				break
			}
			if int64(len(head)) < n {
				break // the whole file, and still no header
			}
		}
	}
	return pull.SetBytes(set), estimateNoHeader
}

// sidecarNote is what pull prints before fetching a .gguf set about the sidecar its first load writes: the projected size,
// and a warning when the disk will not hold it once the download has landed. It prints nothing for a non-GGUF set, or when
// the download itself will not fit (DownloadSet refuses that).
func sidecarNote(ctx context.Context, repo string, set []pull.File, dir string) string {
	if len(set) == 0 || !strings.HasSuffix(strings.ToLower(set[0].Path), ".gguf") {
		return ""
	}
	free, known := pull.FreeBytes(dir)
	need := pull.NeedBytes(set, dir)
	if known && free < need {
		return ""
	}
	quant := config.Lookup("quant").DefaultFor(runtime.GOOS)
	projected, estimate := sidecarProjection(ctx, repo, set, quant)
	return sidecarFitNote(projected, estimate, quant, free-need, known)
}

// sidecarFitNote words sidecarNote: projected is the sidecar's size at quant, estimate why the download's size stands in
// for it ("" when it does not), freeAfter what the disk has left once the download lands, known whether free space could be read.
func sidecarFitNote(projected int64, estimate string, quant string, freeAfter int64, known bool) string {
	size := fmt.Sprintf("~%s", pull.HumanBytes(projected))
	if estimate != "" {
		size += " (estimated: " + estimate + ")"
	}
	note := fmt.Sprintf("  the first --model load writes a sidecar .giw of %s beside it (at the default --quant %s)\n", size, quant) +
		fmt.Sprintf("  one sidecar per backend: a load on another backend writes its own; %s cache lists them, %s cache prune-sidecars reclaims old-format ones\n", self(), self())
	if !known || freeAfter >= projected {
		return note
	}
	return note + fmt.Sprintf("warning: after this download the disk has ~%s free, short of the ~%s sidecar: the first --model load will refuse to build it.\n"+
		"  Free some space before loading, pull with -o <dir> onto a disk with room for both, or load with -direct-load\n"+
		"  (no sidecar: the whole model is read into memory, so it must fit; -stream-weights always needs the sidecar).\n",
		pull.HumanBytes(max(freeAfter, 0)), pull.HumanBytes(projected))
}
