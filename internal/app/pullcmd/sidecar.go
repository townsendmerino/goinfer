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

// sidecarProjection is the size of the sidecar .giw that the first --model load of set writes beside it at quant, priced
// by the same projection that load's own disk check uses (sidecar.ProjectedGGUFSidecarBytes) over the header of the first
// file, fetched before the transfer. exact is false when the header could not be read or the set is split (a shard's
// header lists only its own tensors); the projection is then the set's size, the proxy the load falls back to. It prices
// the default quant: a load that picks another (activationSafeQuant's q4k) or skips the sidecar (native experts) differs.
func sidecarProjection(ctx context.Context, repo string, set []pull.File, quant string) (bytes int64, exact bool) {
	if len(set) == 1 {
		for _, n := range headReads {
			head, err := pull.Head(ctx, repo, set[0], n)
			if err != nil {
				break
			}
			if g, err := gguf.OpenGGUFBytes(head); err == nil {
				if b, ok := sidecar.ProjectedGGUFSidecarBytes(g, quant); ok {
					return b, true
				}
				break
			}
			if int64(len(head)) < n {
				break // the whole file, and still no header
			}
		}
	}
	return pull.SetBytes(set), false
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
	projected, exact := sidecarProjection(ctx, repo, set, quant)
	return sidecarFitNote(projected, exact, quant, free-need, known)
}

// sidecarFitNote words sidecarNote: projected is the sidecar's size at quant (exact false: the download's size standing in
// for it), freeAfter what the disk has left once the download lands, known whether free space could be read.
func sidecarFitNote(projected int64, exact bool, quant string, freeAfter int64, known bool) string {
	size := fmt.Sprintf("~%s", pull.HumanBytes(projected))
	if !exact {
		size += " (estimated from the download's size; the header could not be read)"
	}
	note := fmt.Sprintf("  the first --model load writes a sidecar .giw of %s beside it (at the default --quant %s)\n", size, quant)
	if !known || freeAfter >= projected {
		return note
	}
	return note + fmt.Sprintf("warning: after this download the disk has ~%s free, short of the ~%s sidecar: the first --model load will refuse to build it.\n"+
		"  Free some space before loading, pull with -o <dir> onto a disk with room for both, or load with -direct-load\n"+
		"  (no sidecar: the whole model is read into memory, so it must fit; -stream-weights always needs the sidecar).\n",
		pull.HumanBytes(max(freeAfter, 0)), pull.HumanBytes(projected))
}
