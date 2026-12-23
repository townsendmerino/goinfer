package modelload

import (
	"fmt"
	"path/filepath"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/pull"
)

// staleNoticeFloor is the least a removal must free for staleNotice to speak.
const staleNoticeFloor = 1 << 30

// staleNotice is the line a load that has just written the sidecar built gives when older-format .v<old>.giw sidecars
// hold more than staleNoticeFloor: across the whole pull cache when built sits inside it, or under filepath.Dir(built)
// (naming `cache prune-sidecars -dir <dir>`) when built is outside the pull cache. It deletes nothing, since an older
// build on the machine may still read them (docs/giw-bundles.md § "One version").
func staleNotice(built string) string {
	dir, err := filepath.EvalSymlinks(filepath.Dir(built))
	if err != nil {
		return ""
	}
	inPullCache := false
	var realRoot string
	if root, err := pull.CacheRoot(); err == nil {
		if r, err := filepath.EvalSymlinks(root); err == nil {
			if rel, err := filepath.Rel(r, dir); err == nil && filepath.IsLocal(rel) {
				inPullCache = true
				realRoot = r
			}
		}
	}
	scanDir := dir
	if inPullCache {
		scanDir = realRoot
	}
	l, err := pull.StaleSidecars(scanDir, decoder.GIWFormatVersion)
	if err != nil {
		return ""
	}
	n := pull.Reclaimed(l.Stale, l.Stale)
	if n <= staleNoticeFloor {
		return ""
	}
	if inPullCache {
		return fmt.Sprintf("sidecar: note: sidecars in older formats take %s in the pull cache (%s). `goinfer-chat cache prune-sidecars` lists them and "+
			"`goinfer-chat cache prune-sidecars -apply` deletes them; keep them if an older build still runs here.", pull.HumanBytes(n), realRoot)
	}
	return fmt.Sprintf("sidecar: note: sidecars in older formats take %s in %s. `goinfer-chat cache prune-sidecars -dir %s` lists them and "+
		"`goinfer-chat cache prune-sidecars -dir %s -apply` deletes them; keep them if an older build still runs here.", pull.HumanBytes(n), dir, dir, dir)
}
