package modelload

import (
	"fmt"
	"path/filepath"

	"github.com/townsendmerino/goinfer/decoder"
	"github.com/townsendmerino/goinfer/pull"
)

// staleNoticeFloor is the least a removal must free for staleNotice to speak.
const staleNoticeFloor = 1 << 30

// staleNotice is the line a load that has just written the sidecar built gives when older-format sidecars in the pull
// cache hold more than staleNoticeFloor, or "" when they do not, or when built is outside the cache: a user's own
// directory is theirs to keep several builds in. It deletes nothing, since an older build on the machine may still read
// them (docs/giw-bundles.md § "One version").
func staleNotice(built string) string {
	root, err := pull.CacheRoot()
	if err != nil {
		return ""
	}
	dir, err := filepath.EvalSymlinks(filepath.Dir(built))
	if err != nil {
		return ""
	}
	realRoot, err := filepath.EvalSymlinks(root)
	if err != nil {
		return ""
	}
	if rel, err := filepath.Rel(realRoot, dir); err != nil || !filepath.IsLocal(rel) {
		return ""
	}
	l, err := pull.StaleSidecars(realRoot, decoder.GIWFormatVersion)
	if err != nil {
		return ""
	}
	n := pull.Reclaimed(l.Stale, l.Stale)
	if n <= staleNoticeFloor {
		return ""
	}
	return fmt.Sprintf("sidecar: note: sidecars in older formats take %s in the pull cache (%s). `goinfer-chat cache prune-sidecars` lists them and "+
		"`goinfer-chat cache prune-sidecars -apply` deletes them; keep them if an older build still runs here.", pull.HumanBytes(n), realRoot)
}
