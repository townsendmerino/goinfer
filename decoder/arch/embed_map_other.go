//go:build !darwin

package arch

// unmapPages is never reached here: only darwin maps the embedding table apart (MapEmbed).
func unmapPages([]byte) {}
