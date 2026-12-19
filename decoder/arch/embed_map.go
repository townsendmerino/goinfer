package arch

// UnmapEmbed releases the mapping darwin's MapEmbed moved the embedding table into, if there is one; w.Embed must not be read
// after it.
func (w *Weights) UnmapEmbed() {
	if w == nil || w.embedMap == nil {
		return
	}
	unmapPages(w.embedMap)
	w.embedMap = nil
}
