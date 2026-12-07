package decoder

// CPUConcurrentSafe reports whether several generations of this model may run at once on the CPU path, each on its own
// Session. A Model's weights are immutable after Load and each generation owns its KV cache and decode scratch, so
// distinct sessions are independent. That holds for a model that streams its weights too: the mmap expert pager and the
// dense layer pager only hint residency on the read-only mapping, so a page one stream releases faults back unchanged for
// another, and the pread expert pool holds its lock (ExpertPager.Lock) across each stream's expert FFN. False for a
// GPU-resident model, which has ONE claimed resident KV (resBusy). Streams side by side on a streamed model map more of
// the file than the pager's budget, up to the whole .giw: docs/server.md, "Concurrent generations on a weight-streaming
// model".
func (m *Model) CPUConcurrentSafe() bool {
	return m.resident == nil
}
