package decoder

// CPUConcurrentSafe reports whether several generations of this model may run at once on the CPU path, each on its own
// Session: weights are immutable after Load and each generation owns its KV and scratch. A streamed model's pagers only
// hint residency on the read-only mapping (a released page faults back unchanged) or, in pool mode, lock each expert FFN;
// several streams map more of the file than the budget (docs/server.md, "Concurrent generations on a weight-streaming
// model"). False for a GPU-resident model, which has ONE claimed resident KV (resBusy).
func (m *Model) CPUConcurrentSafe() bool {
	return m.resident == nil
}
