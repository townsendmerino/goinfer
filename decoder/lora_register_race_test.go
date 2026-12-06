package decoder

import (
	"fmt"
	"sync"
	"testing"
)

// TestRegisterAdapter_retiresNotCloses_C29 gates C-29: re-registering an adapter name must RETIRE
// the displaced runtime (keep it alive for any Session still holding it via cache.lora), not
// munmap it — and the map access must be synchronized. The first half asserts the retire
// bookkeeping; the second is a -race probe of concurrent register/read.
func TestRegisterAdapter_retiresNotCloses_C29(t *testing.T) {
	m := &Model{adapters: newAdapterRegistry()}
	rt1 := &loraRuntime{name: "a"}
	rt2 := &loraRuntime{name: "a"}

	m.registerAdapter("a", rt1)
	if m.adapter("a") != rt1 {
		t.Fatal("adapter a not registered")
	}
	m.registerAdapter("a", rt2) // re-register same name
	if got := m.adapter("a"); got != rt2 {
		t.Errorf("re-register did not replace: got %p want %p", got, rt2)
	}
	if len(m.adapters.retired) != 1 || m.adapters.retired[0] != rt1 {
		t.Errorf("displaced rt1 not retired (retired=%v) — a live session holding it would read freed memory (C-29)", m.adapters.retired)
	}

	// Concurrent register (re-register) + reads must be race-free (run under -race).
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() { m.registerAdapter("a", &loraRuntime{name: "a"}) })
		wg.Go(func() { _ = m.adapter("a"); _ = m.HasAdapter("a") })
	}
	wg.Wait()
}

// TestLoadAdapter_concurrentFirstLoads: adapters loaded at once onto a base that has none yet are all registered. Each
// LoadAdapter returns nil, so a lost one would be an adapter the caller cannot use and whose mapping is never released.
// Run it under -race as well.
func TestLoadAdapter_concurrentFirstLoads(t *testing.T) {
	base, writeAdapter := loraFixture(t)
	const n = 8
	dirs := make([]string, n)
	for i := range dirs {
		dirs[i] = writeAdapter(i)
	}
	for trial := range 50 {
		m, err := Load(base, Options{DirectLoad: true})
		if err != nil {
			t.Fatal(err)
		}
		var wg sync.WaitGroup
		start := make(chan struct{})
		for i := range n {
			wg.Go(func() {
				<-start
				if err := m.LoadAdapter(fmt.Sprintf("a%d", i), dirs[i]); err != nil {
					t.Errorf("trial %d adapter %d: %v", trial, i, err)
				}
				_ = m.HasAdapter("a0")
			})
		}
		close(start)
		wg.Wait()
		for i := range n {
			if !m.HasAdapter(fmt.Sprintf("a%d", i)) {
				t.Errorf("trial %d: adapter a%d loaded without error but is not registered", trial, i)
			}
		}
		m.Close()
	}
}
