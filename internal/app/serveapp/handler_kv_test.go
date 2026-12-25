package serveapp

import (
	"context"
	"flag"
	"io"
	"net/http"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

// The KV flags mean in process what they mean to the binary. For each flag set, the settings NewHandler's server holds
// and loads its model with are the ones the binary's flag set derives on a loopback bind, the default -kv-host-bytes
// auto included, and the loaded model reports the snapshot budget. The handler has no listener to judge, so only
// -kv-share off turns sharing off.
func TestNewHandler_kvFlagsReachTheModels(t *testing.T) {
	for _, tc := range []struct {
		name  string
		flags []string
		named *config // the settings the flags name outright; nil where the budget depends on the machine
	}{
		{"the defaults", nil, nil},
		{"sharing off and named budgets", []string{"-kv-share", "off", "-kv-host-bytes", "1G", "-kv-disk-bytes", "2G"},
			&config{kvShareOff: true, kvHostBytes: 1 << 30, kvDemote: true, kvDiskBytes: 2 << 30}},
		{"snapshots off", []string{"-kv-host-bytes", "0"}, &config{}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			fs := flag.NewFlagSet("goinfer-serve", flag.ContinueOnError)
			fs.SetOutput(io.Discard)
			sf := registerFlags(fs)
			if err := fs.Parse(tc.flags); err != nil {
				t.Fatal(err)
			}
			want := sf.cfg
			if err := want.finishKV(*sf.apiKey, "127.0.0.1:8080"); err != nil {
				t.Fatal(err)
			}
			if n := tc.named; n != nil && (want.kvShareOff != n.kvShareOff || want.kvHostBytes != n.kvHostBytes || want.kvDemote != n.kvDemote || want.kvDiskBytes != n.kvDiskBytes) {
				t.Fatalf("the binary derives kvShareOff=%v kvHostBytes=%d kvDemote=%v kvDiskBytes=%d for %q; want %v, %d, %v, %d",
					want.kvShareOff, want.kvHostBytes, want.kvDemote, want.kvDiskBytes, tc.flags, n.kvShareOff, n.kvHostBytes, n.kvDemote, n.kvDiskBytes)
			}

			_, closer := inprocHandler(t, tc.flags...)
			defer closer.Close()
			srv := closer.(*handlerCloser).srv
			if len(srv.cfg.models) != 1 {
				t.Fatalf("the server holds %d model specs, want the one -model", len(srv.cfg.models))
			}
			o := srv.cfg.models[0].options(&srv.cfg)
			if o.KVShareOff != want.kvShareOff || o.KVHostBytes != want.kvHostBytes || o.KVDemote != want.kvDemote || o.KVDiskBytes != want.kvDiskBytes {
				t.Errorf("flags %q load the handler's model with KVShareOff=%v KVHostBytes=%d KVDemote=%v KVDiskBytes=%d; the binary derives %v, %d, %v, %d",
					tc.flags, o.KVShareOff, o.KVHostBytes, o.KVDemote, o.KVDiskBytes, want.kvShareOff, want.kvHostBytes, want.kvDemote, want.kvDiskBytes)
			}
			if srv.cfg.kvHostBytesHow != want.kvHostBytesHow {
				t.Errorf("flags %q: the handler reached its snapshot budget by %q, the binary by %q", tc.flags, srv.cfg.kvHostBytesHow, want.kvHostBytesHow)
			}
			if got := srv.models["tiny"].model.KVHostBytes(); got != want.kvHostBytes {
				t.Errorf("flags %q: the loaded model's snapshot budget is %d bytes, want %d", tc.flags, got, want.kvHostBytes)
			}
		})
	}
}

// idleDemoters is the goroutines startIdleDemoter launched, by id, read from the stack dump; the value is whether
// demoteLoop is on the stack yet. A goroutine the scheduler has not run has no demoteLoop frame, only the go statement's
// wrapper, but its "created by" line is there from the moment the go statement returns.
func idleDemoters() map[string]bool {
	buf := make([]byte, 1<<20)
	for {
		n := runtime.Stack(buf, true)
		if n < len(buf) {
			buf = buf[:n]
			break
		}
		buf = make([]byte, 2*len(buf))
	}
	demoters := map[string]bool{}
	for g := range strings.SplitSeq(string(buf), "\n\n") {
		_, creator, _ := strings.Cut(g, "\ncreated by ")
		if strings.Contains(creator, "serveapp.(*server).startIdleDemoter in goroutine ") {
			id, _, _ := strings.Cut(strings.TrimPrefix(g, "goroutine "), " ")
			demoters[id] = strings.Contains(g, "serveapp.demoteLoop(")
		}
	}
	return demoters
}

// -kv-idle-demote runs the idle demoter for the handler's life: NewHandler starts one and Close stops that one.
// Without the flag NewHandler starts none. The counts need no wait: idleDemoters sees a demoter that has not run yet.
func TestNewHandler_runsTheIdleDemoter(t *testing.T) {
	startedSince := func(before map[string]bool) (ids []string) {
		for id := range idleDemoters() {
			if _, ok := before[id]; !ok {
				ids = append(ids, id)
			}
		}
		return ids
	}

	before := idleDemoters()
	_, plain := inprocHandler(t)
	if ids := startedSince(before); len(ids) != 0 {
		t.Errorf("without -kv-idle-demote the handler started %d idle demoter(s)", len(ids))
	}
	plain.Close()

	before = idleDemoters()
	_, closer := inprocHandler(t, "-session-dir", t.TempDir(), "-kv-idle-demote", "10m")
	ids := startedSince(before)
	if len(ids) != 1 {
		closer.Close()
		t.Fatalf("with -kv-idle-demote the handler started %d idle demoter(s), want 1", len(ids))
	}
	for deadline := time.Now().Add(5 * time.Second); !idleDemoters()[ids[0]]; time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			closer.Close()
			t.Fatal("the goroutine -kv-idle-demote started is not running demoteLoop")
		}
	}
	if err := closer.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(10 * time.Millisecond) {
		if _, alive := idleDemoters()[ids[0]]; !alive {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("Close left the handler's idle demoter running")
		}
	}
}

// End to end: a session left idle past -kv-idle-demote is demoted to the session directory by the handler's own
// demoter, with no further request to prompt it.
func TestNewHandler_demotesAnIdleSession(t *testing.T) {
	if testing.Short() {
		t.Skip("waits for the idle demoter's first tick, five seconds")
	}
	dir := t.TempDir()
	c, closer := inprocHandler(t, "-session-dir", dir, "-kv-idle-demote", "1s")
	defer closer.Close()
	resp := inprocChat(t, c, context.Background(), `{"model":"tiny","max_tokens":4,"temperature":0,"messages":[{"role":"user","content":"hi"}]}`)
	_, _ = io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("chat turn: %d", resp.StatusCode)
	}
	deadline := time.Now().Add(30 * time.Second)
	for {
		cold, err := filepath.Glob(filepath.Join(dir, "*", "cold-*"))
		if err != nil {
			t.Fatal(err)
		}
		if len(cold) == 1 {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("30s after its one session went idle, %s holds %d demoted session(s), want 1: %v", dir, len(cold), cold)
		}
		time.Sleep(100 * time.Millisecond)
	}
}
