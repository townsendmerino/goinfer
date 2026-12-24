//go:build darwin || linux

package main

import (
	"bytes"
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestVoidRuleEnd_onlyServerSwapVoids runs `void-rule end` on a start file and a watcher's peak file. System swap that grew
// is printed and recorded and voids nothing while the server swapped nothing; any swap of the server's own voids, down to one
// page; and a server reading that was never taken voids with the reason, so a cell never passes unread.
func TestVoidRuleEnd_onlyServerSwapVoids(t *testing.T) {
	t0 := float64(time.Now().Unix() - 60)
	grown := []any{[]any{t0 + 1, 350.0}, []any{t0 + 30, 120.0}}
	server := func(mib any, errMsg any) map[string]any {
		return map[string]any{"swap_peak_mib": mib, "kind": "test reading", "error": errMsg}
	}
	start := map[string]any{"swap_mb": 100.0, "swapin_mb": 0.0, "swapout_mb": 0.0, "psi_full_total_us": 0.0,
		"ncores": 8, "need_mb": 0.0, "t_epoch": t0}
	for _, tc := range []struct {
		name  string
		start any
		peak  map[string]any
		want  string // "" is a cell that stands
	}{
		{"system swap grew, server swapped nothing", start, map[string]any{"samples": grown, "server": server(0.0, nil)}, ""},
		{"system swap unreadable, server swapped nothing", start, map[string]any{"unreadable": true, "samples": []any{}, "t_written": t0 + 30, "server": server(0.0, nil)}, ""},
		{"server swapped", start, map[string]any{"samples": grown, "server": server(12.5, nil)}, "the server swapped 12.5 MiB"},
		{"server swapped one page", start, map[string]any{"samples": grown, "server": server(4.0/1024, nil)}, "the server swapped 0.003906 MiB"},
		{"server unreadable", start, map[string]any{"samples": grown, "server": server(nil, "process 7 was never read")}, "server swap unreadable (process 7 was never read)"},
		{"watcher given no server", start, map[string]any{"samples": grown}, "--server-pid-file"},
		{"no peak file", start, nil, "--peak-json"},
		{"an earlier attempt's peak file", start, map[string]any{"samples": []any{[]any{t0 - 90, 100.0}}, "server": server(0.0, nil)}, "earlier attempt"},
		{"no start file", nil, map[string]any{"samples": grown, "server": server(0.0, nil)}, "start file"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			startPath, peakPath, endPath := filepath.Join(dir, "start.json"), filepath.Join(dir, "peak.json"), filepath.Join(dir, "end.json")
			args := []string{"end", "--start-json", startPath, "--json-out", endPath}
			if tc.start != nil {
				if err := vrWriteJSONAtomic(startPath, tc.start); err != nil {
					t.Fatal(err)
				}
			}
			if tc.peak != nil {
				if err := vrWriteJSONAtomic(peakPath, tc.peak); err != nil {
					t.Fatal(err)
				}
				args = append(args, "--peak-json", peakPath)
			}
			var out, errOut bytes.Buffer
			rc := runVoidRuleIO(args, &out, &errOut)
			var rec map[string]any
			if err := json.Unmarshal(out.Bytes(), &rec); err != nil {
				t.Fatalf("end printed %q: %v", out.String(), err)
			}
			void, _ := rec["void"].(string)
			if tc.want == "" && (rc != 0 || void != "") {
				t.Errorf("rc %d, void %q; want a cell that stands", rc, void)
			}
			if tc.want != "" && (rc != vrSwapVoidRC || !strings.Contains(void, tc.want) || !strings.Contains(errOut.String(), "void: "+void)) {
				t.Errorf("rc %d, void %q, stderr %q; want rc %d and a void naming %q", rc, void, errOut.String(), vrSwapVoidRC, tc.want)
			}
			if tc.name == "system swap grew, server swapped nothing" {
				if g, ok := vrNum(rec["system_swap_growth_mb"]); !ok || g < 250 || rec["server_swap_mib"] != 0.0 {
					t.Errorf("record %v; want the 250 MB of system growth and the server's 0 kept", rec)
				}
				if !strings.Contains(errOut.String(), "system swap (recorded, never a void): grew +") {
					t.Errorf("stderr %q; want the system readings printed", errOut.String())
				}
			}
		})
	}
}
