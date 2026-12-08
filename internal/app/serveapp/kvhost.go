package serveapp

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/townsendmerino/goinfer/internal/runtime/mem"
)

// -kv-host-bytes: the host memory prefix snapshots may hold (decoder.Options.KVHostBytes).
// The default ("auto") is decided by internal/runtime/mem.SnapshotHostBudget; host memory is allocated when a snapshot is
// taken and released when it is dropped, so a server that never takes one holds nothing.

// parseKVHostBytes reads the flag: "auto" (or empty) for the default, "0" for off, else a byte count with an optional K, M or G
// suffix (powers of 1024, an optional trailing "iB" or "B" accepted).
func parseKVHostBytes(s string) (n int64, auto bool, err error) {
	s = strings.TrimSpace(s)
	if s == "" || strings.EqualFold(s, "auto") {
		return 0, true, nil
	}
	t := strings.TrimSuffix(strings.TrimSuffix(strings.ToLower(s), "b"), "i")
	mult := int64(1)
	if t != "" {
		switch t[len(t)-1] {
		case 'k':
			mult, t = 1<<10, t[:len(t)-1]
		case 'm':
			mult, t = 1<<20, t[:len(t)-1]
		case 'g':
			mult, t = 1<<30, t[:len(t)-1]
		}
	}
	v, perr := strconv.ParseInt(t, 10, 64)
	if perr != nil || v < 0 || (mult > 1 && v > (1<<62)/mult) {
		return 0, false, fmt.Errorf("-kv-host-bytes wants auto, 0, or a byte count with an optional K, M or G (got %q)", s)
	}
	return v * mult, false, nil
}

// resolveKVHostBytes is the budget in bytes for the flag's value and the machine's physical RAM (0 when unknown), and how it was
// reached, for the startup line.
func resolveKVHostBytes(flag string, ram int64) (int64, string, error) {
	n, auto, err := parseKVHostBytes(flag)
	if err != nil {
		return 0, "", err
	}
	switch {
	case !auto && n == 0:
		return 0, "-kv-host-bytes 0", nil
	case !auto:
		return n, "-kv-host-bytes " + strings.TrimSpace(flag), nil
	default:
		b, how := mem.SnapshotHostBudget(ram, mem.DefaultPolicy())
		return b, how, nil
	}
}

// kvDemoteAsked reports whether the flag names a budget. auto leaves a released conversation's rows out of host memory: the copy waits on the
// request taking the blocks, and no timed reading has priced that yet (docs/measurements/kv7-demote-2026-11/README.md).
func kvDemoteAsked(flag string) bool {
	n, auto, err := parseKVHostBytes(flag)
	return err == nil && !auto && n > 0
}

// parseKVDiskBytes reads -kv-disk-bytes: "" or "0" for off, else a byte count with an optional K, M, G or T
// suffix (powers of 1024, an optional trailing "iB" or "B" accepted).
func parseKVDiskBytes(s string) (int64, error) {
	s = strings.TrimSpace(s)
	if s == "" || s == "0" {
		return 0, nil
	}
	t := strings.TrimSuffix(strings.TrimSuffix(strings.ToLower(s), "b"), "i")
	mult := int64(1)
	if t != "" {
		switch t[len(t)-1] {
		case 'k':
			mult, t = 1<<10, t[:len(t)-1]
		case 'm':
			mult, t = 1<<20, t[:len(t)-1]
		case 'g':
			mult, t = 1<<30, t[:len(t)-1]
		case 't':
			mult, t = 1<<40, t[:len(t)-1]
		}
	}
	v, perr := strconv.ParseInt(t, 10, 64)
	if perr != nil || v < 0 || (mult > 1 && v > (1<<62)/mult) {
		return 0, fmt.Errorf("-kv-disk-bytes wants 0 or a byte count with an optional K, M, G or T (got %q)", s)
	}
	return v * mult, nil
}
